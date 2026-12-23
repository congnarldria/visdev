using System.Text.Json;
using System.Text.Json.Serialization;
using Vizion;

if (args.Length > 0 && args[0] == "--pose")
{
    PoseNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--fit")
{
    FitNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--link")
{
    LinkNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--rotate")
{
    RotateNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--intensity")
{
    IntensityNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--gray")
{
    GrayNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--pyr")
{
    PyrNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--sobel")
{
    SobelNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--edge")
{
    EdgeNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--measure")
{
    MeasureNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--match")
{
    MatchNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--filter")
{
    FilterNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--morph")
{
    MorphNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--connection")
{
    ConnectionNativeCheck();
    return;
}

if (args.Length > 0 && args[0] == "--threshold")
{
    ThresholdNativeCheck();
    return;
}

if (args.Length >= 2 && args[0] == "--compare")
{
    SelfTest();
    Compare(args[1]);
    return;
}

SelfTest();
Console.WriteLine("算子自我檢查通過");

static void SelfTest()
{
    var straight = Operators.FitLine(new (double Row, double Col)[]
    {
        (0, 0), (0, 10), (8, 15), (0, 20), (0, 30),
    });
    bool At(double row, double col, double wantRow, double wantCol) =>
        Math.Abs(row - wantRow) < 1e-6 && Math.Abs(col - wantCol) < 1e-6;
    bool lineEnds =
        (At(straight.RowBegin, straight.ColBegin, 0, 0) && At(straight.RowEnd, straight.ColEnd, 0, 30))
        || (At(straight.RowBegin, straight.ColBegin, 0, 30) && At(straight.RowEnd, straight.ColEnd, 0, 0));
    if (!lineEnds)
        throw new InvalidOperationException($"飛點不該把直線拉走，得到 ({straight.RowBegin},{straight.ColBegin})-({straight.RowEnd},{straight.ColEnd})");

    var circle = Operators.FitCircle(new (double Row, double Col)[]
    {
        (50, 100), (60, 97.3205080757), (67.3205080757, 90), (70, 80),
        (67.3205080757, 70), (60, 62.6794919243), (50, 60), (40, 62.6794919243),
        (32.6794919243, 70), (30, 80), (32.6794919243, 90), (40, 97.3205080757),
        (50, 108),
    });
    if (Math.Abs(circle.Row - 50) > 1e-6 || Math.Abs(circle.Column - 80) > 1e-6 || Math.Abs(circle.Radius - 20) > 1e-6)
        throw new InvalidOperationException($"飛點不該把圓拉走，得到列 {circle.Row} 行 {circle.Column} 半徑 {circle.Radius}");

    var step = new byte[24 * 32];
    for (int row = 0; row < 24; row++)
        for (int col = 16; col < 32; col++)
            step[row * 32 + col] = 255;
    var edges = Operators.EdgesSubPix(ImageBuffer.Gray(32, 24, step), 1, 20, 40);
    if (edges.Length != 1 || edges[0].Length != 24)
        throw new InvalidOperationException($"階躍應是 1 條 24 點的邊緣，得到 {edges.Length} 條");
    foreach (var point in edges[0])
    {
        if (Math.Abs(point.Column - 15.5) > 1e-3)
            throw new InvalidOperationException($"邊緣應在行 15.5，得到 {point.Column}");
    }
    if (Math.Abs(edges[0][0].Row) > 1e-3 || Math.Abs(edges[0][^1].Row - 23) > 1e-3)
        throw new InvalidOperationException($"邊緣應從列 0 到列 23，得到 {edges[0][0].Row} 到 {edges[0][^1].Row}");

    var plate = CalibPlate.Parse("5,7,10");
    if (plate.Rows != 5 || plate.Columns != 7 || plate.Square != 10 || plate.CornerCount != 35)
        throw new InvalidOperationException($"5,7,10 應是 5 列 7 行、邊長 10、35 個角點，得到 {plate.Rows}x{plate.Columns} 邊長 {plate.Square}");
    if (plate.PatternWidth != 7 || plate.PatternHeight != 5)
        throw new InvalidOperationException("OpenCV 的 patternSize 應是寬 7、高 5");
    var origin = plate.Point(0, 0);
    var along = plate.Point(0, 1);
    var down = plate.Point(1, 0);
    var last = plate.Point(4, 6);
    if (origin != (0, 0, 0) || along != (10, 0, 0) || down != (0, 10, 0) || last != (60, 40, 0))
        throw new InvalidOperationException($"物點應從 (0,0,0) 到 (60,40,0)，得到 {origin} {along} {down} {last}");
    if (CalibPlate.Parse("5x7x10").CornerCount != 35 || CalibPlate.Parse("5，7，10").CornerCount != 35)
        throw new InvalidOperationException("x 和中文逗號也要能寫成同一塊棋盤");
    try
    {
        CalibPlate.Parse("1,7,10");
        throw new InvalidOperationException("不到 2x2 的棋盤不該被接受");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        CalibPlate.Parse("samples/calplate_4x5.cpd");
        throw new InvalidOperationException("描述檔不該在這份 C# 參考裡被當成棋盤");
    }
    catch (ArgumentException)
    {
    }
    var dotPlate = CalibPlate.ParseDots(File.ReadAllText(SampleFile("calplate_4x5.cpd")));
    if (dotPlate.Rows != 4 || dotPlate.Columns != 5 || dotPlate.MarkCount != 20 || dotPlate.Polarity != "light")
        throw new InvalidOperationException($"圓點板應是 4 列 5 行、20 點、亮標記，得到 {dotPlate.Rows}x{dotPlate.Columns} {dotPlate.MarkCount} {dotPlate.Polarity}");
    if (Math.Abs(dotPlate.Square - 0.01) > 1e-9)
        throw new InvalidOperationException($"圓點間距應是 0.01，得到 {dotPlate.Square}");
    var firstDot = dotPlate.Point(0);
    var lastDot = dotPlate.Point(19);
    if (firstDot != (0, 0.03, 0) || dotPlate.Point(4) != (0.04, 0.03, 0) || dotPlate.Point(5) != (0, 0.02, 0) || lastDot != (0.04, 0, 0))
        throw new InvalidOperationException($"圓點應從 (0,0.03,0) 到 (0.04,0,0)，得到 {firstDot} {dotPlate.Point(4)} {dotPlate.Point(5)} {lastDot}");
    try
    {
        CalibPlate.ParseDots("r 2\nc 2\n0 0 0.1\n");
        throw new InvalidOperationException("標記數和列乘行不合時不該被接受");
    }
    catch (ArgumentException)
    {
    }
    var dark = CalibPlate.ParseDots("r 2\nc 2\np dark\n0 1 0.1\n1 1 0.1\n0 0 0.1\n1 0 0.1\n");
    if (dark.Polarity != "dark" || dark.Point(0) != (0, 1, 0) || Math.Abs(dark.Square - 1) > 1e-9)
        throw new InvalidOperationException($"暗標記應從 (0,1,0) 起、間距 1，得到 {dark.Polarity} {dark.Point(0)} {dark.Square}");

    Region Bar(int row1, int column1, int row2, int column2)
    {
        int count = row2 - row1 + 1;
        var rows = new int[count];
        var columns = new int[count];
        var lengths = new int[count];
        for (int i = 0; i < count; i++)
        {
            rows[i] = row1 + i;
            columns[i] = column1;
            lengths[i] = column2 - column1 + 1;
        }
        return new Region(80, 60, rows, columns, lengths);
    }
    var wideShape = Operators.ShapeOf(Bar(10, 10, 14, 29));
    var tallShape = Operators.ShapeOf(Bar(10, 10, 29, 14));
    if (Math.Abs(wideShape.Orientation) > 1e-9 || Math.Abs(tallShape.Orientation - Math.PI / 2) > 1e-9)
        throw new InvalidOperationException($"橫條方向應是 0、直條應是 1.5708，得到 {wideShape.Orientation} {tallShape.Orientation}");
    if (Math.Abs(wideShape.Circularity - 0.5938738475595072) > 1e-6 || Math.Abs(wideShape.Rectangularity - 1.3157894736842106) > 1e-6)
        throw new InvalidOperationException($"橫條圓度、矩形度不對，得到 {wideShape.Circularity} {wideShape.Rectangularity}");
    if (Math.Abs(wideShape.Ra - 11.532562594670797) > 1e-6)
        throw new InvalidOperationException($"橫條長軸應約 11.53，得到 {wideShape.Ra}");
    var diskRows = new List<int>();
    var diskColumns = new List<int>();
    var diskLengths = new List<int>();
    for (int row = 0; row < 80; row++)
    {
        int left = -1;
        int right = -1;
        for (int column = 0; column < 80; column++)
        {
            int dy = row - 40;
            int dx = column - 40;
            if (dy * dy + dx * dx <= 20 * 20)
            {
                if (left < 0)
                    left = column;
                right = column;
            }
        }
        if (left >= 0)
        {
            diskRows.Add(row);
            diskColumns.Add(left);
            diskLengths.Add(right - left + 1);
        }
    }
    var diskShape = Operators.ShapeOf(new Region(80, 80, diskRows.ToArray(), diskColumns.ToArray(), diskLengths.ToArray()));
    if (Math.Abs(diskShape.Circularity - 0.9081810736527025) > 1e-4 || Math.Abs(diskShape.Rectangularity - 0.8115961921519181) > 1e-4)
        throw new InvalidOperationException($"圓的圓度、矩形度不對，得到 {diskShape.Circularity} {diskShape.Rectangularity}");

    var barImage = new byte[32 * 64];
    for (int row = 0; row < 32; row++)
        for (int column = 16; column < 48; column++)
            barImage[row * 64 + column] = 255;
    var barWidth = Operators.MeasureWidth(ImageBuffer.Gray(64, 32, barImage), 16);
    if (Math.Abs(barWidth.Left - 15.5) > 1e-6 || Math.Abs(barWidth.Right - 47.5) > 1e-6 || Math.Abs(barWidth.Width - 32) > 1e-6)
        throw new InvalidOperationException($"亮條寬度應是 32，左右在 15.5 和 47.5，得到 {barWidth.Left} {barWidth.Right} {barWidth.Width}");
    var leftEdge = Operators.FitLine(new (double Row, double Col)[] { (0, 15.5), (20, 15.5), (40, 15.5) });
    var rightEdge = Operators.FitLine(new (double Row, double Col)[] { (0, 47.5), (30, 47.5) });
    double edgeGap = Operators.LineDistance(leftEdge, rightEdge);
    if (Math.Abs(edgeGap - 32) > 1e-6)
        throw new InvalidOperationException($"兩條邊緣的距離應是 32，得到 {edgeGap}");
    var speck = new byte[7 * 7];
    for (int row = 1; row <= 3; row++)
        for (int column = 1; column <= 3; column++)
            speck[row * 7 + column] = 180;
    speck[3 * 7 + 3] = 200;
    speck[5 * 7 + 5] = 200;
    var opened = Operators.GrayOpenRectangle(ImageBuffer.Gray(7, 7, speck), 3, 3);
    if (opened.Pixels[3 * 7 + 3] != 180 || opened.Pixels[0] != 0 || opened.Pixels[5 * 7 + 5] != 0)
        throw new InvalidOperationException($"開運算應留下 3x3 的 180，去掉單獨的 200，得到中心 {opened.Pixels[3 * 7 + 3]}、角落 {opened.Pixels[5 * 7 + 5]}");
    var hole = new byte[7 * 7];
    for (int i = 0; i < hole.Length; i++)
        hole[i] = 180;
    hole[3 * 7 + 3] = 0;
    var closed = Operators.GrayCloseRectangle(ImageBuffer.Gray(7, 7, hole), 3, 3);
    if (closed.Pixels[3 * 7 + 3] != 180)
        throw new InvalidOperationException($"閉運算應補上暗點，得到 {closed.Pixels[3 * 7 + 3]}");
    var roundSpecks = new byte[9 * 9];
    for (int row = 2; row <= 4; row++)
        for (int column = 2; column <= 4; column++)
            roundSpecks[row * 9 + column] = 180;
    roundSpecks[4 * 9 + 4] = 200;
    roundSpecks[7 * 9 + 7] = 200;
    var circleOpened = Operators.GrayOpenCircle(ImageBuffer.Gray(9, 9, roundSpecks), 1);
    if (circleOpened.Pixels[3 * 9 + 3] != 180 || circleOpened.Pixels[3 * 9 + 2] != 180 || circleOpened.Pixels[2 * 9 + 3] != 180)
        throw new InvalidOperationException("半徑 1 的圓形開運算應留下十字中心 180");
    if (circleOpened.Pixels[4 * 9 + 4] != 0 || circleOpened.Pixels[7 * 9 + 7] != 0 || circleOpened.Pixels[2 * 9 + 2] != 0)
        throw new InvalidOperationException("半徑 1 應去掉方塊四角和單獨的亮點");
    var darkDot = new byte[9 * 9];
    for (int i = 0; i < darkDot.Length; i++)
        darkDot[i] = 180;
    darkDot[4 * 9 + 4] = 0;
    darkDot[0] = 0;
    var circleClosed = Operators.GrayCloseCircle(ImageBuffer.Gray(9, 9, darkDot), 1);
    if (circleClosed.Pixels[4 * 9 + 4] != 180 || circleClosed.Pixels[0] != 180 || circleClosed.Pixels[1 * 9 + 1] != 180)
        throw new InvalidOperationException($"圓形閉運算應補上暗點，得到中心 {circleClosed.Pixels[4 * 9 + 4]}、角落 {circleClosed.Pixels[0]}");

    var distortedDot = new byte[41 * 41];
    distortedDot[20 * 41 + 35] = 255;
    var camera = new Intrinsics(40, 40, 20, 20, -0.5);
    var undistortedImage = Operators.Undistort(ImageBuffer.Gray(41, 41, distortedDot), camera);
    if (undistortedImage.Pixels[20 * 41 + 36] != 184)
        throw new InvalidOperationException($"去畸變後行 36 應是 184，得到 {undistortedImage.Pixels[20 * 41 + 36]}");
    var identityRotation = new double[,] { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };
    var onPlane = Operators.ImageToPlane(20, 30, camera, identityRotation, 0, 0, 200);
    if (Math.Abs(onPlane.X - 51.73040180762383) > 1e-3 || Math.Abs(onPlane.Y) > 1e-6)
        throw new InvalidOperationException($"像素 (20,30) 應落到平面 x 51.730，得到 {onPlane.X:0.000} {onPlane.Y:0.000}");
    var plainCamera = new Intrinsics(40, 40, 20, 20);
    var plainPlane = Operators.ImageToPlane(20, 30, plainCamera, identityRotation, 0, 0, 200);
    if (Math.Abs(plainPlane.X - 50) > 1e-9 || Math.Abs(plainPlane.Y) > 1e-9)
        throw new InvalidOperationException($"沒有畸變時平面 x 應是 50，得到 {plainPlane.X}");

    var turnedBand = new byte[40 * 40];
    for (int row = 16; row <= 23; row++)
        for (int column = 0; column < 40; column++)
            turnedBand[row * 40 + column] = 255;
    var rotatedBand = Operators.RotateNearest(ImageBuffer.Gray(40, 40, turnedBand), 90);
    var turnedWidth = Operators.MeasureWidth(rotatedBand, 20);
    if (Math.Abs(turnedWidth.Width - 8) > 1e-6)
        throw new InvalidOperationException($"轉正後的寬度應是 8，得到 {turnedWidth.Left:0.00} {turnedWidth.Right:0.00} {turnedWidth.Width:0.00}");
    var leftMillimetre = Operators.ImageToPlane(20, turnedWidth.Left, plainCamera, identityRotation, 0, 0, 200, scale: 1);
    var rightMillimetre = Operators.ImageToPlane(20, turnedWidth.Right, plainCamera, identityRotation, 0, 0, 200, scale: 1);
    if (Math.Abs((rightMillimetre.X - leftMillimetre.X) - 40) > 1e-6)
        throw new InvalidOperationException($"8 像素在這個相機下應是 40，得到 {rightMillimetre.X - leftMillimetre.X}");
    var idealBar = new byte[41 * 41];
    for (int row = 0; row < 41; row++)
        for (int column = 16; column <= 23; column++)
            idealBar[row * 41 + column] = 255;
    var warpedBar = new byte[41 * 41];
    for (int row = 0; row < 41; row++)
    {
        for (int column = 0; column < 41; column++)
        {
            double normalizedX = (column - 20.0) / 40.0;
            double normalizedY = (row - 20.0) / 40.0;
            double radius = normalizedX * normalizedX + normalizedY * normalizedY;
            double factor = 1 - 0.5 * radius;
            if (Math.Abs(factor) < 1e-8)
                continue;
            double idealColumn = 20 + 40 * (normalizedX / factor);
            double idealRow = 20 + 40 * (normalizedY / factor);
            int sampleColumn = (int)Math.Round(idealColumn, MidpointRounding.AwayFromZero);
            int sampleRow = (int)Math.Round(idealRow, MidpointRounding.AwayFromZero);
            if ((uint)sampleRow >= 41 || (uint)sampleColumn >= 41)
                continue;
            warpedBar[row * 41 + column] = idealBar[sampleRow * 41 + sampleColumn];
        }
    }
    double planeWidth = Operators.MeasurePlaneWidth(ImageBuffer.Gray(41, 41, warpedBar), 20, camera, identityRotation, 0, 0, 200);
    if (Math.Abs(planeWidth - 40) > 1)
        throw new InvalidOperationException($"去畸變後的寬度應約 40，得到 {planeWidth:0.00}");

    var board = CalibPlate.Parse("5,7,10");
    var objectX = new double[board.CornerCount];
    var objectY = new double[board.CornerCount];
    int markIndex = 0;
    for (int row = 0; row < board.Rows; row++)
    {
        for (int column = 0; column < board.Columns; column++)
        {
            var mark = board.Point(row, column);
            objectX[markIndex] = mark.X;
            objectY[markIndex] = mark.Y;
            markIndex++;
        }
    }
    const double trueFx = 600;
    const double trueFy = 610;
    const double trueCx = 320;
    const double trueCy = 240;
    (double[] U, double[] V) Project(double[,] rotation, double tx, double ty, double tz)
    {
        var columns = new double[objectX.Length];
        var rows = new double[objectX.Length];
        for (int i = 0; i < objectX.Length; i++)
        {
            double x = rotation[0, 0] * objectX[i] + rotation[0, 1] * objectY[i] + tx;
            double y = rotation[1, 0] * objectX[i] + rotation[1, 1] * objectY[i] + ty;
            double z = rotation[2, 0] * objectX[i] + rotation[2, 1] * objectY[i] + tz;
            columns[i] = trueFx * x / z + trueCx;
            rows[i] = trueFy * y / z + trueCy;
        }
        return (columns, rows);
    }
    double yaw = 15 * Math.PI / 180;
    double pitch = 12 * Math.PI / 180;
    double cosYaw = Math.Cos(yaw);
    double sinYaw = Math.Sin(yaw);
    double cosPitch = Math.Cos(pitch);
    double sinPitch = Math.Sin(pitch);
    var identity = new double[,] { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };
    var aroundY = new double[,] { { cosYaw, 0, sinYaw }, { 0, 1, 0 }, { -sinYaw, 0, cosYaw } };
    var aroundX = new double[,] { { 1, 0, 0 }, { 0, cosPitch, -sinPitch }, { 0, sinPitch, cosPitch } };
    var front = Project(identity, -30, -20, 400);
    var turned = Project(aroundY, -30, -20, 420);
    var tilted = Project(aroundX, -30, -20, 430);
    var intrinsics = PlanarCalib.Estimate(objectX, objectY, new[]
    {
        new PlanarCalib.View(front.U, front.V),
        new PlanarCalib.View(turned.U, turned.V),
        new PlanarCalib.View(tilted.U, tilted.V),
    });
    if (Math.Abs(intrinsics.Fx - trueFx) > 1e-3 || Math.Abs(intrinsics.Fy - trueFy) > 1e-3
        || Math.Abs(intrinsics.Cx - trueCx) > 1e-3 || Math.Abs(intrinsics.Cy - trueCy) > 1e-3)
        throw new InvalidOperationException($"內參應接近 600、610、320、240，得到 {intrinsics.Fx:0.00} {intrinsics.Fy:0.00} {intrinsics.Cx:0.00} {intrinsics.Cy:0.00}");
    if (intrinsics.K1 != 0 || intrinsics.K2 != 0 || intrinsics.K3 != 0)
        throw new InvalidOperationException("沒有畸變的點不該估出 k1");
    const double trueK1 = -0.3;
    (double[] U, double[] V) ProjectDistorted(double[,] rotation, double tx, double ty, double tz)
    {
        var columns = new double[objectX.Length];
        var rows = new double[objectX.Length];
        for (int i = 0; i < objectX.Length; i++)
        {
            double x = rotation[0, 0] * objectX[i] + rotation[0, 1] * objectY[i] + tx;
            double y = rotation[1, 0] * objectX[i] + rotation[1, 1] * objectY[i] + ty;
            double z = rotation[2, 0] * objectX[i] + rotation[2, 1] * objectY[i] + tz;
            double idealX = x / z;
            double idealY = y / z;
            double radius = idealX * idealX + idealY * idealY;
            double factor = 1 + trueK1 * radius;
            columns[i] = trueFx * idealX * factor + trueCx;
            rows[i] = trueFy * idealY * factor + trueCy;
        }
        return (columns, rows);
    }
    var distortedFront = ProjectDistorted(identity, -30, -20, 80);
    var distortedTurned = ProjectDistorted(aroundY, -25, -18, 95);
    var distortedTilted = ProjectDistorted(aroundX, -28, -15, 105);
    var distorted = PlanarCalib.EstimateDistorted(objectX, objectY, new[]
    {
        new PlanarCalib.View(distortedFront.U, distortedFront.V),
        new PlanarCalib.View(distortedTurned.U, distortedTurned.V),
        new PlanarCalib.View(distortedTilted.U, distortedTilted.V),
    });
    if (Math.Abs(distorted.K1 - trueK1) > 1e-4
        || Math.Abs(distorted.Fx - trueFx) > 1e-2 || Math.Abs(distorted.Fy - trueFy) > 1e-2
        || Math.Abs(distorted.Cx - trueCx) > 1e-2 || Math.Abs(distorted.Cy - trueCy) > 1e-2)
        throw new InvalidOperationException($"帶畸變的內參應接近 k1 -0.3、焦距 600/610，得到 k1 {distorted.K1:0.000} {distorted.Fx:0.00} {distorted.Fy:0.00} {distorted.Cx:0.00} {distorted.Cy:0.00}");

    ImageBuffer Board(double[,] rotation, double tx, double ty, double tz) =>
        ChessboardPhoto.Render(640, 480, new Intrinsics(trueFx, trueFy, trueCx, trueCy), rotation, tx, ty, tz, 5, 7, 10);
    (double X, double Y) ProjectBoard(double[,] rotation, double tx, double ty, double tz, double x, double y)
    {
        double cameraX = rotation[0, 0] * x + rotation[0, 1] * y + tx;
        double cameraY = rotation[1, 0] * x + rotation[1, 1] * y + ty;
        double cameraZ = rotation[2, 0] * x + rotation[2, 1] * y + tz;
        return (trueFx * cameraX / cameraZ + trueCx, trueFy * cameraY / cameraZ + trueCy);
    }
    PlanarCalib.View MatchBoard(double[,] rotation, double tx, double ty, double tz)
    {
        var found = ChessboardPhoto.FindCorners(Board(rotation, tx, ty, tz), 5, 7);
        var columns = new double[found.Column.Length];
        var rows = new double[found.Row.Length];
        var used = new bool[found.Column.Length];
        double worst = 0;
        string worstText = "";
        for (int rowIndex = 0; rowIndex < 5; rowIndex++)
        {
            for (int columnIndex = 0; columnIndex < 7; columnIndex++)
            {
                var expected = ProjectBoard(rotation, tx, ty, tz, columnIndex * 10, rowIndex * 10);
                int nearest = -1;
                double best = double.PositiveInfinity;
                for (int i = 0; i < found.Column.Length; i++)
                {
                    if (used[i])
                        continue;
                    double dx = found.Column[i] - expected.X;
                    double dy = found.Row[i] - expected.Y;
                    double distance = dx * dx + dy * dy;
                    if (distance < best)
                    {
                        best = distance;
                        nearest = i;
                    }
                }
                if (nearest < 0)
                    throw new InvalidOperationException("棋盤角點沒有對上");
                if (best > worst)
                {
                    worst = best;
                    worstText = $"({rowIndex},{columnIndex}) 差 {Math.Sqrt(best):0.00}，落在 {found.Column[nearest]:0.00},{found.Row[nearest]:0.00}，應在 {expected.X:0.00},{expected.Y:0.00}";
                }
                used[nearest] = true;
                columns[rowIndex * 7 + columnIndex] = found.Column[nearest];
                rows[rowIndex * 7 + columnIndex] = found.Row[nearest];
            }
        }
        if (worst > 0.75 * 0.75)
            throw new InvalidOperationException("棋盤角點偏了：" + worstText);
        return new PlanarCalib.View(columns, rows);
    }
    double photoYaw = 28 * Math.PI / 180;
    double photoPitch = 24 * Math.PI / 180;
    double cosPhotoYaw = Math.Cos(photoYaw);
    double sinPhotoYaw = Math.Sin(photoYaw);
    double cosPhotoPitch = Math.Cos(photoPitch);
    double sinPhotoPitch = Math.Sin(photoPitch);
    var photoAroundY = new double[,] { { cosPhotoYaw, 0, sinPhotoYaw }, { 0, 1, 0 }, { -sinPhotoYaw, 0, cosPhotoYaw } };
    var photoAroundX = new double[,] { { 1, 0, 0 }, { 0, cosPhotoPitch, -sinPhotoPitch }, { 0, sinPhotoPitch, cosPhotoPitch } };
    var photoFront = MatchBoard(identity, -30, -20, 150);
    var photoTurned = MatchBoard(photoAroundY, -30, -20, 170);
    var photoTilted = MatchBoard(photoAroundX, -30, -20, 165);
    var fromPhotos = PlanarCalib.Estimate(objectX, objectY, new[] { photoFront, photoTurned, photoTilted });
    if (Math.Abs(fromPhotos.Fx - trueFx) > 8 || Math.Abs(fromPhotos.Fy - trueFy) > 8
        || Math.Abs(fromPhotos.Cx - trueCx) > 2 || Math.Abs(fromPhotos.Cy - trueCy) > 2)
        throw new InvalidOperationException($"從棋盤圖估出的內參應接近 600、610、320、240，得到 {fromPhotos.Fx:0.00} {fromPhotos.Fy:0.00} {fromPhotos.Cx:0.00} {fromPhotos.Cy:0.00}");

    var block = new byte[64 * 64];
    for (int row = 16; row < 48; row++)
        for (int col = 16; col < 48; col++)
            block[row * 64 + col] = 255;
    var shifted = new byte[96 * 96];
    for (int row = 36; row < 68; row++)
        for (int col = 31; col < 63; col++)
            shifted[row * 96 + col] = 255;
    var squareHits = Operators.FindShape(ImageBuffer.Gray(96, 96, shifted), ImageBuffer.Gray(64, 64, block), 8, 8, 55, 55);
    if (squareHits.Length < 1)
        throw new InvalidOperationException("平移的方塊應找得到");
    var square = squareHits.OrderByDescending(hit => hit.Score).First();
    double squareRow = square.Row - 51.5;
    double squareCol = square.Column - 46.5;
    if (squareRow * squareRow + squareCol * squareCol > 0.45 * 0.45)
        throw new InvalidOperationException($"方塊中心應在列 51.5、行 46.5 的 0.45 像素內，得到 {square.Row:0.000},{square.Column:0.000} 角度 {square.Angle * 180 / Math.PI:0.00} 分 {square.Score:0.00}");
    double squareDegrees = square.Angle * 180 / Math.PI;
    double squareMod = squareDegrees % 90;
    if (squareMod < 0)
        squareMod += 90;
    if (Math.Min(squareMod, 90 - squareMod) > 1)
        throw new InvalidOperationException($"方塊角度應靠近 90 度的倍數，得到 {squareDegrees:0.00}");
    var squareNcc = Operators.FindNcc(ImageBuffer.Gray(96, 96, shifted), ImageBuffer.Gray(64, 64, block), 8, 8, 55, 55);
    if (squareNcc.Length < 1)
        throw new InvalidOperationException("正規相關應找得到平移的方塊");
    var squareCorr = squareNcc.OrderByDescending(hit => hit.Score).First();
    double nccRow = squareCorr.Row - 51.5;
    double nccCol = squareCorr.Column - 46.5;
    if (nccRow * nccRow + nccCol * nccCol > 0.75 * 0.75)
        throw new InvalidOperationException($"正規相關的方塊中心應在列 51.5、行 46.5 的 0.75 像素內，得到 {squareCorr.Row:0.000},{squareCorr.Column:0.000} 角度 {squareCorr.Angle * 180 / Math.PI:0.00} 分 {squareCorr.Score:0.00}");
    double nccDegrees = squareCorr.Angle * 180 / Math.PI;
    double nccMod = nccDegrees % 90;
    if (nccMod < 0)
        nccMod += 90;
    if (Math.Min(nccMod, 90 - nccMod) > 1)
        throw new InvalidOperationException($"正規相關的方塊角度應靠近 90 度的倍數，得到 {nccDegrees:0.00}");
    var inverted = new byte[shifted.Length];
    for (int i = 0; i < shifted.Length; i++)
        inverted[i] = (byte)(255 - shifted[i]);
    var samePolarity = Operators.FindNcc(ImageBuffer.Gray(96, 96, inverted), ImageBuffer.Gray(64, 64, block), 8, 8, 55, 55);
    if (samePolarity.Any(hit =>
        {
            double dRow = hit.Row - 51.5;
            double dCol = hit.Column - 46.5;
            return dRow * dRow + dCol * dCol <= 3 * 3;
        }))
        throw new InvalidOperationException("沒開反相時，黑白對調的方塊不該算對上");
    var flipped = Operators.FindNcc(ImageBuffer.Gray(96, 96, inverted), ImageBuffer.Gray(64, 64, block), 8, 8, 55, 55, ignoreGlobalPolarity: true);
    if (flipped.Length < 1)
        throw new InvalidOperationException("開了反相應找得到黑白對調的方塊");
    var flippedHit = flipped.OrderByDescending(hit => hit.Score).First();
    double flippedRow = flippedHit.Row - 51.5;
    double flippedCol = flippedHit.Column - 46.5;
    if (flippedRow * flippedRow + flippedCol * flippedCol > 0.75 * 0.75)
        throw new InvalidOperationException($"反相後的方塊中心應在 0.75 像素內，得到 {flippedHit.Row:0.000},{flippedHit.Column:0.000} 分 {flippedHit.Score:0.00}");

    var template = Operators.ReadImage(SampleFile("shape_template.png"));
    var scene = Operators.ReadImage(SampleFile("shapes_scene.png"));
    var found = Operators.FindShape(scene, template, 15, 15, 164, 164);
    var expected = new (double Row, double Column, double Angle)[]
    {
        (130.107, 160.439, 0.1545),
        (359.343, 169.994, -0.4662),
        (124.702, 469.511, 0.5583),
        (349.923, 479.0, 1.1242),
    };
    if (found.Length < 4)
        throw new InvalidOperationException("場景裡應找到 4 個，得到 " + found.Length + "：" + string.Join("; ", found.Select(hit => $"{hit.Row:0.00},{hit.Column:0.00},{hit.Angle * 180 / Math.PI:0.00},{hit.Score:0.00}")));
    int fractional = 0;
    foreach (var pose in expected)
    {
        var hit = found.OrderBy(item =>
        {
            double dRow = item.Row - pose.Row;
            double dCol = item.Column - pose.Column;
            return dRow * dRow + dCol * dCol;
        }).First();
        double dRow = hit.Row - pose.Row;
        double dCol = hit.Column - pose.Column;
        double rowPart = Math.Abs(hit.Row - Math.Round(hit.Row));
        double colPart = Math.Abs(hit.Column - Math.Round(hit.Column));
        if (rowPart > 0.02 || colPart > 0.02)
            fractional++;
        double dAngle = hit.Angle - pose.Angle;
        while (dAngle > Math.PI)
            dAngle -= 2 * Math.PI;
        while (dAngle < -Math.PI)
            dAngle += 2 * Math.PI;
        if (dRow * dRow + dCol * dCol > 1.5 * 1.5 || Math.Abs(dAngle) > 1.0 * Math.PI / 180.0)
            throw new InvalidOperationException($"沒有對上 Python 的 ({pose.Row:0.0},{pose.Column:0.0},{pose.Angle * 180 / Math.PI:0.00}°)。C# 得到 {hit.Row:0.00},{hit.Column:0.00},{hit.Angle * 180 / Math.PI:0.00}°");
    }
    if (fractional < 3)
        throw new InvalidOperationException("次像素精修後，四個裡至少三個的列或行要離開整數。得到 " + string.Join("; ", found.Select(item => $"{item.Row:0.00},{item.Column:0.00}")));

    var correlated = Operators.FindNcc(scene, template, 15, 15, 164, 164);
    if (correlated.Length < 4)
        throw new InvalidOperationException("正規相關應找到 4 個，得到 " + correlated.Length + "：" + string.Join("; ", correlated.Select(hit => $"{hit.Row:0.00},{hit.Column:0.00},{hit.Angle * 180 / Math.PI:0.00},{hit.Score:0.00}")));
    foreach (var pose in expected)
    {
        var hit = correlated.OrderBy(item =>
        {
            double dRow = item.Row - pose.Row;
            double dCol = item.Column - pose.Column;
            return dRow * dRow + dCol * dCol;
        }).First();
        double dRow = hit.Row - pose.Row;
        double dCol = hit.Column - pose.Column;
        double dAngle = hit.Angle - pose.Angle;
        while (dAngle > Math.PI)
            dAngle -= 2 * Math.PI;
        while (dAngle < -Math.PI)
            dAngle += 2 * Math.PI;
        if (dRow * dRow + dCol * dCol > 1.0 * 1.0 || Math.Abs(dAngle) > 1.5 * Math.PI / 180.0)
            throw new InvalidOperationException($"正規相關沒有對上 Python 的 ({pose.Row:0.0},{pose.Column:0.0},{pose.Angle * 180 / Math.PI:0.00}°)。C# 得到 {hit.Row:0.00},{hit.Column:0.00},{hit.Angle * 180 / Math.PI:0.00}° 分 {hit.Score:0.00}");
    }

    Expect(GrayConvert.Bgr(10, 20, 30), 22, "灰階 10,20,30");
    Expect(GrayConvert.Bgr(255, 128, 0), 104, "灰階 255,128,0");
    Expect(GrayConvert.Bgr(1, 2, 3), 2, "灰階 1,2,3");
    Expect(GrayConvert.Bgr(0, 0, 255), 76, "灰階 0,0,255");
    Expect(GrayConvert.Bgr(68, 0, 153), 53, "灰階 68,0,153");

    var image = ImageBuffer.Gray(4, 1, new byte[] { 0, 128, 255, 10 });
    var kept = Operators.Threshold(image, 128, 255);
    if (kept.Rows.Length != 1 || kept.Columns[0] != 1 || kept.Lengths[0] != 2)
        throw new InvalidOperationException("相鄰的 128 和 255 應該是同一段行程");
    var empty = Operators.Threshold(image, 5, 4);
    if (empty.Area != 0)
        throw new InvalidOperationException("最小值比最大值大時應該是空區域");
    var above = Operators.Threshold(image, 256, 400);
    if (above.Area != 0)
        throw new InvalidOperationException("門檻高於 255 不該留下像素");

    var diagonal = Operators.Threshold(ImageBuffer.Gray(3, 3, new byte[]
    {
        0, 255, 0,
        255, 0, 0,
        0, 0, 0,
    }), 1, 255);
    var one = Operators.Connection(diagonal);
    if (one.Length != 1 || one[0].Area != 2)
        throw new InvalidOperationException($"斜角應該是 1 個物件，得到 {one.Length}");

    var dots = new byte[7 * 12];
    dots[3 * 12 + 1] = 255;
    dots[3 * 12 + 4] = 255;
    dots[3 * 12 + 10] = 255;
    var parts = Operators.Connection(Operators.Threshold(ImageBuffer.Gray(12, 7, dots), 1, 255));
    if (parts.Length != 3)
        throw new InvalidOperationException($"三個點應該是 3 個物件，得到 {parts.Length}");
    if (parts[0].Columns[0] != 1 || parts[1].Columns[0] != 4 || parts[2].Columns[0] != 10)
        throw new InvalidOperationException("物件沒有依掃描順序排列");
    var dotRegion = Operators.Threshold(ImageBuffer.Gray(12, 7, dots), 1, 255);
    if (Operators.Connection(dotRegion, 3).Length != 2)
        throw new InvalidOperationException("距離 3 應該併成 2 個");
    var merged = Operators.Connection(dotRegion, 6);
    if (merged.Length != 1 || merged[0].Area != 3)
        throw new InvalidOperationException("距離 6 應該併成 1 個");
    if (Operators.Count(parts) != 3)
        throw new InvalidOperationException("三個點的個數不是 3");
    CompareRegionTrace();
    CompareRegionSplit();
    CompareRegionSector();
    CompareRegionThick();
    CompareRegionOverlap();
    CompareRegionDistance();
    CompareRegionSide();
    CompareRegionPartition();
    CompareRegionDefect();
    CompareRegionNest();
    CompareRegionBorder();
    CompareRegionNeighbor();
    CompareRegionMatch();
    CompareRegionAlign();
    CompareRegionGrid();
    CompareRegionStripe();
    CompareRegionSymmetry();
    CompareRegionEnd();
    CompareRegionHole();
    CompareRegionWindow();
    CompareRegionFill();
    CompareRegionLast();
    CompareGrayRestore();
    CompareGrayNoise();
    CompareOpticalFlow();
    CompareFft();
    CompareSegmentSplit();
    CompareGauge();
    var center = Operators.AreaCenterOf(one)[0];
    if (center.Area != 2 || Math.Abs(center.Row - 0.5) > 1e-9 || Math.Abs(center.Column - 0.5) > 1e-9)
        throw new InvalidOperationException($"斜角重心應是 0.5, 0.5，得到 {center.Row}, {center.Column}");

    var frame = ImageFrame.Gray(3, 3, new byte[9]);
    var dest = new byte[3 * 3 * 4];
    FrameComposer.Render(frame, new ScreenMap(0, 0, 3, 3, 0, 0, 3, 3), Operators.Overlays(one), dest, 3, 3);
    int red = dest[(0 * 3 + 1) * 4 + 2];
    if (red < 200)
        throw new InvalidOperationException($"行程沒有畫上影像，紅色通道是 {red}");
}

static string SampleFile(string name)
{
    var dir = new DirectoryInfo(Directory.GetCurrentDirectory());
    while (dir != null)
    {
        string path = Path.Combine(dir.FullName, "samples", name);
        if (File.Exists(path))
            return path;
        dir = dir.Parent;
    }
    throw new FileNotFoundException($"找不到 samples/{name}。請在存放 samples 的那一層，或它的子目錄裡執行。");
}

static void Compare(string path)
{
    var json = File.ReadAllText(path);
    var file = JsonSerializer.Deserialize<CompareFile>(json, new JsonSerializerOptions { PropertyNameCaseInsensitive = true })
        ?? throw new InvalidOperationException("對照檔是空的");
    if (file.Cases == null || file.Cases.Length == 0)
        throw new InvalidOperationException("對照檔沒有案例");
    foreach (var item in file.Cases)
    {
        var image = Operators.ReadImage(item.Path ?? throw new InvalidOperationException("缺少路徑"));
        if (image.Width != item.Width || image.Height != item.Height || image.Channels != item.Channels)
            throw new InvalidOperationException($"{item.Path} 尺寸 {image.Width}x{image.Height}x{image.Channels}，對照是 {item.Width}x{item.Height}x{item.Channels}");
        var expectedPixels = Convert.FromBase64String(item.Pixels ?? "");
        if (expectedPixels.Length != image.Pixels.Length || !expectedPixels.AsSpan().SequenceEqual(image.Pixels))
            throw new InvalidOperationException($"{item.Path} 的像素和 Python 不同");
        var region = Operators.Threshold(image, item.Min, item.Max);
        ExpectSameRuns(region, item.Threshold, item.Path + " 二值化");
        var parts = Operators.Connection(region);
        var expectedParts = item.Components ?? Array.Empty<int[][]>();
        if (parts.Length != expectedParts.Length)
            throw new InvalidOperationException($"{item.Path} 連通 {parts.Length} 個，Python 是 {expectedParts.Length} 個");
        for (int index = 0; index < parts.Length; index++)
            ExpectSameRuns(parts[index], expectedParts[index], item.Path + " 物件 " + index);
        if (Operators.Count(parts) != item.Count)
            throw new InvalidOperationException($"{item.Path} 個數 {Operators.Count(parts)}，Python 是 {item.Count}");
        var centers = Operators.AreaCenterOf(parts);
        var expectedCenters = item.Centers ?? Array.Empty<double[]>();
        if (centers.Length != expectedCenters.Length)
            throw new InvalidOperationException($"{item.Path} 重心 {centers.Length} 個，Python 是 {expectedCenters.Length} 個");
        for (int index = 0; index < centers.Length; index++)
        {
            var expected = expectedCenters[index];
            if (expected.Length != 3 || centers[index].Area != (int)expected[0]
                || Math.Abs(centers[index].Row - expected[1]) > 1e-6
                || Math.Abs(centers[index].Column - expected[2]) > 1e-6)
                throw new InvalidOperationException($"{item.Path} 第 {index} 個重心");
        }
    }
    if (file.Ops != null)
    {
        foreach (var item in file.Ops)
            RunOp(item);
        Console.WriteLine($"對照 {file.Ops.Length} 個區域算子通過");
    }
    Console.WriteLine($"對照 {file.Cases.Length} 張圖通過");
}

static void RunOp(Op item)
{
    string name = item.Name ?? item.Kind ?? "算子";
    switch (item.Kind)
    {
        case "connection":
        {
            var region = RegionFrom(item.Width, item.Height, item.Runs);
            var parts = Operators.Connection(region, item.Distance);
            ExpectComponents(parts, item.Components, name);
            break;
        }
        case "morph":
        {
            var region = RegionFrom(item.Width, item.Height, item.Runs);
            Region result = item.Mode switch
            {
                "dilate" => Operators.DilateRectangle(region, item.KernelWidth, item.KernelHeight),
                "erode" => Operators.ErodeRectangle(region, item.KernelWidth, item.KernelHeight),
                "open" => Operators.OpenRectangle(region, item.KernelWidth, item.KernelHeight),
                "close" => Operators.CloseRectangle(region, item.KernelWidth, item.KernelHeight),
                "fill" => Operators.FillUp(region),
                "complement" => Operators.Complement(region),
                "dilateCircle" => Operators.DilateCircle(region, item.Distance),
                "erodeCircle" => Operators.ErodeCircle(region, item.Distance),
                "openCircle" => Operators.OpenCircle(region, item.Distance),
                "closeCircle" => Operators.CloseCircle(region, item.Distance),
                "inner" => Operators.Boundary(region, "inner"),
                "outer" => Operators.Boundary(region, "outer"),
                _ => throw new InvalidOperationException(name),
            };
            ExpectSameRuns(result, item.Out, name);
            break;
        }
        case "bool":
        {
            var left = RegionFrom(item.Width, item.Height, item.Left);
            var right = RegionFrom(item.Width, item.Height, item.Right);
            Region result = item.Mode switch
            {
                "union" => Operators.Union(left, right),
                "intersection" => Operators.Intersection(left, right),
                "difference" => Operators.Difference(left, right),
                _ => throw new InvalidOperationException(name),
            };
            ExpectSameRuns(result, item.Out, name);
            break;
        }
        case "shape":
        {
            var objects = ObjectsFrom(item.Width, item.Height, item.Objects);
            var kept = Operators.SelectShape(objects, new[] { item.Feature ?? "area" }, "and", new[] { item.Minimum }, new[] { item.Maximum });
            var indexes = item.Kept ?? Array.Empty<int>();
            if (kept.Length != indexes.Length)
                throw new InvalidOperationException($"{name} 留下 {kept.Length} 個，Python 是 {indexes.Length} 個");
            for (int i = 0; i < kept.Length; i++)
                ExpectSameRuns(kept[i], item.Objects![indexes[i]], name + " " + indexes[i]);
            break;
        }
        case "tone":
        {
            var image = ImageBuffer.Gray(item.Width, item.Height, Convert.FromBase64String(item.Pixels ?? ""));
            var objects = ObjectsFrom(item.Width, item.Height, item.Objects);
            var tone = Operators.IntensityOf(objects, image);
            var means = item.Means ?? Array.Empty<double>();
            var deviations = item.Deviations ?? Array.Empty<double>();
            if (tone.Length != means.Length)
                throw new InvalidOperationException($"{name} 亮度個數不同");
            for (int i = 0; i < tone.Length; i++)
            {
                if (Math.Abs(tone[i].Mean - means[i]) > 1e-6 || Math.Abs(tone[i].Deviation - deviations[i]) > 1e-6)
                    throw new InvalidOperationException($"{name} 第 {i} 個亮度 {tone[i].Mean} / {tone[i].Deviation}");
            }
            break;
        }
        case "gray":
        {
            var pixels = Convert.FromBase64String(item.Pixels ?? "");
            var image = item.Channels == 1
                ? ImageBuffer.Gray(item.Width, item.Height, pixels)
                : ImageBuffer.Bgr(item.Width, item.Height, pixels);
            var values = Operators.GrayAt(image, item.Row, item.Column);
            var expected = item.Values ?? Array.Empty<int>();
            if (values.Length != expected.Length)
                throw new InvalidOperationException($"{name} 灰階長度 {values.Length}");
            for (int i = 0; i < values.Length; i++)
            {
                if (values[i] != expected[i])
                    throw new InvalidOperationException($"{name} 灰階 {values[i]}，Python {expected[i]}");
            }
            break;
        }
        case "rect":
        {
            var rect = item.Width == 0
                ? Operators.Rectangle(item.Row1, item.Column1, item.Row2, item.Column2)
                : Operators.Rectangle(ImageBuffer.Gray(item.Width, item.Height, new byte[item.Width * item.Height]), item.Row1, item.Column1, item.Row2, item.Column2);
            ExpectSameRuns(rect, item.Out, name);
            break;
        }
        case "reduce":
        {
            var pixels = Convert.FromBase64String(item.Pixels ?? "");
            var image = item.Channels == 1
                ? ImageBuffer.Gray(item.Width, item.Height, pixels)
                : ImageBuffer.Bgr(item.Width, item.Height, pixels);
            var window = RegionFrom(item.Width, item.Height, item.Runs);
            var reduced = item.Mode == "change" ? Operators.ChangeDomain(image, window) : Operators.ReduceDomain(image, window);
            if (item.Second != null)
                reduced = Operators.ReduceDomain(reduced, RegionFrom(item.Width, item.Height, item.Second));
            if (item.Min != 0 || item.Max != 0)
                ExpectSameRuns(Operators.Threshold(reduced, item.Min, item.Max), item.Out, name);
            if (!string.IsNullOrEmpty(item.Display))
            {
                var shown = reduced.ForDisplay();
                var expected = Convert.FromBase64String(item.Display);
                if (shown.Length != expected.Length || !shown.AsSpan().SequenceEqual(expected))
                    throw new InvalidOperationException($"{name} 的顯示像素和 Python 不同");
            }
            break;
        }
        case "paint":
        {
            var pixels = Convert.FromBase64String(item.Pixels ?? "");
            var image = item.Channels == 1
                ? ImageBuffer.Gray(item.Width, item.Height, pixels)
                : ImageBuffer.Bgr(item.Width, item.Height, pixels);
            if (item.Runs != null)
                image = Operators.ReduceDomain(image, RegionFrom(item.Width, item.Height, item.Runs));
            var area = RegionFrom(item.Width, item.Height, item.Left);
            var painted = item.Mode == "over"
                ? Operators.Overpaint(area, image, item.Gray, item.Feature ?? "fill")
                : Operators.Paint(area, image, item.Gray, item.Feature ?? "fill");
            var expected = Convert.FromBase64String(item.Display ?? "");
            if (!painted.Pixels.AsSpan().SequenceEqual(expected))
                throw new InvalidOperationException($"{name} 塗完的像素和 Python 不同");
            break;
        }
        case "crop":
        {
            var pixels = Convert.FromBase64String(item.Pixels ?? "");
            var image = ImageBuffer.Gray(item.Width, item.Height, pixels);
            if (item.Runs != null)
                image = Operators.ReduceDomain(image, RegionFrom(item.Width, item.Height, item.Runs));
            var cropped = Operators.Crop(image, item.Row1, item.Column1, item.Row2, item.Column2);
            var expected = Convert.FromBase64String(item.Display ?? "");
            if (cropped.Width != item.KernelWidth || cropped.Height != item.KernelHeight || !cropped.Pixels.AsSpan().SequenceEqual(expected))
                throw new InvalidOperationException($"{name} 裁切後的像素和 Python 不同");
            ExpectSameRuns(cropped.Domain ?? Operators.DomainOf(cropped), item.Out, name + " 定義域");
            break;
        }
        case "bounds":
        {
            var objects = ObjectsFrom(item.Width, item.Height, item.Objects);
            var bounds = Operators.Bounds(objects);
            var expected = item.Rects ?? Array.Empty<int[]>();
            if (bounds.Length != expected.Length)
                throw new InvalidOperationException($"{name} 外接矩形個數不同");
            for (int i = 0; i < bounds.Length; i++)
            {
                var box = bounds[i];
                var want = expected[i];
                if (box.Row1 != want[0] || box.Column1 != want[1] || box.Row2 != want[2] || box.Column2 != want[3])
                    throw new InvalidOperationException($"{name} 第 {i} 個外接矩形");
            }
            break;
        }
        default:
            throw new InvalidOperationException("不認識的對照 " + item.Kind);
    }
}

static Region RegionFrom(int width, int height, int[][]? runs)
{
    runs ??= Array.Empty<int[]>();
    var rows = new int[runs.Length];
    var columns = new int[runs.Length];
    var lengths = new int[runs.Length];
    for (int i = 0; i < runs.Length; i++)
    {
        rows[i] = runs[i][0];
        columns[i] = runs[i][1];
        lengths[i] = runs[i][2];
    }
    return new Region(width, height, rows, columns, lengths);
}

static Region[] ObjectsFrom(int width, int height, int[][][]? objects)
{
    objects ??= Array.Empty<int[][]>();
    var regions = new Region[objects.Length];
    for (int i = 0; i < objects.Length; i++)
        regions[i] = RegionFrom(width, height, objects[i]);
    return regions;
}

static void ExpectComponents(Region[] parts, int[][][]? expected, string label)
{
    expected ??= Array.Empty<int[][]>();
    if (parts.Length != expected.Length)
        throw new InvalidOperationException($"{label} 連通 {parts.Length} 個，Python 是 {expected.Length} 個");
    for (int i = 0; i < parts.Length; i++)
        ExpectSameRuns(parts[i], expected[i], label + " 物件 " + i);
}

static void Expect(int actual, int expected, string label)
{
    if (actual != expected)
        throw new InvalidOperationException($"{label} 應是 {expected}，得到 {actual}");
}

static void PoseNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var block = new byte[64 * 64];
    for (int row = 16; row < 48; row++)
        for (int col = 16; col < 48; col++)
            block[row * 64 + col] = 255;
    var shifted = new byte[96 * 96];
    for (int row = 36; row < 68; row++)
        for (int col = 31; col < 63; col++)
            shifted[row * 96 + col] = 255;
    var scene = ImageBuffer.Gray(96, 96, shifted);
    var template = ImageBuffer.Gray(64, 64, block);
    bool previous = NativeCore.UseNative;
    var nativeHits = Operators.FindShape(scene, template, 8, 8, 55, 55);
    NativeCore.UseNative = false;
    var managedHits = Operators.FindShape(scene, template, 8, 8, 55, 55);
    NativeCore.UseNative = true;
    if (nativeHits.Length != managedHits.Length || nativeHits.Length < 1)
        throw new InvalidOperationException($"形狀命中 {nativeHits.Length} 個，C# {managedHits.Length} 個");
    for (int i = 0; i < managedHits.Length; i++)
    {
        if (Math.Abs(nativeHits[i].Row - managedHits[i].Row) > 1e-6
            || Math.Abs(nativeHits[i].Column - managedHits[i].Column) > 1e-6
            || Math.Abs(nativeHits[i].Angle - managedHits[i].Angle) > 1e-6
            || Math.Abs(nativeHits[i].Score - managedHits[i].Score) > 1e-6)
            throw new InvalidOperationException($"姿態和 C# 不同：{nativeHits[i].Row},{nativeHits[i].Column} 角度 {nativeHits[i].Angle} 分 {nativeHits[i].Score}");
    }
    var best = nativeHits.OrderByDescending(hit => hit.Score).First();
    double dRow = best.Row - 51.5;
    double dCol = best.Column - 46.5;
    if (dRow * dRow + dCol * dCol > 0.45 * 0.45)
        throw new InvalidOperationException($"方塊中心應在 51.5,46.5 的 0.45 內，得到 {best.Row},{best.Column}");
    var benchScene = new byte[192 * 192];
    var benchTemplate = new byte[96 * 96];
    for (int row = 20; row <= 75; row++)
        for (int col = 20; col <= 75; col++)
            benchTemplate[row * 96 + col] = 255;
    for (int row = 60; row <= 115; row++)
        for (int col = 70; col <= 125; col++)
            benchScene[row * 192 + col] = 255;
    var benchSceneImage = ImageBuffer.Gray(192, 192, benchScene);
    var benchTemplateImage = ImageBuffer.Gray(96, 96, benchTemplate);
    Operators.FindShape(benchSceneImage, benchTemplateImage, 20, 20, 75, 75);
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 6; i++)
        Operators.FindShape(benchSceneImage, benchTemplateImage, 20, 20, 75, 75);
    watch.Stop();
    double nativeMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = false;
    Operators.FindShape(benchSceneImage, benchTemplateImage, 20, 20, 75, 75);
    watch.Restart();
    for (int i = 0; i < 6; i++)
        Operators.FindShape(benchSceneImage, benchTemplateImage, 20, 20, 75, 75);
    watch.Stop();
    double managedMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = previous;
    Console.WriteLine("姿態原生檢查通過");
    Console.WriteLine($"192 場景找方塊共 6 次：原生 {nativeMs:0.0} ms，C# {managedMs:0.0} ms，加速 {managedMs / nativeMs:0.0} 倍");
}

static void FitNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var straight = Operators.FitLine(new (double Row, double Col)[]
    {
        (0, 0), (0, 10), (8, 15), (0, 20), (0, 30),
    });
    bool At(double row, double col, double wantRow, double wantCol) =>
        Math.Abs(row - wantRow) < 1e-6 && Math.Abs(col - wantCol) < 1e-6;
    bool lineEnds =
        (At(straight.RowBegin, straight.ColBegin, 0, 0) && At(straight.RowEnd, straight.ColEnd, 0, 30))
        || (At(straight.RowBegin, straight.ColBegin, 0, 30) && At(straight.RowEnd, straight.ColEnd, 0, 0));
    if (!lineEnds)
        throw new InvalidOperationException($"飛點不該把直線拉走，得到 ({straight.RowBegin},{straight.ColBegin})-({straight.RowEnd},{straight.ColEnd})");
    var circle = Operators.FitCircle(new (double Row, double Col)[]
    {
        (50, 100), (60, 97.3205080757), (67.3205080757, 90), (70, 80),
        (67.3205080757, 70), (60, 62.6794919243), (50, 60), (40, 62.6794919243),
        (32.6794919243, 70), (30, 80), (32.6794919243, 90), (40, 97.3205080757),
        (50, 108),
    });
    if (Math.Abs(circle.Row - 50) > 1e-6 || Math.Abs(circle.Column - 80) > 1e-6 || Math.Abs(circle.Radius - 20) > 1e-6)
        throw new InvalidOperationException($"飛點不該把圓拉走，得到列 {circle.Row} 行 {circle.Column} 半徑 {circle.Radius}");
    var noisyLine = new (double Row, double Col)[240];
    for (int i = 0; i < noisyLine.Length; i++)
        noisyLine[i] = (i * 0.5, 3 + i * 0.25);
    noisyLine[10] = (80, -40);
    noisyLine[90] = (-30, 200);
    var noisyCircle = new (double Row, double Col)[360];
    for (int i = 0; i < noisyCircle.Length; i++)
    {
        double angle = i * Math.PI / 180.0;
        noisyCircle[i] = (40 + 25 * Math.Sin(angle), 70 + 25 * Math.Cos(angle));
    }
    noisyCircle[4] = (400, 400);
    noisyCircle[200] = (-80, 10);
    bool previous = NativeCore.UseNative;
    var nativeLine = Operators.FitLine(noisyLine);
    var nativeCircle = Operators.FitCircle(noisyCircle);
    NativeCore.UseNative = false;
    var managedLine = Operators.FitLine(noisyLine);
    var managedCircle = Operators.FitCircle(noisyCircle);
    NativeCore.UseNative = true;
    if (Math.Abs(nativeLine.RowBegin - managedLine.RowBegin) > 1e-9 || Math.Abs(nativeLine.ColBegin - managedLine.ColBegin) > 1e-9
        || Math.Abs(nativeLine.RowEnd - managedLine.RowEnd) > 1e-9 || Math.Abs(nativeLine.ColEnd - managedLine.ColEnd) > 1e-9)
        throw new InvalidOperationException("直線和 C# 後備不同");
    if (Math.Abs(nativeCircle.Row - managedCircle.Row) > 1e-9 || Math.Abs(nativeCircle.Column - managedCircle.Column) > 1e-9
        || Math.Abs(nativeCircle.Radius - managedCircle.Radius) > 1e-9)
        throw new InvalidOperationException($"圓和 C# 後備不同：{nativeCircle.Row} {nativeCircle.Column} {nativeCircle.Radius}");
    var benchLine = new (double Row, double Col)[4000];
    var benchCircle = new (double Row, double Col)[4000];
    for (int i = 0; i < benchLine.Length; i++)
    {
        benchLine[i] = (i * 0.2, 10 + i * 0.05 + (i % 17 == 0 ? 30 : 0));
        double angle = i * 0.01;
        benchCircle[i] = (100 + 40 * Math.Sin(angle), 50 + 40 * Math.Cos(angle) + (i % 23 == 0 ? 80 : 0));
    }
    Operators.FitLine(benchLine);
    Operators.FitCircle(benchCircle);
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 30; i++)
    {
        Operators.FitLine(benchLine);
        Operators.FitCircle(benchCircle);
    }
    watch.Stop();
    double nativeMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = false;
    Operators.FitLine(benchLine);
    Operators.FitCircle(benchCircle);
    watch.Restart();
    for (int i = 0; i < 30; i++)
    {
        Operators.FitLine(benchLine);
        Operators.FitCircle(benchCircle);
    }
    watch.Stop();
    double managedMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = previous;
    Console.WriteLine("擬合原生檢查通過");
    Console.WriteLine($"4000 點直線加圓共 30 次：原生 {nativeMs:0.0} ms，C# {managedMs:0.0} ms，加速 {managedMs / nativeMs:0.0} 倍");
}

static void LinkNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var step = new byte[24 * 32];
    for (int row = 0; row < 24; row++)
        for (int col = 16; col < 32; col++)
            step[row * 32 + col] = 255;
    var edges = Operators.EdgesSubPix(ImageBuffer.Gray(32, 24, step), 1, 20, 40);
    if (edges.Length != 1 || edges[0].Length != 24)
        throw new InvalidOperationException($"階躍應是 1 條 24 點的邊緣，得到 {edges.Length} 條");
    foreach (var point in edges[0])
    {
        if (Math.Abs(point.Column - 15.5) > 1e-3)
            throw new InvalidOperationException($"邊緣應在行 15.5，得到 {point.Column}");
    }
    if (Math.Abs(edges[0][0].Row) > 1e-3 || Math.Abs(edges[0][^1].Row - 23) > 1e-3)
        throw new InvalidOperationException($"邊緣應從列 0 到列 23，得到 {edges[0][0].Row} 到 {edges[0][^1].Row}");
    var slanted = new byte[36 * 48];
    for (int row = 0; row < 36; row++)
        for (int col = 0; col < 48; col++)
            slanted[row * 48 + col] = (byte)(col > row + 8 ? 200 : 20);
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managedSlant = Operators.EdgesSubPix(ImageBuffer.Gray(48, 36, slanted), 1.2, 15, 30);
    NativeCore.UseNative = true;
    var nativeSlant = Operators.EdgesSubPix(ImageBuffer.Gray(48, 36, slanted), 1.2, 15, 30);
    ExpectChains(nativeSlant, managedSlant, "斜向");
    var grid = new byte[480 * 360];
    for (int row = 0; row < 360; row++)
        for (int col = 0; col < 480; col++)
            grid[row * 480 + col] = (byte)(((row / 6) + (col / 6)) % 2 == 0 ? 0 : 255);
    var gridImage = ImageBuffer.Gray(480, 360, grid);
    var nativeGrid = Operators.EdgesSubPix(gridImage, 1, 20, 40);
    NativeCore.UseNative = false;
    var managedGrid = Operators.EdgesSubPix(gridImage, 1, 20, 40);
    NativeCore.UseNative = true;
    ExpectChains(nativeGrid, managedGrid, "格子");
    Operators.EdgesSubPix(gridImage, 1, 20, 40);
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 4; i++)
        Operators.EdgesSubPix(gridImage, 1, 20, 40);
    watch.Stop();
    double nativeMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = false;
    Operators.EdgesSubPix(gridImage, 1, 20, 40);
    watch.Restart();
    for (int i = 0; i < 4; i++)
        Operators.EdgesSubPix(gridImage, 1, 20, 40);
    watch.Stop();
    double managedMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = previous;
    Console.WriteLine("串鏈原生檢查通過");
    Console.WriteLine($"480×360 格子邊緣共 4 次：原生 {nativeMs:0.0} ms，C# {managedMs:0.0} ms，加速 {managedMs / nativeMs:0.0} 倍");
}

static void ExpectChains(EdgePoint[][] actual, EdgePoint[][] expected, string label)
{
    if (actual.Length != expected.Length)
        throw new InvalidOperationException($"{label} 邊緣 {actual.Length} 條，C# {expected.Length} 條");
    for (int chain = 0; chain < expected.Length; chain++)
    {
        if (actual[chain].Length != expected[chain].Length)
            throw new InvalidOperationException($"{label} 第 {chain} 條點數 {actual[chain].Length}，C# {expected[chain].Length}");
        for (int point = 0; point < expected[chain].Length; point++)
        {
            if (Math.Abs(actual[chain][point].Row - expected[chain][point].Row) > 1e-4
                || Math.Abs(actual[chain][point].Column - expected[chain][point].Column) > 1e-4)
                throw new InvalidOperationException($"{label} 第 {chain} 條第 {point} 點不同");
        }
    }
}

static void RotateNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var turnedBand = new byte[40 * 40];
    for (int row = 16; row <= 23; row++)
        for (int column = 0; column < 40; column++)
            turnedBand[row * 40 + column] = 255;
    var band = ImageBuffer.Gray(40, 40, turnedBand);
    bool previous = NativeCore.UseNative;
    var nativeBand = Operators.RotateNearest(band, 90);
    NativeCore.UseNative = false;
    var managedBand = Operators.RotateNearest(band, 90);
    NativeCore.UseNative = true;
    ExpectSameImage(nativeBand, managedBand, "轉 90 度");
    var turnedWidth = Operators.MeasureWidth(nativeBand, 20);
    if (Math.Abs(turnedWidth.Width - 8) > 1e-6)
        throw new InvalidOperationException($"轉正後的寬度應是 8，得到 {turnedWidth.Width}");
    var pattern = new byte[37 * 29];
    for (int i = 0; i < pattern.Length; i++)
        pattern[i] = (byte)((i * 13 + 4) & 255);
    var picture = ImageBuffer.Gray(37, 29, pattern);
    ExpectSameImage(Operators.RotateNearest(picture, 0), picture, "轉 0 度");
    var nativeTilt = Operators.RotateNearest(picture, 17);
    NativeCore.UseNative = false;
    var managedTilt = Operators.RotateNearest(picture, 17);
    NativeCore.UseNative = true;
    ExpectSameImage(nativeTilt, managedTilt, "轉 17 度");
    double[] angles = { -20, 0.1, 1, 15, 33, 45, 73, 180 };
    foreach (double angle in angles)
    {
        var nativeAngle = Operators.RotateNearest(picture, angle);
        NativeCore.UseNative = false;
        var managedAngle = Operators.RotateNearest(picture, angle);
        NativeCore.UseNative = true;
        ExpectSameImage(nativeAngle, managedAngle, "轉 " + angle + " 度");
    }
    var wide = new byte[640 * 480];
    for (int i = 0; i < wide.Length; i++)
        wide[i] = (byte)((i * 3) & 255);
    var wideImage = ImageBuffer.Gray(640, 480, wide);
    var nativeWide = Operators.RotateNearest(wideImage, 45);
    NativeCore.UseNative = false;
    var managedWide = Operators.RotateNearest(wideImage, 45);
    NativeCore.UseNative = true;
    ExpectSameImage(nativeWide, managedWide, "640×480 轉 45 度");
    var bench = new byte[960 * 540];
    for (int i = 0; i < bench.Length; i++)
        bench[i] = (byte)(i & 255);
    var benchImage = ImageBuffer.Gray(960, 540, bench);
    Operators.RotateNearest(benchImage, 17);
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 6; i++)
        Operators.RotateNearest(benchImage, 17);
    watch.Stop();
    double nativeMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = false;
    Operators.RotateNearest(benchImage, 17);
    watch.Restart();
    for (int i = 0; i < 6; i++)
        Operators.RotateNearest(benchImage, 17);
    watch.Stop();
    double managedMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = previous;
    Console.WriteLine("旋轉原生檢查通過");
    Console.WriteLine($"960×540 旋轉 17 度共 6 次：原生 {nativeMs:0.0} ms，C# {managedMs:0.0} ms，加速 {managedMs / nativeMs:0.0} 倍");
}

static void ExpectSameImage(ImageBuffer actual, ImageBuffer expected, string label)
{
    if (actual.Pixels.Length != expected.Pixels.Length)
        throw new InvalidOperationException($"{label} 的長度不同");
    for (int i = 0; i < actual.Pixels.Length; i++)
    {
        if (actual.Pixels[i] != expected.Pixels[i])
            throw new InvalidOperationException($"{label} 像素 {i} 原生 {actual.Pixels[i]}，C# {expected.Pixels[i]}");
    }
}

static void IntensityNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var three = new byte[] { 1, 2, 3 };
    var shortRun = new Region(3, 1, new[] { 0 }, new[] { 0 }, new[] { 3 });
    var empty = new Region(3, 1, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    bool previous = NativeCore.UseNative;
    var nativeThree = Operators.IntensityOf(shortRun, ImageBuffer.Gray(3, 1, three));
    var nativeEmpty = Operators.IntensityOf(empty, ImageBuffer.Gray(3, 1, three));
    NativeCore.UseNative = false;
    var managedThree = Operators.IntensityOf(shortRun, ImageBuffer.Gray(3, 1, three));
    var managedEmpty = Operators.IntensityOf(empty, ImageBuffer.Gray(3, 1, three));
    NativeCore.UseNative = true;
    ExpectIntensity(nativeThree[0], managedThree[0], "1,2,3");
    ExpectIntensity(nativeEmpty[0], managedEmpty[0], "空區域");
    if (Math.Abs(nativeThree[0].Mean - 2) > 1e-12 || Math.Abs(nativeThree[0].Deviation - Math.Sqrt(2.0 / 3.0)) > 1e-12)
        throw new InvalidOperationException($"1,2,3 的平均應是 2，得到 {nativeThree[0].Mean} / {nativeThree[0].Deviation}");
    var wide = new byte[960 * 540];
    for (int i = 0; i < wide.Length; i++)
        wide[i] = (byte)((i * 13 + 7) & 255);
    var rows = new int[540];
    var columns = new int[540];
    var lengths = new int[540];
    for (int row = 0; row < 540; row++)
    {
        rows[row] = row;
        columns[row] = row % 7;
        lengths[row] = 960 - columns[row];
    }
    var region = new Region(960, 540, rows, columns, lengths);
    var image = ImageBuffer.Gray(960, 540, wide);
    var nativeWide = Operators.IntensityOf(region, image);
    NativeCore.UseNative = false;
    var managedWide = Operators.IntensityOf(region, image);
    NativeCore.UseNative = previous;
    ExpectIntensity(nativeWide[0], managedWide[0], "大圖");
    NativeCore.UseNative = true;
    Operators.IntensityOf(region, image);
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 20; i++)
        Operators.IntensityOf(region, image);
    watch.Stop();
    double nativeMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = false;
    Operators.IntensityOf(region, image);
    watch.Restart();
    for (int i = 0; i < 20; i++)
        Operators.IntensityOf(region, image);
    watch.Stop();
    double managedMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = previous;
    Console.WriteLine("亮度原生檢查通過");
    Console.WriteLine($"960×540 區域統計共 20 次：原生 {nativeMs:0.0} ms，C# {managedMs:0.0} ms，加速 {managedMs / nativeMs:0.0} 倍");
}

static void ExpectIntensity(Intensity actual, Intensity expected, string label)
{
    if (Math.Abs(actual.Mean - expected.Mean) > 1e-9 || Math.Abs(actual.Deviation - expected.Deviation) > 1e-9)
        throw new InvalidOperationException($"{label} 平均 {actual.Mean} / {actual.Deviation}，C# {expected.Mean} / {expected.Deviation}");
}

static void GrayNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    byte[] locked =
    {
        10, 20, 30,
        255, 128, 0,
        1, 2, 3,
        0, 0, 255,
        68, 0, 153
    };
    int[] expect = { 22, 104, 2, 76, 53 };
    var native = new byte[5];
    if (!NativeCore.TryBgrGray(locked, 5, native))
        throw new InvalidOperationException("轉灰階沒有走到 C 核心");
    for (int i = 0; i < 5; i++)
    {
        int managed = GrayConvert.Bgr(locked[i * 3], locked[i * 3 + 1], locked[i * 3 + 2]);
        if (native[i] != expect[i] || native[i] != managed)
            throw new InvalidOperationException($"灰階 {i} 應是 {expect[i]}，得到 {native[i]}");
    }
    var pattern = new byte[17 * 3];
    for (int i = 0; i < pattern.Length; i++)
        pattern[i] = (byte)((i * 17 + 9) & 255);
    ExpectGray(pattern, 17);
    var wide = new byte[1920 * 1080 * 3];
    for (int i = 0; i < wide.Length; i++)
        wide[i] = (byte)((i * 13) & 255);
    var nativeWide = new byte[1920 * 1080];
    var managedWide = new byte[1920 * 1080];
    if (!NativeCore.TryBgrGray(wide, nativeWide.Length, nativeWide))
        throw new InvalidOperationException("轉灰階沒有走到 C 核心");
    GrayFill(wide, managedWide);
    for (int i = 0; i < nativeWide.Length; i++)
    {
        if (nativeWide[i] != managedWide[i])
            throw new InvalidOperationException($"大圖灰階 {i} 原生 {nativeWide[i]}，C# {managedWide[i]}");
    }
    var color = ImageBuffer.Bgr(5, 1, locked);
    bool previous = NativeCore.UseNative;
    var fromImage = color.GrayBytes();
    NativeCore.UseNative = false;
    var managedImage = color.GrayBytes();
    NativeCore.UseNative = previous;
    for (int i = 0; i < fromImage.Length; i++)
    {
        if (fromImage[i] != managedImage[i])
            throw new InvalidOperationException($"GrayBytes {i} 原生 {fromImage[i]}，C# {managedImage[i]}");
    }
    NativeCore.TryBgrGray(wide, nativeWide.Length, nativeWide);
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 8; i++)
        NativeCore.TryBgrGray(wide, nativeWide.Length, nativeWide);
    watch.Stop();
    double nativeMs = watch.Elapsed.TotalMilliseconds;
    GrayFill(wide, managedWide);
    watch.Restart();
    for (int i = 0; i < 8; i++)
        GrayFill(wide, managedWide);
    watch.Stop();
    double managedMs = watch.Elapsed.TotalMilliseconds;
    CompareGrayNoise();
    CompareOpticalFlow();
    CompareFft();
    CompareSegmentSplit();
    CompareGauge();
    Console.WriteLine("灰階原生檢查通過");
    Console.WriteLine($"1920×1080 彩色轉灰階共 8 次：原生 {nativeMs:0.0} ms，C# {managedMs:0.0} ms，加速 {managedMs / nativeMs:0.0} 倍");
}

static void ExpectGray(byte[] bgr, int count)
{
    var native = new byte[count];
    var managed = new byte[count];
    if (!NativeCore.TryBgrGray(bgr, count, native))
        throw new InvalidOperationException("轉灰階沒有走到 C 核心");
    GrayFill(bgr, managed);
    for (int i = 0; i < count; i++)
    {
        if (native[i] != managed[i])
            throw new InvalidOperationException($"灰階像素 {i} 原生 {native[i]}，C# {managed[i]}");
    }
}

static void GrayFill(byte[] bgr, byte[] gray)
{
    for (int i = 0, pixel = 0; i < gray.Length; i++, pixel += 3)
        gray[i] = (byte)GrayConvert.Bgr(bgr[pixel], bgr[pixel + 1], bgr[pixel + 2]);
}

static void PyrNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    ExpectPyr(new byte[] { 200 }, 1, 1);
    ExpectPyr(new byte[] { 1, 2, 3, 4, 5, 6 }, 2, 3);
    var pattern = new byte[40 * 21];
    for (int i = 0; i < pattern.Length; i++)
        pattern[i] = (byte)((i * 13 + 5) & 255);
    ExpectPyr(pattern, 40, 21);
    var odd = new byte[17 * 9];
    for (int i = 0; i < odd.Length; i++)
        odd[i] = (byte)(255 - (i & 255));
    ExpectPyr(odd, 17, 9);
    var block = new byte[64 * 64];
    for (int row = 16; row < 48; row++)
        for (int col = 16; col < 48; col++)
            block[row * 64 + col] = 255;
    var shifted = new byte[96 * 96];
    for (int row = 36; row < 68; row++)
        for (int col = 31; col < 63; col++)
            shifted[row * 96 + col] = 255;
    var scene = ImageBuffer.Gray(96, 96, shifted);
    var template = ImageBuffer.Gray(64, 64, block);
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managedShape = Operators.FindShape(scene, template, 8, 8, 55, 55);
    var managedNcc = Operators.FindNcc(scene, template, 8, 8, 55, 55);
    NativeCore.UseNative = true;
    var nativeShape = Operators.FindShape(scene, template, 8, 8, 55, 55);
    var nativeNcc = Operators.FindNcc(scene, template, 8, 8, 55, 55);
    if (nativeShape.Length != managedShape.Length || nativeShape.Length < 1)
        throw new InvalidOperationException($"形狀命中 {nativeShape.Length} 個，C# {managedShape.Length} 個");
    for (int i = 0; i < managedShape.Length; i++)
    {
        if (Math.Abs(nativeShape[i].Row - managedShape[i].Row) > 1e-6
            || Math.Abs(nativeShape[i].Column - managedShape[i].Column) > 1e-6
            || Math.Abs(nativeShape[i].Angle - managedShape[i].Angle) > 1e-6
            || Math.Abs(nativeShape[i].Score - managedShape[i].Score) > 1e-6)
            throw new InvalidOperationException($"形狀分數和 C# 不同 {nativeShape[i].Score} / {managedShape[i].Score}");
    }
    if (nativeNcc.Length != managedNcc.Length || nativeNcc.Length < 1)
        throw new InvalidOperationException($"正規相關命中 {nativeNcc.Length} 個，C# {managedNcc.Length} 個");
    for (int i = 0; i < managedNcc.Length; i++)
    {
        if (Math.Abs(nativeNcc[i].Row - managedNcc[i].Row) > 1e-6
            || Math.Abs(nativeNcc[i].Column - managedNcc[i].Column) > 1e-6
            || Math.Abs(nativeNcc[i].Angle - managedNcc[i].Angle) > 1e-6
            || Math.Abs(nativeNcc[i].Score - managedNcc[i].Score) > 1e-6)
            throw new InvalidOperationException($"正規相關和 C# 不同 {nativeNcc[i].Score} / {managedNcc[i].Score}");
    }
    var bench = new byte[960 * 540];
    for (int i = 0; i < bench.Length; i++)
        bench[i] = (byte)((i * 19) & 255);
    var nativeDown = new byte[480 * 270];
    var managedDown = new byte[480 * 270];
    if (!NativeCore.TryPyrDown(bench, 960, 540, nativeDown))
        throw new InvalidOperationException("金字塔沒有走到 C 核心");
    PyrFill(bench, 960, 540, managedDown);
    for (int i = 0; i < nativeDown.Length; i++)
    {
        if (nativeDown[i] != managedDown[i])
            throw new InvalidOperationException($"大圖縮小像素 {i} 原生 {nativeDown[i]}，C# {managedDown[i]}");
    }
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 12; i++)
        NativeCore.TryPyrDown(bench, 960, 540, nativeDown);
    watch.Stop();
    double nativeMs = watch.Elapsed.TotalMilliseconds;
    PyrFill(bench, 960, 540, managedDown);
    watch.Restart();
    for (int i = 0; i < 12; i++)
        PyrFill(bench, 960, 540, managedDown);
    watch.Stop();
    double managedMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = previous;
    Console.WriteLine("金字塔原生檢查通過");
    Console.WriteLine($"960×540 縮小共 12 次：原生 {nativeMs:0.0} ms，C# {managedMs:0.0} ms，加速 {managedMs / nativeMs:0.0} 倍");
}

static void ExpectPyr(byte[] source, int width, int height)
{
    int destWidth = (width + 1) / 2;
    int destHeight = (height + 1) / 2;
    var native = new byte[destWidth * destHeight];
    var managed = new byte[destWidth * destHeight];
    if (!NativeCore.TryPyrDown(source, width, height, native))
        throw new InvalidOperationException("金字塔沒有走到 C 核心");
    PyrFill(source, width, height, managed);
    for (int i = 0; i < native.Length; i++)
    {
        if (native[i] != managed[i])
            throw new InvalidOperationException($"{width}×{height} 縮小像素 {i} 原生 {native[i]}，C# {managed[i]}");
    }
}

static int PyrReflect(int position, int length)
{
    if ((uint)position < (uint)length)
        return position;
    if (length == 1)
        return 0;
    do
    {
        if (position < 0)
            position = -position - 1;
        else
            position = length - 1 - (position - length);
    }
    while ((uint)position >= (uint)length);
    return position;
}

static void PyrFill(byte[] source, int width, int height, byte[] destination)
{
    int destWidth = (width + 1) / 2;
    int destHeight = (height + 1) / 2;
    int[] kernel = { 1, 4, 6, 4, 1 };
    var horizontal = new int[width * height];
    for (int row = 0; row < height; row++)
    {
        int rowOffset = row * width;
        for (int col = 0; col < width; col++)
        {
            int sum = 0;
            for (int tap = -2; tap <= 2; tap++)
                sum += kernel[tap + 2] * source[rowOffset + PyrReflect(col + tap, width)];
            horizontal[rowOffset + col] = sum;
        }
    }
    for (int row = 0; row < destHeight; row++)
    {
        int sourceRow = row * 2;
        for (int col = 0; col < destWidth; col++)
        {
            int sourceCol = col * 2;
            int sum = 0;
            for (int tap = -2; tap <= 2; tap++)
            {
                int rr = PyrReflect(sourceRow + tap, height);
                sum += kernel[tap + 2] * horizontal[rr * width + sourceCol];
            }
            int value = (sum + 128) / 256;
            if (value < 0)
                value = 0;
            if (value > 255)
                value = 255;
            destination[row * destWidth + col] = (byte)value;
        }
    }
}

static void SobelNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var pattern = new byte[18 * 11];
    for (int i = 0; i < pattern.Length; i++)
        pattern[i] = (byte)((i * 17 + 3) & 255);
    var nativeGx = new float[pattern.Length];
    var nativeGy = new float[pattern.Length];
    var nativeMag = new float[pattern.Length];
    if (!NativeCore.TrySobel(pattern, 18, 11, nativeGx, nativeGy, nativeMag))
        throw new InvalidOperationException("Sobel 沒有走到 C 核心");
    var gx = new float[pattern.Length];
    var gy = new float[pattern.Length];
    var mag = new float[pattern.Length];
    SobelFill(pattern, 18, 11, gx, gy, mag);
    for (int i = 0; i < pattern.Length; i++)
    {
        if (nativeGx[i] != gx[i] || nativeGy[i] != gy[i] || nativeMag[i] != mag[i])
            throw new InvalidOperationException($"梯度像素 {i} 和 C# 不同：{nativeGx[i]} / {gx[i]}");
    }
    var block = new byte[64 * 64];
    for (int row = 16; row < 48; row++)
        for (int col = 16; col < 48; col++)
            block[row * 64 + col] = 255;
    var shifted = new byte[96 * 96];
    for (int row = 36; row < 68; row++)
        for (int col = 31; col < 63; col++)
            shifted[row * 96 + col] = 255;
    var scene = ImageBuffer.Gray(96, 96, shifted);
    var template = ImageBuffer.Gray(64, 64, block);
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managedShape = Operators.FindShape(scene, template, 8, 8, 55, 55);
    NativeCore.UseNative = true;
    var nativeShape = Operators.FindShape(scene, template, 8, 8, 55, 55);
    if (nativeShape.Length != managedShape.Length || nativeShape.Length < 1)
        throw new InvalidOperationException($"形狀命中 {nativeShape.Length} 個，C# {managedShape.Length} 個");
    for (int i = 0; i < managedShape.Length; i++)
    {
        if (Math.Abs(nativeShape[i].Row - managedShape[i].Row) > 1e-6
            || Math.Abs(nativeShape[i].Column - managedShape[i].Column) > 1e-6
            || Math.Abs(nativeShape[i].Angle - managedShape[i].Angle) > 1e-6
            || Math.Abs(nativeShape[i].Score - managedShape[i].Score) > 1e-6)
            throw new InvalidOperationException($"形狀分數和 C# 不同 {nativeShape[i].Score} / {managedShape[i].Score}");
    }
    var bench = new byte[960 * 540];
    for (int i = 0; i < bench.Length; i++)
        bench[i] = (byte)((i * 13) & 255);
    var benchGx = new float[bench.Length];
    var benchGy = new float[bench.Length];
    var benchMag = new float[bench.Length];
    var managedGx = new float[bench.Length];
    var managedGy = new float[bench.Length];
    var managedMag = new float[bench.Length];
    NativeCore.TrySobel(bench, 960, 540, benchGx, benchGy, benchMag);
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 8; i++)
        NativeCore.TrySobel(bench, 960, 540, benchGx, benchGy, benchMag);
    watch.Stop();
    double nativeMs = watch.Elapsed.TotalMilliseconds;
    SobelFill(bench, 960, 540, managedGx, managedGy, managedMag);
    watch.Restart();
    for (int i = 0; i < 8; i++)
        SobelFill(bench, 960, 540, managedGx, managedGy, managedMag);
    watch.Stop();
    double managedMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = previous;
    if (benchGx[960 * 20 + 30] != managedGx[960 * 20 + 30] || benchMag[960 * 200 + 400] != managedMag[960 * 200 + 400])
        throw new InvalidOperationException("大圖梯度和 C# 不同");
    Console.WriteLine("梯度原生檢查通過");
    Console.WriteLine($"960×540 Sobel 共 8 次：原生 {nativeMs:0.0} ms，C# {managedMs:0.0} ms，加速 {managedMs / nativeMs:0.0} 倍");
}

static int SobelReflect(int position, int length)
{
    if ((uint)position < (uint)length)
        return position;
    if (length == 1)
        return 0;
    do
    {
        if (position < 0)
            position = -position - 1;
        else
            position = length - 1 - (position - length);
    }
    while ((uint)position >= (uint)length);
    return position;
}

static void SobelFill(byte[] gray, int width, int height, float[] gx, float[] gy, float[] magnitude)
{
    float At(int y, int x) => gray[SobelReflect(y, height) * width + SobelReflect(x, width)];
    for (int row = 0; row < height; row++)
    {
        for (int col = 0; col < width; col++)
        {
            float dx =
                -At(row - 1, col - 1) + At(row - 1, col + 1)
                - 2 * At(row, col - 1) + 2 * At(row, col + 1)
                - At(row + 1, col - 1) + At(row + 1, col + 1);
            float dy =
                -At(row - 1, col - 1) - 2 * At(row - 1, col) - At(row - 1, col + 1)
                + At(row + 1, col - 1) + 2 * At(row + 1, col) + At(row + 1, col + 1);
            int index = row * width + col;
            gx[index] = dx;
            gy[index] = dy;
            magnitude[index] = (float)Math.Sqrt(dx * dx + dy * dy);
        }
    }
}

static void EdgeNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var step = new byte[24 * 32];
    for (int row = 0; row < 24; row++)
        for (int col = 16; col < 32; col++)
            step[row * 32 + col] = 255;
    var edges = Operators.EdgesSubPix(ImageBuffer.Gray(32, 24, step), 1, 20, 40);
    if (edges.Length != 1 || edges[0].Length != 24)
        throw new InvalidOperationException($"階躍應是 1 條 24 點的邊緣，得到 {edges.Length} 條");
    foreach (var point in edges[0])
    {
        if (Math.Abs(point.Column - 15.5) > 1e-3)
            throw new InvalidOperationException($"邊緣應在行 15.5，得到 {point.Column}");
    }
    if (Math.Abs(edges[0][0].Row) > 1e-3 || Math.Abs(edges[0][^1].Row - 23) > 1e-3)
        throw new InvalidOperationException($"邊緣應從列 0 到列 23，得到 {edges[0][0].Row} 到 {edges[0][^1].Row}");
    var distortedDot = new byte[41 * 41];
    distortedDot[20 * 41 + 35] = 255;
    var camera = new Intrinsics(40, 40, 20, 20, -0.5);
    var undistorted = Operators.Undistort(ImageBuffer.Gray(41, 41, distortedDot), camera);
    if (undistorted.Pixels[20 * 41 + 36] != 184)
        throw new InvalidOperationException($"去畸變後行 36 應是 184，得到 {undistorted.Pixels[20 * 41 + 36]}");
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managedEdges = Operators.EdgesSubPix(ImageBuffer.Gray(32, 24, step), 1, 20, 40);
    var managedImage = Operators.Undistort(ImageBuffer.Gray(41, 41, distortedDot), camera);
    NativeCore.UseNative = true;
    if (managedEdges.Length != edges.Length || managedEdges[0].Length != edges[0].Length)
        throw new InvalidOperationException("次像素邊緣和 C# 後備的點數不同");
    for (int i = 0; i < edges[0].Length; i++)
    {
        if (Math.Abs(edges[0][i].Row - managedEdges[0][i].Row) > 1e-4 || Math.Abs(edges[0][i].Column - managedEdges[0][i].Column) > 1e-4)
            throw new InvalidOperationException($"次像素點和 C# 不同：{edges[0][i].Row},{edges[0][i].Column}");
    }
    for (int i = 0; i < undistorted.Pixels.Length; i++)
    {
        if (undistorted.Pixels[i] != managedImage.Pixels[i])
            throw new InvalidOperationException($"去畸變像素 {i} 原生 {undistorted.Pixels[i]}，C# {managedImage.Pixels[i]}");
    }
    var slanted = new byte[36 * 48];
    for (int row = 0; row < 36; row++)
        for (int col = 0; col < 48; col++)
            slanted[row * 48 + col] = (byte)(col > row + 8 ? 200 : 20);
    NativeCore.UseNative = false;
    var managedSlant = Operators.EdgesSubPix(ImageBuffer.Gray(48, 36, slanted), 1.2, 15, 30);
    NativeCore.UseNative = true;
    var nativeSlant = Operators.EdgesSubPix(ImageBuffer.Gray(48, 36, slanted), 1.2, 15, 30);
    if (nativeSlant.Length != managedSlant.Length)
        throw new InvalidOperationException($"斜向邊緣 {nativeSlant.Length} 條，C# {managedSlant.Length} 條");
    for (int chain = 0; chain < managedSlant.Length; chain++)
    {
        if (nativeSlant[chain].Length != managedSlant[chain].Length)
            throw new InvalidOperationException($"斜向第 {chain} 條點數不同");
        for (int i = 0; i < managedSlant[chain].Length; i++)
        {
            if (Math.Abs(nativeSlant[chain][i].Row - managedSlant[chain][i].Row) > 1e-3
                || Math.Abs(nativeSlant[chain][i].Column - managedSlant[chain][i].Column) > 1e-3)
                throw new InvalidOperationException($"斜向點和 C# 不同：{nativeSlant[chain][i].Row},{nativeSlant[chain][i].Column}");
        }
    }
    var bench = new byte[480 * 360];
    for (int row = 0; row < 360; row++)
        for (int col = 160; col < 480; col++)
            bench[row * 480 + col] = 220;
    var benchImage = ImageBuffer.Gray(480, 360, bench);
    Operators.EdgesSubPix(benchImage, 1, 20, 40);
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 8; i++)
        Operators.EdgesSubPix(benchImage, 1, 20, 40);
    watch.Stop();
    double nativeEdge = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = false;
    Operators.EdgesSubPix(benchImage, 1, 20, 40);
    watch.Restart();
    for (int i = 0; i < 8; i++)
        Operators.EdgesSubPix(benchImage, 1, 20, 40);
    watch.Stop();
    double managedEdge = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = true;
    var wide = new byte[640 * 480];
    for (int i = 0; i < wide.Length; i++)
        wide[i] = (byte)(i % 17);
    var wideImage = ImageBuffer.Gray(640, 480, wide);
    var wideCamera = new Intrinsics(600, 600, 320, 240, -0.2);
    var nativeWide = Operators.Undistort(wideImage, wideCamera);
    NativeCore.UseNative = false;
    var managedWide = Operators.Undistort(wideImage, wideCamera);
    NativeCore.UseNative = true;
    for (int i = 0; i < nativeWide.Pixels.Length; i++)
    {
        if (nativeWide.Pixels[i] != managedWide.Pixels[i])
            throw new InvalidOperationException($"大圖去畸變像素 {i} 原生 {nativeWide.Pixels[i]}，C# {managedWide.Pixels[i]}");
    }
    Operators.Undistort(wideImage, wideCamera);
    watch.Restart();
    for (int i = 0; i < 8; i++)
        Operators.Undistort(wideImage, wideCamera);
    watch.Stop();
    double nativeRemap = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = false;
    Operators.Undistort(wideImage, wideCamera);
    watch.Restart();
    for (int i = 0; i < 8; i++)
        Operators.Undistort(wideImage, wideCamera);
    watch.Stop();
    double managedRemap = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = previous;
    Console.WriteLine("邊緣原生檢查通過");
    Console.WriteLine($"480×360 次像素邊緣 8 次：原生 {nativeEdge:0.0} ms，C# {managedEdge:0.0} ms，加速 {managedEdge / nativeEdge:0.0} 倍");
    Console.WriteLine($"640×480 去畸變取樣 8 次：原生 {nativeRemap:0.0} ms，C# {managedRemap:0.0} ms，加速 {managedRemap / nativeRemap:0.0} 倍");
}

static void MeasureNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var bar = new byte[32 * 64];
    for (int row = 0; row < 32; row++)
        for (int column = 16; column < 48; column++)
            bar[row * 64 + column] = 255;
    var width = Operators.MeasureWidth(ImageBuffer.Gray(64, 32, bar), 16);
    if (Math.Abs(width.Left - 15.5) > 1e-6 || Math.Abs(width.Right - 47.5) > 1e-6 || Math.Abs(width.Width - 32) > 1e-6)
        throw new InvalidOperationException($"亮條應是 15.5 到 47.5，得到 {width.Left} {width.Right}");
    var edges = Operators.MeasureScan(ImageBuffer.Gray(64, 32, bar), 16, 0, 16, 63, 0, 20, "all");
    if (edges.Length != 2 || Math.Abs(edges[0].Column - 15.5) > 1e-6 || Math.Abs(edges[0].Amplitude - 255) > 1e-6
        || Math.Abs(edges[1].Column - 47.5) > 1e-6 || Math.Abs(edges[1].Amplitude + 255) > 1e-6)
        throw new InvalidOperationException("水平掃描和 Python 不同");
    var soft = Operators.MeasureScan(ImageBuffer.Gray(64, 32, bar), 16, 0, 16, 63, 1, 10, "positive");
    if (soft.Length != 1 || Math.Abs(soft[0].Column - 15.5) > 1e-6 || Math.Abs(soft[0].Amplitude - 95.851631) > 1e-4)
        throw new InvalidOperationException($"平滑後的邊緣應是 95.851631，得到 {soft[0].Amplitude}");
    var diagonal = new byte[40 * 40];
    for (int row = 0; row < 40; row++)
        for (int column = 20; column < 40; column++)
            diagonal[row * 40 + column] = 180;
    var crossed = Operators.MeasureScan(ImageBuffer.Gray(40, 40, diagonal), 5, 5, 34, 34, 0.8, 15, "由暗到亮");
    if (crossed.Length != 1 || Math.Abs(crossed[0].Row - 19.5) > 1e-4 || Math.Abs(crossed[0].Column - 19.5) > 1e-4
        || Math.Abs(crossed[0].Distance - 20.506097) > 1e-4)
        throw new InvalidOperationException($"斜向邊緣應在 19.5，得到 {crossed[0].Row} {crossed[0].Column}");
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managed = Operators.MeasureScan(ImageBuffer.Gray(40, 40, diagonal), 5, 5, 34, 34, 0.8, 15, "positive");
    var managedBar = Operators.MeasureWidth(ImageBuffer.Gray(64, 32, bar), 16);
    NativeCore.UseNative = true;
    if (Math.Abs(managedBar.Left - width.Left) > 1e-9 || Math.Abs(managed[0].Amplitude - crossed[0].Amplitude) > 1e-6)
        throw new InvalidOperationException("量測和 C# 後備不同");
    var bench = new byte[960 * 540];
    for (int i = 0; i < bench.Length; i++)
        bench[i] = (byte)(i % 960 < 400 ? 30 : 200);
    var benchImage = ImageBuffer.Gray(960, 540, bench);
    for (int i = 0; i < 2; i++)
        Operators.MeasureScan(benchImage, 40, 0, 40, 959, 0.6, 20, "all");
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 20; i++)
        Operators.MeasureScan(benchImage, 40, 0, 40, 959, 0.6, 20, "all");
    watch.Stop();
    double nativeMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = false;
    for (int i = 0; i < 2; i++)
        Operators.MeasureScan(benchImage, 40, 0, 40, 959, 0.6, 20, "all");
    watch.Restart();
    for (int i = 0; i < 20; i++)
        Operators.MeasureScan(benchImage, 40, 0, 40, 959, 0.6, 20, "all");
    watch.Stop();
    double managedMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = previous;
    Console.WriteLine("量測原生檢查通過");
    Console.WriteLine($"960 像素掃描線共 20 次：原生 {nativeMs:0.0} ms，C# {managedMs:0.0} ms，加速 {managedMs / nativeMs:0.0} 倍");
}

static void MatchNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var block = new byte[64 * 64];
    for (int row = 16; row < 48; row++)
        for (int col = 16; col < 48; col++)
            block[row * 64 + col] = 255;
    var shifted = new byte[96 * 96];
    for (int row = 36; row < 68; row++)
        for (int col = 31; col < 63; col++)
            shifted[row * 96 + col] = 255;
    var scene = ImageBuffer.Gray(96, 96, shifted);
    var template = ImageBuffer.Gray(64, 64, block);
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managedShape = Operators.FindShape(scene, template, 8, 8, 55, 55);
    var managedNcc = Operators.FindNcc(scene, template, 8, 8, 55, 55);
    NativeCore.UseNative = true;
    var nativeShape = Operators.FindShape(scene, template, 8, 8, 55, 55);
    var nativeNcc = Operators.FindNcc(scene, template, 8, 8, 55, 55);
    if (nativeShape.Length != managedShape.Length || nativeShape.Length < 1)
        throw new InvalidOperationException($"形狀命中 {nativeShape.Length} 個，C# {managedShape.Length} 個");
    for (int i = 0; i < managedShape.Length; i++)
    {
        if (Math.Abs(nativeShape[i].Row - managedShape[i].Row) > 1e-6
            || Math.Abs(nativeShape[i].Column - managedShape[i].Column) > 1e-6
            || Math.Abs(nativeShape[i].Angle - managedShape[i].Angle) > 1e-6
            || Math.Abs(nativeShape[i].Score - managedShape[i].Score) > 1e-6)
            throw new InvalidOperationException($"形狀分數和 C# 不同 {nativeShape[i].Score} / {managedShape[i].Score}");
    }
    if (nativeNcc.Length != managedNcc.Length || nativeNcc.Length < 1)
        throw new InvalidOperationException($"正規相關命中 {nativeNcc.Length} 個，C# {managedNcc.Length} 個");
    for (int i = 0; i < managedNcc.Length; i++)
    {
        if (Math.Abs(nativeNcc[i].Row - managedNcc[i].Row) > 1e-6
            || Math.Abs(nativeNcc[i].Column - managedNcc[i].Column) > 1e-6
            || Math.Abs(nativeNcc[i].Angle - managedNcc[i].Angle) > 1e-6
            || Math.Abs(nativeNcc[i].Score - managedNcc[i].Score) > 1e-6)
            throw new InvalidOperationException($"正規相關和 C# 不同 {nativeNcc[i].Score} / {managedNcc[i].Score}");
    }
    for (int i = 0; i < 2; i++)
        Operators.FindShape(scene, template, 8, 8, 55, 55);
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 4; i++)
        Operators.FindShape(scene, template, 8, 8, 55, 55);
    watch.Stop();
    double nativeShapeMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = false;
    for (int i = 0; i < 2; i++)
        Operators.FindShape(scene, template, 8, 8, 55, 55);
    watch.Restart();
    for (int i = 0; i < 4; i++)
        Operators.FindShape(scene, template, 8, 8, 55, 55);
    watch.Stop();
    double managedShapeMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = true;
    for (int i = 0; i < 2; i++)
        Operators.FindNcc(scene, template, 8, 8, 55, 55);
    watch.Restart();
    for (int i = 0; i < 4; i++)
        Operators.FindNcc(scene, template, 8, 8, 55, 55);
    watch.Stop();
    double nativeNccMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = false;
    for (int i = 0; i < 2; i++)
        Operators.FindNcc(scene, template, 8, 8, 55, 55);
    watch.Restart();
    for (int i = 0; i < 4; i++)
        Operators.FindNcc(scene, template, 8, 8, 55, 55);
    watch.Stop();
    double managedNccMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = previous;
    Console.WriteLine("比對分數原生檢查通過");
    Console.WriteLine($"方塊形狀搜尋 4 次：原生 {nativeShapeMs:0.0} ms，C# {managedShapeMs:0.0} ms，加速 {managedShapeMs / nativeShapeMs:0.0} 倍");
    Console.WriteLine($"方塊正規相關 4 次：原生 {nativeNccMs:0.0} ms，C# {managedNccMs:0.0} ms，加速 {managedNccMs / nativeNccMs:0.0} 倍");
}

static void FilterNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var grid = new byte[16];
    for (int i = 0; i < grid.Length; i++)
        grid[i] = (byte)i;
    var mean3 = Operators.MeanImage(ImageBuffer.Gray(4, 4, grid), 3, 3);
    byte[] expect3 = { 3, 4, 5, 5, 5, 5, 6, 6, 9, 9, 10, 10, 10, 10, 11, 12 };
    if (!mean3.Pixels.AsSpan().SequenceEqual(expect3))
        throw new InvalidOperationException("3x3 平均和 OpenCV 不同");
    var mean2 = Operators.MeanImage(ImageBuffer.Gray(4, 4, grid), 2, 2);
    byte[] expect2 = { 3, 3, 4, 5, 3, 3, 4, 5, 7, 7, 8, 9, 11, 11, 12, 13 };
    if (!mean2.Pixels.AsSpan().SequenceEqual(expect2))
        throw new InvalidOperationException("2x2 平均和 OpenCV 不同");
    var spike = new byte[49];
    spike[24] = 255;
    var blurred = Operators.GaussImage(ImageBuffer.Gray(7, 7, spike), 5);
    if (blurred.Pixels[24] != 36 || blurred.Pixels[16] != 16 || blurred.Pixels[9] != 4 || blurred.Pixels[10] != 6 || blurred.Pixels[0] != 0)
        throw new InvalidOperationException("5x5 高斯和 OpenCV 不同");
    var color = new byte[12];
    for (int i = 0; i < color.Length; i++)
        color[i] = (byte)(i * 20);
    CompareFilter(color, 2, 2, 3, 1, 3);
    var random = new byte[48 * 36];
    for (int i = 0; i < random.Length; i++)
        random[i] = (byte)((i * 17) & 255);
    CompareFilter(random, 48, 36, 1, 5, 7);

    var bench = new byte[1920 * 1080];
    for (int i = 0; i < bench.Length; i++)
        bench[i] = (byte)((i * 17) & 255);
    var benchImage = ImageBuffer.Gray(1920, 1080, bench);
    Operators.MeanImage(benchImage, 9, 9);
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 4; i++)
        Operators.MeanImage(benchImage, 9, 9);
    watch.Stop();
    double nativeMean = watch.Elapsed.TotalMilliseconds;
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    Operators.MeanImage(benchImage, 9, 9);
    watch.Restart();
    for (int i = 0; i < 4; i++)
        Operators.MeanImage(benchImage, 9, 9);
    watch.Stop();
    double managedMean = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = true;
    Operators.GaussImage(benchImage, 5);
    watch.Restart();
    for (int i = 0; i < 4; i++)
        Operators.GaussImage(benchImage, 5);
    watch.Stop();
    double nativeGauss = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = false;
    Operators.GaussImage(benchImage, 5);
    watch.Restart();
    for (int i = 0; i < 4; i++)
        Operators.GaussImage(benchImage, 5);
    watch.Stop();
    double managedGauss = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = previous;
    CompareGrayNoise();
    CompareOpticalFlow();
    CompareFft();
    CompareSegmentSplit();
    CompareGauge();
    Console.WriteLine("濾波原生檢查通過");
    Console.WriteLine($"1920x1080 的 9x9 平均共 4 次：原生 {nativeMean:0.0} ms，C# {managedMean:0.0} ms，加速 {managedMean / nativeMean:0.0} 倍");
    Console.WriteLine($"1920x1080 的 5x5 高斯共 4 次：原生 {nativeGauss:0.0} ms，C# {managedGauss:0.0} ms，加速 {managedGauss / nativeGauss:0.0} 倍");
}

static void CompareFilter(byte[] pixels, int width, int height, int channels, int mask, int gauss)
{
    bool previous = NativeCore.UseNative;
    ImageBuffer image = channels == 1 ? ImageBuffer.Gray(width, height, pixels) : ImageBuffer.Bgr(width, height, pixels);
    NativeCore.UseNative = false;
    var managedMean = Operators.MeanImage(image, mask, mask + 1);
    var managedGauss = Operators.GaussImage(image, gauss);
    NativeCore.UseNative = true;
    var nativeMean = Operators.MeanImage(image, mask, mask + 1);
    var nativeGauss = Operators.GaussImage(image, gauss);
    NativeCore.UseNative = previous;
    if (!managedMean.Pixels.AsSpan().SequenceEqual(nativeMean.Pixels) || !managedGauss.Pixels.AsSpan().SequenceEqual(nativeGauss.Pixels))
        throw new InvalidOperationException("濾波和 C# 後備不同");
}

static void MorphNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var speck = new byte[7 * 7];
    for (int row = 1; row <= 3; row++)
        for (int column = 1; column <= 3; column++)
            speck[row * 7 + column] = 180;
    speck[3 * 7 + 3] = 200;
    speck[5 * 7 + 5] = 200;
    var eroded = Operators.GrayErosion(ImageBuffer.Gray(7, 7, speck), 3, 3);
    var dilated = Operators.GrayDilation(ImageBuffer.Gray(7, 7, speck), 3, 3);
    if (eroded.Pixels[2 * 7 + 2] != 180 || eroded.Pixels[3 * 7 + 3] != 0)
        throw new InvalidOperationException("灰階 3x3 侵蝕和 Python 不同");
    if (dilated.Pixels[0] != 180 || dilated.Pixels[4 * 7 + 4] != 200 || dilated.Pixels[6 * 7 + 6] != 200 || dilated.Pixels[5] != 0)
        throw new InvalidOperationException("灰階 3x3 膨脹和 Python 不同");
    var opened = Operators.GrayOpenRectangle(ImageBuffer.Gray(7, 7, speck), 3, 3);
    if (opened.Pixels[3 * 7 + 3] != 180 || opened.Pixels[5 * 7 + 5] != 0 || opened.Pixels[0] != 0)
        throw new InvalidOperationException("灰階開運算應先侵蝕再膨脹");
    var even = new byte[16];
    even[1 * 4 + 1] = 200;
    even[2 * 4 + 2] = 50;
    var evenDilated = Operators.GrayDilation(ImageBuffer.Gray(4, 4, even), 2, 2);
    if (evenDilated.Pixels[1 * 4 + 1] != 200 || evenDilated.Pixels[1 * 4 + 2] != 200 || evenDilated.Pixels[2 * 4 + 3] != 50 || evenDilated.Pixels[3 * 4 + 3] != 50)
        throw new InvalidOperationException("偶數 2x2 膨脹和 OpenCV 不同");
    var dot = new byte[25];
    dot[12] = 255;
    var round = Operators.GrayDilationCircle(ImageBuffer.Gray(5, 5, dot), 2);
    if (round.Pixels[0] != 0 || round.Pixels[2] != 255 || round.Pixels[5] != 255 || round.Pixels[6] != 255 || round.Pixels[1] != 0)
        throw new InvalidOperationException("半徑 2 的圓形膨脹和 OpenCV 橢圓不同");
    CompareGray(speck, 7, 7, 3, 4, 2);

    var block = new Region(9, 9, new[] { 3, 4, 5 }, new[] { 3, 3, 3 }, new[] { 3, 3, 3 });
    SameRegion(Operators.ErodeRectangle(block, 3, 3), new Region(9, 9, new[] { 4 }, new[] { 4 }, new[] { 1 }), "區域侵蝕");
    SameRegion(Operators.DilateRectangle(block, 2, 2), new Region(9, 9, new[] { 2, 3, 4, 5, 6 }, new[] { 2, 2, 2, 2, 2 }, new[] { 5, 5, 5, 5, 5 }), "偶數矩形膨脹");
    SameRegion(Operators.OpenRectangle(block, 3, 3), block, "區域開運算");
    SameRegion(Operators.DilateCircle(block, 1), new Region(9, 9, new[] { 2, 3, 4, 5, 6 }, new[] { 3, 2, 2, 2, 3 }, new[] { 3, 5, 5, 5, 3 }), "圓形膨脹");
    SameRegion(Operators.OpenCircle(block, 1), Operators.DilateCircle(Operators.ErodeCircle(block, 1), 1), "圓形開運算");
    SameRegion(Operators.RankRegion(block, 3, 3, 9), Operators.ErodeRectangle(block, 3, 3), "Rank 9 等於矩形侵蝕");
    SameRegion(Operators.RankRegion(block, 3, 3, 1), Operators.DilateRectangle(block, 3, 3), "Rank 1 等於矩形膨脹");
    SameRegion(Operators.Boundary(block, "inner"), Operators.Difference(block, Operators.ErodeRectangle(block, 3, 3)), "內邊界");
    SameRegion(Operators.Boundary(block, "outer"), Operators.Difference(Operators.DilateRectangle(block, 3, 3), block), "外邊界");
    var hatSrc = new byte[25];
    for (int i = 0; i < hatSrc.Length; i++)
        hatSrc[i] = 40;
    hatSrc[12] = 90;
    var se = new Region(5, 5, new[] { 1, 2, 3 }, new[] { 1, 1, 1 }, new[] { 3, 3, 3 });
    var top = Operators.GrayTophat(ImageBuffer.Gray(5, 5, hatSrc), se);
    if (top.Pixels[12] != 50 || top.Pixels[0] != 0)
        throw new InvalidOperationException("頂帽應留下小亮點");
    hatSrc[12] = 10;
    var bot = Operators.GrayBothat(ImageBuffer.Gray(5, 5, hatSrc), se);
    if (bot.Pixels[12] != 30)
        throw new InvalidOperationException("底帽應留下小暗點");
    hatSrc[12] = 90;
    var white = Operators.GraySpotWhite(ImageBuffer.Gray(5, 5, hatSrc), 3);
    if (white.Pixels[12] != 50)
        throw new InvalidOperationException("白點應留下 50");
    if (Math.Abs(Operators.SpotVolume(new Region(5, 5, new[] { 2 }, new[] { 2 }, new[] { 1 }), ImageBuffer.Gray(5, 5, hatSrc), "white", 3) - 50) > 1e-9)
        throw new InvalidOperationException("亮點總量應是 50");
    var spotBox = new Region(5, 5, new[] { 1, 2, 3 }, new[] { 1, 1, 1 }, new[] { 3, 3, 3 });
    var spotImage = ImageBuffer.Gray(5, 5, hatSrc);
    if (Math.Abs(Operators.SpotMean(spotBox, spotImage, "white", 3) - (50.0 / 9.0)) > 1e-9)
        throw new InvalidOperationException("亮點平均應是 50/9");
    var objects = Operators.SpotVolumeObjects(new[] { new Region(5, 5, new[] { 2 }, new[] { 2 }, new[] { 1 }), new Region(5, 5, new[] { 0 }, new[] { 0 }, new[] { 1 }) }, spotImage, "white", 3);
    if (objects.Length != 2 || Math.Abs(objects[0] - 50) > 1e-9 || Math.Abs(objects[1]) > 1e-9)
        throw new InvalidOperationException("物件總量應依物件排列");
    var kept = Operators.SelectSpot(new[] { new Region(5, 5, new[] { 2 }, new[] { 2 }, new[] { 1 }), new Region(5, 5, new[] { 0 }, new[] { 0 }, new[] { 1 }) }, spotImage, 100, 1, "white", 3);
    if (kept.Length != 1 || kept[0].Area != 1)
        throw new InvalidOperationException("總量篩選應留下亮點");
    var peak = Operators.ExtremeSpot(spotBox, spotImage, "white", 3);
    if (peak.Row != 2 || peak.Column != 2 || Math.Abs(peak.Height - 50) > 1e-9)
        throw new InvalidOperationException("最亮的小亮點應在中心");
    SameRegion(Operators.BandSpot(spotBox, spotImage, 40, 50, "white", 3), new Region(5, 5, new[] { 2 }, new[] { 2 }, new[] { 1 }), "亮點範圍");
    var reconSrc = new byte[16 * 12];
    for (int row = 4; row <= 8; row++)
        for (int column = 4; column <= 8; column++)
            reconSrc[row * 16 + column] = 200;
    for (int column = 9; column <= 13; column++)
        reconSrc[6 * 16 + column] = 200;
    reconSrc[10 * 16 + 14] = 200;
    var reconImage = ImageBuffer.Gray(16, 12, reconSrc);
    var openedSq = Operators.GrayOpeningRect(reconImage, 3);
    var restoredSq = Operators.GrayOpeningReconstruct(reconImage, 3);
    if (openedSq.Pixels[6 * 16 + 6] != 200 || openedSq.Pixels[6 * 16 + 11] != 0 || openedSq.Pixels[10 * 16 + 14] != 0)
        throw new InvalidOperationException("正方形開運算應去掉細臂和小點");
    if (restoredSq.Pixels[6 * 16 + 6] != 200 || restoredSq.Pixels[6 * 16 + 11] != 200 || restoredSq.Pixels[10 * 16 + 14] != 0)
        throw new InvalidOperationException("開運算重建應長回細臂");
    SameRegion(Operators.RegionOpeningGain(reconImage, 3), new Region(16, 12, new[] { 6 }, new[] { 9 }, new[] { 5 }), "開運算長回的亮部");
    var darkSrc = new byte[16 * 12];
    for (int i = 0; i < darkSrc.Length; i++)
        darkSrc[i] = 200;
    for (int row = 4; row <= 8; row++)
        for (int column = 4; column <= 8; column++)
            darkSrc[row * 16 + column] = 0;
    for (int column = 9; column <= 13; column++)
        darkSrc[6 * 16 + column] = 0;
    darkSrc[10 * 16 + 14] = 0;
    var darkImage = ImageBuffer.Gray(16, 12, darkSrc);
    var closedSq = Operators.GrayClosingRect(darkImage, 3);
    var closedRestored = Operators.GrayClosingReconstruct(darkImage, 3);
    if (closedSq.Pixels[6 * 16 + 11] != 200 || closedSq.Pixels[10 * 16 + 14] != 200)
        throw new InvalidOperationException("正方形閉運算應填上細縫和小洞");
    if (closedRestored.Pixels[6 * 16 + 11] != 0 || closedRestored.Pixels[10 * 16 + 14] != 200)
        throw new InvalidOperationException("閉運算重建應長回細縫");
    SameRegion(Operators.RegionClosingGain(darkImage, 3), new Region(16, 12, new[] { 6 }, new[] { 9 }, new[] { 5 }), "閉運算填上的細縫");
    var armBox = new Region(16, 12, new[] { 6 }, new[] { 9 }, new[] { 5 });
    if (Math.Abs(Operators.VolumeOpeningGain(armBox, reconImage, 3) - 5 * 200) > 1e-6)
        throw new InvalidOperationException("開運算長回量應等於細臂灰階總和");
    if (Math.Abs(Operators.VolumeClosingGain(armBox, darkImage, 3) - 5 * 200) > 1e-6)
        throw new InvalidOperationException("閉運算填上量應等於細縫灰階總和");
    var crossRuns = Operators.Union(
        new Region(7, 7, new[] { 3 }, new[] { 1 }, new[] { 5 }),
        new Region(7, 7, new[] { 0, 1, 2, 4, 5, 6 }, new[] { 3, 3, 3, 3, 3, 3 }, new[] { 1, 1, 1, 1, 1, 1 }));
    Region[] crossParts = Operators.SplitSkeleton(crossRuns);
    if (crossParts.Length != 4)
        throw new InvalidOperationException("十字骨架拆開應得四段");
    var leftBar = new Region(5, 4, new[] { 1 }, new[] { 0 }, new[] { 3 });
    var rightBar = new Region(5, 4, new[] { 1 }, new[] { 2 }, new[] { 3 });
    Region[] splitOverlap = Operators.ExpandRegion(new[] { leftBar, rightBar }, new Region(5, 4, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()), 1, "region");
    if (splitOverlap.Length != 2 || Operators.Intersection(splitOverlap[0], splitOverlap[1]).Area != 0)
        throw new InvalidOperationException("region 擴張應拆開重疊");
    var ring = Operators.Difference(
        new Region(16, 16, new[] { 4, 5, 6, 7, 8 }, new[] { 4, 4, 4, 4, 4 }, new[] { 5, 5, 5, 5, 5 }),
        new Region(16, 16, new[] { 5, 6, 7 }, new[] { 5, 5, 5 }, new[] { 3, 3, 3 }));
    var filledRing = Operators.FillUpShape(ring, "area", 1, 99999);
    if (filledRing.Area <= ring.Area)
        throw new InvalidOperationException("依面積填洞應補上內部");
    var line = new Region(8, 8, new[] { 3 }, new[] { 1 }, new[] { 6 });
    Region[] pruned = Operators.Prune(line, 1);
    if (pruned.Length != 1 || pruned[0].Area != 4)
        throw new InvalidOperationException("剪一次應去掉直線兩端");
    var hitDot = new Region(8, 8, new[] { 2 }, new[] { 2 }, new[] { 1 });
    var hitFg = new Region(8, 8, new[] { 1 }, new[] { 1 }, new[] { 1 });
    var hitBg = new Region(8, 8, new[] { 0, 1, 2 }, new[] { 0, 0, 0 }, new[] { 3, 1, 3 });
    hitBg = Operators.Union(hitBg, new Region(8, 8, new[] { 1 }, new[] { 2 }, new[] { 1 }));
    var foundHit = Operators.HitOrMiss(hitDot, hitFg, hitBg);
    if (foundHit.Area != 1)
        throw new InvalidOperationException("孤立點應被命中不中找到");
    var hatBlock = new Region(12, 12, new[] { 3, 4, 5, 6 }, new[] { 3, 3, 3, 3 }, new[] { 4, 4, 4, 4 });
    var hatSpeck = new Region(12, 12, new[] { 1 }, new[] { 10 }, new[] { 1 });
    var hatScene = Operators.Union(hatBlock, hatSpeck);
    var hatKernel = new Region(12, 12, new[] { 4, 5, 6 }, new[] { 4, 4, 4 }, new[] { 3, 3, 3 });
    var hat = Operators.TopHat(hatScene, hatKernel);
    if (hat.Area < 1)
        throw new InvalidOperationException("頂帽應留下小點");
    var pair = Operators.ConcatObj(new[] { hatBlock }, new[] { hatSpeck });
    if (pair.Length != 2)
        throw new InvalidOperationException("串接應保留兩個物件");
    if (Operators.CopyObj(pair, 1, 1).Length != 1 || Operators.RemoveObj(pair, new[] { 2.0 }).Length != 1)
        throw new InvalidOperationException("複製或拿掉物件數量不對");
    if (Operators.InsertObj(pair, new[] { hatBlock }, 1).Length != 3 || Operators.ReplaceObj(pair, new[] { hatSpeck }, 1).Length != 2)
        throw new InvalidOperationException("插入或替換物件數量不對");
    try
    {
        Operators.GrayOpeningRect(reconImage, 4);
        throw new InvalidOperationException("偶數遮罩應失敗");
    }
    catch (ArgumentException ex) when (ex.Message.Contains("奇數"))
    {
    }
    bool previousSpot = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managedOpen = Operators.GrayOpeningRect(reconImage, 3);
    var managedRestored = Operators.GrayOpeningReconstruct(reconImage, 3);
    double managedMean = Operators.SpotMean(spotBox, spotImage, "white", 3);
    NativeCore.UseNative = true;
    var nativeOpen = Operators.GrayOpeningRect(reconImage, 3);
    var nativeRestored = Operators.GrayOpeningReconstruct(reconImage, 3);
    double nativeMean = Operators.SpotMean(spotBox, spotImage, "white", 3);
    NativeCore.UseNative = previousSpot;
    if (!managedOpen.Pixels.AsSpan().SequenceEqual(nativeOpen.Pixels) || !managedRestored.Pixels.AsSpan().SequenceEqual(nativeRestored.Pixels) || Math.Abs(managedMean - nativeMean) > 1e-9)
        throw new InvalidOperationException("開運算、重建和亮點平均和 C# 後備不同");
    var band = new byte[25];
    for (int row = 1; row <= 3; row++)
        for (int column = 0; column < 5; column++)
            band[row * 5 + column] = 9;
    var skel = Operators.GraySkeleton(ImageBuffer.Gray(5, 5, band));
    if (skel.Pixels[12] != 9 || skel.Pixels[7] != 0)
        throw new InvalidOperationException("灰階骨架應留下中列");
    var circle = Operators.GrayErosionCircleImage(ImageBuffer.Gray(5, 5, hatSrc), 1);
    if (circle.Pixels[12] != 40)
        throw new InvalidOperationException("圓形侵蝕應把亮點拉回周圍");
    CompareRegion(block, 4, 5, 2.5);
    CompareRank(block);

    var bench = new byte[1920 * 1080];
    for (int i = 0; i < bench.Length; i++)
        bench[i] = (byte)((i * 17) & 255);
    var benchImage = ImageBuffer.Gray(1920, 1080, bench);
    Operators.GrayErosion(benchImage, 9, 9);
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 4; i++)
        Operators.GrayErosion(benchImage, 9, 9);
    watch.Stop();
    double nativeMs = watch.Elapsed.TotalMilliseconds;
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    Operators.GrayErosion(benchImage, 9, 9);
    watch.Restart();
    for (int i = 0; i < 4; i++)
        Operators.GrayErosion(benchImage, 9, 9);
    watch.Stop();
    double managedMs = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = previous;
    var speckDot = new Region(9, 9, new[] { 2 }, new[] { 5 }, new[] { 1 });
    CompareRegionCombine(block, speckDot, "布林");
    var canvas = ImageBuffer.Gray(9, 9, new byte[81]);
    SameRegion(Operators.Rectangle(canvas, 1, 1, 4, 4), new Region(9, 9, new[] { 1, 2, 3, 4 }, new[] { 1, 1, 1, 1 }, new[] { 4, 4, 4, 4 }), "產生矩形");
    CompareRegionGenCircle(canvas);
    var paintSrc = ImageBuffer.Gray(9, 9, new byte[81]);
    var painted = Operators.Paint(block, paintSrc, 220, "fill");
    if (painted.Pixels[3 * 9 + 3] != 220 || painted.Pixels[0] != 0)
        throw new InvalidOperationException("paint_region 和預期不同");
    CompareRegionXform(block);
    CompareRegionGeom(block);
    CompareRegionTrace();
    CompareRegionSplit();
    CompareRegionSector();
    CompareRegionThick();
    CompareRegionOverlap();
    CompareRegionDistance();
    CompareRegionSide();
    CompareRegionPartition();
    CompareRegionDefect();
    CompareRegionNest();
    CompareRegionBorder();
    CompareRegionNeighbor();
    CompareRegionMatch();
    CompareRegionAlign();
    CompareRegionGrid();
    CompareRegionStripe();
    CompareRegionSymmetry();
    CompareRegionEnd();
    CompareRegionHole();
    CompareRegionWindow();
    CompareRegionFill();
    CompareRegionLast();
    CompareGrayRestore();
    CompareGrayNoise();
    CompareOpticalFlow();
    CompareFft();
    CompareSegmentSplit();
    CompareGauge();
    Console.WriteLine("型態學原生檢查通過");
    Console.WriteLine($"1920x1080 的 9x9 侵蝕共 4 次：原生 {nativeMs:0.0} ms，C# {managedMs:0.0} ms，加速 {managedMs / nativeMs:0.0} 倍");
}

static void CompareRegionXform(Region block)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managedMove = Operators.MoveRegion(block, 1, 0);
    var managedMirror = Operators.MirrorRegion(block, "row");
    var managedZoom = Operators.ZoomRegion(block, 2, 2);
    var managedBin = Operators.RegionToBin(block, 200, 40);
    var managedDist = Operators.DistanceTransform(block, "chessboard", "true");
    NativeCore.UseNative = true;
    var nativeMove = Operators.MoveRegion(block, 1, 0);
    var nativeMirror = Operators.MirrorRegion(block, "row");
    var nativeZoom = Operators.ZoomRegion(block, 2, 2);
    var nativeBin = Operators.RegionToBin(block, 200, 40);
    var nativeDist = Operators.DistanceTransform(block, "chessboard", "true");
    NativeCore.UseNative = previous;
    SameRegion(nativeMove, managedMove, "平移後備");
    SameRegion(nativeMirror, managedMirror, "鏡像後備");
    SameRegion(nativeZoom, managedZoom, "縮放後備");
    if (!nativeBin.Pixels.AsSpan().SequenceEqual(managedBin.Pixels) || nativeBin.Pixels[3 * 9 + 3] != 200 || nativeBin.Pixels[0] != 40)
        throw new InvalidOperationException("region_to_bin 和後備不同");
    if (!nativeDist.Pixels.AsSpan().SequenceEqual(managedDist.Pixels) || nativeDist.Pixels[4 * 9 + 4] != 0 || nativeDist.Pixels[0] == 0)
        throw new InvalidOperationException("distance_transform 和後備不同");
    var image = ImageBuffer.Gray(6, 5, new byte[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30 });
    var cropped = Operators.CropPart(image, 1, 1, 3, 2);
    if (cropped.Width != 3 || cropped.Height != 2 || cropped.Pixels[0] != 8)
        throw new InvalidOperationException("crop_part 和預期不同");
    var relative = Operators.CropDomainRel(image, 1, 1, 1, 1);
    if (relative.Width != 4 || relative.Height != 3 || relative.Pixels[0] != 8)
        throw new InvalidOperationException("crop_domain_rel 和預期不同");
}

static void CompareRegionTrace()
{
    var square = new Region(6, 6, new[] { 1, 2, 3 }, new[] { 1, 1, 1 }, new[] { 3, 3, 3 });
    var empty = new Region(6, 6, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var line = new Region(7, 5, new[] { 2 }, new[] { 1 }, new[] { 5 });
    var dot = new Region(5, 5, new[] { 2 }, new[] { 2 }, new[] { 1 });
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    Operators.GetRegionContour(square, out int[] managedRows, out int[] managedCols);
    Operators.GetRegionContour(line, out int[] managedLineRows, out int[] managedLineCols);
    NativeCore.UseNative = true;
    Operators.GetRegionContour(square, out int[] nativeRows, out int[] nativeCols);
    Operators.GetRegionContour(line, out int[] nativeLineRows, out int[] nativeLineCols);
    NativeCore.UseNative = previous;
    if (!managedRows.SequenceEqual(nativeRows) || !managedCols.SequenceEqual(nativeCols))
        throw new InvalidOperationException("外輪廓和後備不同");
    int[] expectRows = { 1, 2, 3, 3, 3, 2, 1, 1 };
    int[] expectCols = { 1, 1, 1, 2, 3, 3, 3, 2 };
    if (!nativeRows.SequenceEqual(expectRows) || !nativeCols.SequenceEqual(expectCols))
        throw new InvalidOperationException("3x3 外輪廓次序和 OpenCV 不同");
    int[] lineCols = { 1, 2, 3, 4, 5, 4, 3, 2 };
    if (nativeLineRows.Length != 8 || !nativeLineCols.SequenceEqual(lineCols) || !managedLineCols.SequenceEqual(lineCols))
        throw new InvalidOperationException("細線外輪廓和 OpenCV 不同");
    Operators.GetRegionContour(dot, out int[] dotRows, out int[] dotCols);
    if (dotRows.Length != 1 || dotRows[0] != 2 || dotCols[0] != 2)
        throw new InvalidOperationException("單點外輪廓應只有自己");
    try
    {
        Operators.GetRegionContour(empty, out _, out _);
        throw new InvalidOperationException("空區域輪廓應失敗");
    }
    catch (ArgumentException)
    {
    }

    double[] identity = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    double[] shift = { 1, 0, 1, 0, 1, 2 };
    double[] half = { 1, 0, 0.5, 0, 1, 0.5, 0, 0, 1 };
    double[] rotate = { 0, 1, 0, -1, 0, 8, 0, 0, 1 };
    double[] perspective = { 1, 0, 0, 0, 1, 0, 0.01, 0.02, 1 };
    var mid = new Region(9, 9, new[] { 3, 4, 5 }, new[] { 2, 2, 2 }, new[] { 3, 3, 3 });
    NativeCore.UseNative = false;
    Region[] managedId = Operators.ProjectiveTransRegion(square, identity, "nearest_neighbor");
    Region[] managedShift = Operators.ProjectiveTransRegion(square, shift, "constant");
    Region[] managedHalf = Operators.ProjectiveTransRegion(new Region(8, 8, new[] { 2, 3, 4 }, new[] { 2, 2, 2 }, new[] { 3, 3, 3 }), half, "nearest_neighbor");
    Region[] managedRot = Operators.ProjectiveTransRegion(mid, rotate, "nearest_neighbor");
    Region[] managedPersp = Operators.ProjectiveTransRegion(new Region(8, 8, new[] { 2, 3, 4 }, new[] { 2, 2, 2 }, new[] { 3, 3, 3 }), perspective, "nearest_neighbor");
    NativeCore.UseNative = true;
    Region[] nativeId = Operators.ProjectiveTransRegion(square, identity, "nearest_neighbor");
    Region[] nativeShift = Operators.ProjectiveTransRegion(square, shift, "constant");
    Region[] nativeHalf = Operators.ProjectiveTransRegion(new Region(8, 8, new[] { 2, 3, 4 }, new[] { 2, 2, 2 }, new[] { 3, 3, 3 }), half, "nearest_neighbor");
    Region[] nativeRot = Operators.ProjectiveTransRegion(mid, rotate, "nearest_neighbor");
    Region[] nativePersp = Operators.ProjectiveTransRegion(new Region(8, 8, new[] { 2, 3, 4 }, new[] { 2, 2, 2 }, new[] { 3, 3, 3 }), perspective, "nearest_neighbor");
    NativeCore.UseNative = previous;
    SameRegion(nativeId[0], square, "投影單位矩陣");
    SameRegion(managedId[0], nativeId[0], "投影單位後備");
    SameRegion(managedShift[0], nativeShift[0], "投影平移後備");
    if (nativeShift[0].Rows[0] != 2 || nativeShift[0].Columns[0] != 3)
        throw new InvalidOperationException("投影平移方向不對");
    SameRegion(managedHalf[0], nativeHalf[0], "投影半像素後備");
    if (nativeHalf[0].Rows.Length != 4 || nativeHalf[0].Lengths[0] != 4)
        throw new InvalidOperationException("半像素平移應依偶數捨入擴成 4 列");
    SameRegion(managedRot[0], nativeRot[0], "投影旋轉後備");
    SameRegion(nativeRot[0], new Region(9, 9, new[] { 2, 3, 4 }, new[] { 3, 3, 3 }, new[] { 3, 3, 3 }), "投影旋轉九十度");
    SameRegion(managedPersp[0], nativePersp[0], "投影透視後備");
    if (nativePersp[0].Area != 8)
        throw new InvalidOperationException("透視最近鄰應留下 8 個像素");
    if (Operators.ProjectiveTransRegion(empty, identity, "nearest_neighbor").Length != 0)
        throw new InvalidOperationException("空區域投影應得到空集合");
    try
    {
        Operators.ProjectiveTransRegion(square, new double[] { 1, 0, 0, 2, 0, 0, 0, 0, 1 }, "nearest_neighbor");
        throw new InvalidOperationException("奇異投影矩陣應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.ProjectiveTransRegion(square, identity, "bilinear");
        throw new InvalidOperationException("錯誤插值應失敗");
    }
    catch (ArgumentException)
    {
    }

    var tee = new Region(7, 7, new[] { 1, 2, 3, 4, 5 }, new[] { 1, 3, 3, 3, 3 }, new[] { 5, 1, 1, 1, 1 });
    var why = new Region(7, 7, new[] { 1, 1, 2, 2, 3, 4, 5 }, new[] { 1, 5, 2, 4, 3, 3, 3 }, new[] { 1, 1, 1, 1, 1, 1, 1 });
    var cross = new Region(7, 7, new[] { 1, 1, 2, 2, 3, 4, 4, 5, 5 }, new[] { 1, 5, 2, 4, 3, 2, 4, 1, 5 }, new[] { 1, 1, 1, 1, 1, 1, 1, 1, 1 });
    NativeCore.UseNative = false;
    Operators.JunctionsSkeleton(tee, out Region managedEnds, out Region managedJoints);
    NativeCore.UseNative = true;
    Operators.JunctionsSkeleton(tee, out Region nativeEnds, out Region nativeJoints);
    Operators.JunctionsSkeleton(why, out Region yEnds, out Region yJoints);
    Operators.JunctionsSkeleton(cross, out Region xEnds, out Region xJoints);
    Operators.JunctionsSkeleton(empty, out Region emptyEnds, out Region emptyJoints);
    NativeCore.UseNative = previous;
    SameRegion(managedEnds, nativeEnds, "骨架端點後備");
    SameRegion(managedJoints, nativeJoints, "骨架交叉後備");
    if (nativeEnds.Area != 3 || nativeJoints.Area != 1)
        throw new InvalidOperationException("T 骨架應有 3 個端點和 1 個交叉");
    if (yEnds.Area != 3 || yJoints.Area != 1)
        throw new InvalidOperationException("Y 骨架應有 3 個端點和 1 個交叉");
    if (xEnds.Area != 4 || xJoints.Area != 1)
        throw new InvalidOperationException("X 骨架應有 4 個端點和 1 個交叉");
    if (emptyEnds.Area != 0 || emptyJoints.Area != 0)
        throw new InvalidOperationException("空骨架不應有端點");

    NativeCore.UseNative = false;
    Operators.InnerRectangle1(square, out int mRow1, out int mCol1, out int mRow2, out int mCol2);
    Operators.HammingDistance(square, new Region(6, 6, new[] { 1, 2, 3 }, new[] { 2, 2, 2 }, new[] { 3, 3, 3 }), out int managedHam, out double managedSim);
    NativeCore.UseNative = true;
    Operators.InnerRectangle1(square, out int nRow1, out int nCol1, out int nRow2, out int nCol2);
    Operators.HammingDistance(square, new Region(6, 6, new[] { 1, 2, 3 }, new[] { 2, 2, 2 }, new[] { 3, 3, 3 }), out int nativeHam, out double nativeSim);
    NativeCore.UseNative = previous;
    if (mRow1 != nRow1 || mCol1 != nCol1 || nRow1 != 1 || nCol1 != 1 || nRow2 != 3 || nCol2 != 3)
        throw new InvalidOperationException("內接矩形和預期不同");
    if (managedHam != nativeHam || nativeHam != 6 || Math.Abs(nativeSim - managedSim) > 1e-12)
        throw new InvalidOperationException("漢明距離和預期不同");
    Operators.HammingDistance(empty, empty, out int emptyHam, out double emptySim);
    if (emptyHam != 0 || emptySim != 1)
        throw new InvalidOperationException("兩個空區域應距離 0 相似 1");
    var kept = Operators.SelectRegionPoint(new[] { square, dot }, new[] { 2.0 }, new[] { 2.0 });
    if (kept.Length != 2)
        throw new InvalidOperationException("點 (2,2) 應同時留下方塊和單點");
    var missed = Operators.SelectRegionPoint(new[] { square }, new[] { 0.0 }, new[] { 0.0 });
    if (missed.Length != 0)
        throw new InvalidOperationException("沒碰到的點應得到空集合");
    var blank = Operators.GenEmptyRegion();
    if (blank.Width != 640 || blank.Height != 480 || blank.Area != 0)
        throw new InvalidOperationException("空區域預設應是 640x480");
}

static Region SplitRect(int width, int height, int row1, int column1, int row2, int column2)
{
    int rows = row2 - row1 + 1;
    var rr = new int[rows];
    var cc = new int[rows];
    var ll = new int[rows];
    for (int i = 0; i < rows; i++)
    {
        rr[i] = row1 + i;
        cc[i] = column1;
        ll[i] = column2 - column1 + 1;
    }
    return new Region(width, height, rr, cc, ll);
}

static void SameObjects(Region[] actual, Region[] expect, string label)
{
    if (actual.Length != expect.Length)
        throw new InvalidOperationException($"{label} 物件 {actual.Length}，參考 {expect.Length}");
    for (int i = 0; i < expect.Length; i++)
        SameRegion(actual[i], expect[i], label + " #" + (i + 1));
}

static void CompareRegionSplit()
{
    var empty = new Region(8, 8, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var gapRows = new List<int>();
    var gapCols = new List<int>();
    var gapLens = new List<int>();
    for (int row = 5; row <= 8; row++)
    {
        gapRows.Add(row);
        gapCols.Add(2);
        gapLens.Add(16);
        gapRows.Add(row);
        gapCols.Add(21);
        gapLens.Add(17);
    }
    var gapped = new Region(40, 20, gapRows.ToArray(), gapCols.ToArray(), gapLens.ToArray());
    var square = SplitRect(40, 20, 2, 2, 12, 12);
    var tall = SplitRect(40, 20, 1, 10, 18, 13);
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    Region[] managedGap = Operators.PartitionDynamic(gapped, 12, 40);
    Region[] managedSquare = Operators.PartitionDynamic(square, 5, 20);
    Region[] managedTall = Operators.PartitionDynamic(tall, 6, 30);
    NativeCore.UseNative = true;
    Region[] nativeGap = Operators.PartitionDynamic(gapped, 12, 40);
    Region[] nativeSquare = Operators.PartitionDynamic(square, 5, 20);
    Region[] nativeTall = Operators.PartitionDynamic(tall, 6, 30);
    NativeCore.UseNative = previous;
    SameObjects(managedGap, nativeGap, "動態切開後備");
    SameObjects(managedSquare, nativeSquare, "方塊切開後備");
    SameObjects(managedTall, nativeTall, "直條切開後備");
    if (nativeGap.Length != 2 || nativeGap[0].Columns[0] != 2 || nativeGap[1].Columns[0] != 21)
        throw new InvalidOperationException("有缺口的橫條應切成兩段");
    if (nativeSquare.Length != 3 || nativeSquare[0].Columns[0] != 2 || nativeSquare[1].Columns[0] != 6 || nativeSquare[2].Columns[0] != 10)
        throw new InvalidOperationException("方塊應沿行切成三段");
    if (nativeTall.Length != 4 || nativeTall[0].Rows[0] != 1 || nativeTall[3].Rows[0] != 13)
        throw new InvalidOperationException("直條應沿列切成四段");
    if (Operators.PartitionDynamic(empty, 5, 20).Length != 0)
        throw new InvalidOperationException("空區域切開應得到空集合");
    try
    {
        Operators.PartitionDynamic(square, 0.5, 20);
        throw new InvalidOperationException("Distance 小於 1 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.PartitionDynamic(square, 5, 120);
        throw new InvalidOperationException("Percent 超出範圍應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }

    var left = SplitRect(6, 6, 1, 1, 3, 3);
    var right = SplitRect(6, 6, 1, 2, 3, 4);
    NativeCore.UseNative = false;
    Region managedXor = Operators.SymmDifference(left, right);
    NativeCore.UseNative = true;
    Region nativeXor = Operators.SymmDifference(left, right);
    NativeCore.UseNative = previous;
    SameRegion(managedXor, nativeXor, "對稱差後備");
    if (nativeXor.Area != 6)
        throw new InvalidOperationException("3x3 錯開一格的對稱差應是 6 像素");
    SameRegion(Operators.SymmDifference(left, left), new Region(6, 6, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()), "相同區域對稱差");
    try
    {
        Operators.SymmDifference(left, new Region(5, 5, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()));
        throw new InvalidOperationException("尺寸不同的對稱差應失敗");
    }
    catch (ArgumentException)
    {
    }

    var overlapA = SplitRect(6, 6, 1, 1, 3, 3);
    var overlapB = SplitRect(6, 6, 2, 2, 4, 4);
    int[] indices = Operators.GetRegionIndex(new[] { overlapA, overlapB }, new[] { 2.0, 0.0, 5.4 }, new[] { 2.0, 0.0, 5.4 });
    if (indices.Length != 3 || indices[0] != 1 || indices[1] != 0 || indices[2] != 0)
        throw new InvalidOperationException("重疊點應回傳編號較小的物件，越界是 0");
    if (Operators.GetRegionIndex(overlapB, 2.4, 2.6) != 1)
        throw new InvalidOperationException("點座標應先四捨五入再判斷");
    try
    {
        Operators.GetRegionIndex(new[] { overlapA }, new[] { 1.0 }, Array.Empty<double>());
        throw new InvalidOperationException("點列長度不同應失敗");
    }
    catch (ArgumentException)
    {
    }

    var nearA = SplitRect(9, 9, 2, 2, 4, 4);
    var nearB = SplitRect(9, 9, 2, 6, 4, 7);
    var diag = new Region(9, 9, new[] { 5 }, new[] { 5 }, new[] { 1 });
    NativeCore.UseNative = false;
    Operators.FindNeighbors(new[] { nearA }, new[] { nearB }, 2.0, out Region[] managedN1, out Region[] managedN2);
    Operators.FindNeighbors(new[] { nearA }, new[] { diag }, 1.3, out Region[] managedFar1, out _);
    NativeCore.UseNative = true;
    Operators.FindNeighbors(new[] { nearA }, new[] { nearB }, 1.0, out Region[] far1, out Region[] far2);
    Operators.FindNeighbors(new[] { nearA }, new[] { nearB }, 2.0, out Region[] close1, out Region[] close2);
    Operators.FindNeighbors(new[] { nearA }, new[] { diag }, 1.3, out Region[] diagNo, out _);
    Operators.FindNeighbors(new[] { nearA }, new[] { diag }, 1.4, out Region[] diagYes, out _);
    Operators.FindNeighbors(new[] { nearA }, new[] { SplitRect(9, 9, 3, 3, 6, 6) }, 0, out Region[] overlapHit, out _);
    NativeCore.UseNative = previous;
    SameObjects(managedN1, close1, "鄰居後備");
    SameObjects(managedN2, close2, "鄰居另一邊後備");
    if (far1.Length != 0 || far2.Length != 0)
        throw new InvalidOperationException("距離 1 不應把隔一格的物件當鄰居");
    if (close1.Length != 1 || close2.Length != 1)
        throw new InvalidOperationException("距離 2 應留下隔一格的物件");
    if (managedFar1.Length != 0 || diagNo.Length != 0 || diagYes.Length != 1)
        throw new InvalidOperationException("斜角鄰居距離應是 1.4");
    if (overlapHit.Length != 1)
        throw new InvalidOperationException("距離 0 應留下重疊物件");
    try
    {
        Operators.FindNeighbors(new[] { nearA }, new[] { nearB }, -1, out _, out _);
        throw new InvalidOperationException("負的 MaxDistance 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }

    var runs = new Region(10, 6, new[] { 1, 2, 3, 4 }, new[] { 1, 2, 0, 3 }, new[] { 7, 2, 1, 6 });
    NativeCore.UseNative = false;
    Region managedClip = Operators.EliminateRuns(runs, 2);
    NativeCore.UseNative = true;
    Region nativeClip = Operators.EliminateRuns(runs, 2);
    NativeCore.UseNative = previous;
    SameRegion(managedClip, nativeClip, "去掉短行程後備");
    if (nativeClip.Rows.Length != 2 || nativeClip.Lengths[0] != 7 || nativeClip.Lengths[1] != 6)
        throw new InvalidOperationException("長度小於等於 2 的行程應去掉");
    if (Operators.EliminateRuns(new[] { runs, empty }, 2).Length != 1)
        throw new InvalidOperationException("被清光的物件不應留下");
    try
    {
        Operators.EliminateRuns(runs, -1);
        throw new InvalidOperationException("負的 ElimShorter 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }

    var ringRows = new List<int>();
    var ringCols = new List<int>();
    var ringLens = new List<int>();
    for (int row = 2; row <= 8; row++)
    {
        for (int column = 2; column <= 8; column++)
        {
            bool hole = (row >= 4 && row <= 6 && column >= 4 && column <= 6) || (row == 3 && column == 3);
            if (hole)
                continue;
            if (ringRows.Count > 0 && ringRows[^1] == row && ringCols[^1] + ringLens[^1] == column)
                ringLens[^1]++;
            else
            {
                ringRows.Add(row);
                ringCols.Add(column);
                ringLens.Add(1);
            }
        }
    }
    var ring = new Region(11, 11, ringRows.ToArray(), ringCols.ToArray(), ringLens.ToArray());
    NativeCore.UseNative = false;
    Operators.ConnectAndHoles(ring, out Region[] managedConn, out Region[] managedHoles);
    NativeCore.UseNative = true;
    Operators.ConnectAndHoles(ring, out Region[] nativeConn, out Region[] nativeHoles);
    NativeCore.UseNative = previous;
    SameObjects(managedConn, nativeConn, "連通物件後備");
    SameObjects(managedHoles, nativeHoles, "孔洞後備");
    if (nativeConn.Length != 1 || nativeHoles.Length != 1 || nativeHoles[0].Area != 10)
        throw new InvalidOperationException("方環應有一個面積 10 的孔");
    var notchRows = new List<int>();
    var notchCols = new List<int>();
    var notchLens = new List<int>();
    for (int row = 0; row <= 4; row++)
    {
        if (row <= 1)
        {
            notchRows.Add(row);
            notchCols.Add(0);
            notchLens.Add(2);
            notchRows.Add(row);
            notchCols.Add(4);
            notchLens.Add(1);
        }
        else
        {
            notchRows.Add(row);
            notchCols.Add(0);
            notchLens.Add(5);
        }
    }
    var notch = new Region(8, 8, notchRows.ToArray(), notchCols.ToArray(), notchLens.ToArray());
    Operators.ConnectAndHoles(notch, out _, out Region[] edgeHoles);
    if (edgeHoles.Length != 0)
        throw new InvalidOperationException("碰到邊緣的缺口不應算孔");
    Operators.ConnectAndHoles(empty, out Region[] emptyConn, out Region[] emptyHoles);
    if (emptyConn.Length != 0 || emptyHoles.Length != 0)
        throw new InvalidOperationException("空區域不應有物件或孔");
}

static void CompareRegionSector()
{
    var square = SplitRect(12, 12, 2, 2, 7, 7);
    var empty = new Region(12, 12, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var point = new Region(5, 5, new[] { 2 }, new[] { 2 }, new[] { 1 });
    var line = new Region(10, 7, new[] { 3 }, new[] { 1 }, new[] { 7 });
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    Operators.GetRegionPolygon(square, 2, out int[] managedRows, out int[] managedCols);
    Region managedSector = Operators.GenCircleSector(20, 20, 10, 0, Math.PI / 2);
    Region managedEllipse = Operators.GenEllipseSector(20, 20, 0, 16, 8, 0, Math.PI / 2);
    NativeCore.UseNative = true;
    Operators.GetRegionPolygon(square, 2, out int[] nativeRows, out int[] nativeCols);
    Region nativeSector = Operators.GenCircleSector(20, 20, 10, 0, Math.PI / 2);
    Region nativeEllipse = Operators.GenEllipseSector(20, 20, 0, 16, 8, 0, Math.PI / 2);
    NativeCore.UseNative = previous;
    if (!managedRows.SequenceEqual(nativeRows) || !managedCols.SequenceEqual(nativeCols))
        throw new InvalidOperationException("多邊形和後備不同");
    int[] expectRows = { 2, 7, 7, 2 };
    int[] expectCols = { 2, 2, 7, 7 };
    if (!nativeRows.SequenceEqual(expectRows) || !nativeCols.SequenceEqual(expectCols))
        throw new InvalidOperationException("方塊多邊形頂點和 OpenCV 不同");
    SameRegion(managedSector, nativeSector, "扇形後備");
    SameRegion(managedEllipse, nativeEllipse, "橢圓扇形後備");
    if (nativeSector.Area != 98 || nativeEllipse.Area != 124)
        throw new InvalidOperationException("扇形面積和 OpenCV 不同");
    NativeCore.UseNative = false;
    Operators.GetRegionPolygon(point, 1, out int[] managedPointRows, out int[] managedPointCols);
    Operators.GetRegionPolygon(line, 1, out int[] managedLineRows, out int[] managedLineCols);
    Region managedWrap = Operators.GenCircleSector(20, 20, 10, 350 * Math.PI / 180, 20 * Math.PI / 180);
    Region managedFullEllipse = Operators.GenEllipseSector(20, 20, 30 * Math.PI / 180, 16, 8, 0, Math.PI * 2);
    NativeCore.UseNative = true;
    Operators.GetRegionPolygon(point, 1, out int[] pointRows, out int[] pointCols);
    Operators.GetRegionPolygon(line, 1, out int[] lineRows, out int[] lineCols);
    Region nativeWrap = Operators.GenCircleSector(20, 20, 10, 350 * Math.PI / 180, 20 * Math.PI / 180);
    Region nativeFullEllipse = Operators.GenEllipseSector(20, 20, 30 * Math.PI / 180, 16, 8, 0, Math.PI * 2);
    NativeCore.UseNative = previous;
    if (!managedPointRows.SequenceEqual(pointRows) || !managedPointCols.SequenceEqual(pointCols))
        throw new InvalidOperationException("單點多邊形和後備不同");
    if (!managedLineRows.SequenceEqual(lineRows) || !managedLineCols.SequenceEqual(lineCols))
        throw new InvalidOperationException("細線多邊形和後備不同");
    SameRegion(managedWrap, nativeWrap, "跨零度扇形後備");
    SameRegion(managedFullEllipse, nativeFullEllipse, "整圈橢圓後備");
    if (pointRows.Length != 1 || pointRows[0] != 2 || pointCols[0] != 2)
        throw new InvalidOperationException("單點多邊形應只有自己");
    if (lineRows.Length != 2 || lineCols[0] != 1 || lineCols[1] != 7)
        throw new InvalidOperationException("細線多邊形應只留兩端");
    Operators.GetRegionPolygon(new[] { point, line }, 1, out int[] joinedRows, out int[] joinedCols);
    if (joinedRows.Length != 3 || joinedCols[0] != 2 || joinedCols[1] != 1 || joinedCols[2] != 7)
        throw new InvalidOperationException("多個物件的多邊形應依序接在一起");
    if (Operators.GenCircleSector(20, 20, 10, 0, 0).Area != 0)
        throw new InvalidOperationException("兩角相同應得到空扇形");
    if (Operators.GenCircleSector(20, 20, 10, 0, Math.PI * 4).Area != 317)
        throw new InvalidOperationException("相差兩整圈應收成實心圓");
    if (Operators.GenCircleSector(20, 20, 10, 0, Math.PI * 3).Area != 185)
        throw new InvalidOperationException("超過一整圈的角度應先收進 2π");
    if (Operators.GenCircleSector(20, 20, 10, 0, Math.PI * 2).Area != 317)
        throw new InvalidOperationException("一整圈應是實心圓");
    if (Operators.GenCircleSector(20, 20, 0, 0, Math.PI / 2).Area != 1)
        throw new InvalidOperationException("半徑 0 應只留下圓心");
    if (nativeWrap.Area != 38)
        throw new InvalidOperationException("跨零度扇形面積和 OpenCV 不同");
    if (Operators.GenCircleSector(20, 20, 10, -30 * Math.PI / 180, 30 * Math.PI / 180).Area != 66)
        throw new InvalidOperationException("負角度扇形面積和 OpenCV 不同");
    if (nativeFullEllipse.Area != 433)
        throw new InvalidOperationException("旋轉整圈橢圓面積和 OpenCV 不同");
    var clipCanvas = ImageBuffer.Gray(24, 24, new byte[24 * 24]);
    if (Operators.GenCircleSector(clipCanvas, 2, 2, 10, 0, Math.PI).Area != 120)
        throw new InvalidOperationException("裁切扇形面積和 OpenCV 不同");
    if (Operators.TestSubsetRegion(empty, square) != 1 || Operators.TestSubsetRegion(square, empty) != 0)
        throw new InvalidOperationException("空區域包含判斷不對");
    var other = SplitRect(12, 12, 1, 1, 3, 3);
    if (Operators.TestEqualRegion(square, square) != 1 || Operators.TestEqualRegion(square, other) != 0)
        throw new InvalidOperationException("區域相等判斷不對");
    var left = SplitRect(12, 12, 2, 0, 4, 1);
    var right = SplitRect(12, 12, 2, 8, 4, 10);
    var touch = SplitRect(12, 12, 2, 0, 4, 2);
    var above = SplitRect(12, 12, 0, 4, 1, 6);
    var below = SplitRect(12, 12, 9, 4, 11, 6);
    Region[] picked = Operators.SelectRegionSpatial(new[] { left, right, touch }, new[] { square }, "left");
    if (picked.Length != 1 || picked[0].Columns[0] != 0)
        throw new InvalidOperationException("left 應只留下不相貼的左邊物件");
    if (Operators.SelectRegionSpatial(new[] { left, right, touch }, new[] { square }, "right").Length != 1)
        throw new InvalidOperationException("right 應只留下右邊物件");
    if (Operators.SelectRegionSpatial(new[] { above, below, square }, new[] { square }, "above").Length != 1)
        throw new InvalidOperationException("above 應只留下上方物件");
    if (Operators.SelectRegionSpatial(new[] { above, below, square }, new[] { square }, "below").Length != 1)
        throw new InvalidOperationException("below 應只留下下方物件");
    var labels = Operators.RegionToLabel(new[] { left, square });
    if (labels.Pixels[2 * 12 + 0] != 1 || labels.Pixels[2 * 12 + 2] != 2)
        throw new InvalidOperationException("後面的物件應蓋掉重疊標籤");
    Region[] restored = Operators.LabelToRegion(labels);
    if (restored.Length != 2)
        throw new InvalidOperationException("標籤應還原成兩個物件");
    var splitGray = new byte[16];
    splitGray[0] = 4;
    splitGray[15] = 4;
    splitGray[5] = 2;
    Region[] splitObjects = Operators.LabelToRegion(ImageBuffer.Gray(4, 4, splitGray));
    if (splitObjects.Length != 2 || splitObjects[0].Area != 1 || splitObjects[1].Area != 2)
        throw new InvalidOperationException("同一個灰階就算斷開也應是一個物件，並依灰階由小到大");
    var domainGray = new byte[16];
    domainGray[0] = 3;
    domainGray[5] = 3;
    domainGray[10] = 7;
    var domainImage = Operators.ReduceDomain(ImageBuffer.Gray(4, 4, domainGray), SplitRect(4, 4, 0, 0, 0, 1));
    Region[] domainObjects = Operators.LabelToRegion(domainImage);
    if (domainObjects.Length != 1 || domainObjects[0].Area != 1)
        throw new InvalidOperationException("定義域外的標籤不應留下");
    var tooMany = new Region[256];
    for (int i = 0; i < tooMany.Length; i++)
        tooMany[i] = point;
    try
    {
        Operators.RegionToLabel(tooMany);
        throw new InvalidOperationException("超過 255 個物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GetRegionPolygon(empty, 1, out _, out _);
        throw new InvalidOperationException("空區域多邊形應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GetRegionPolygon(square, -1, out _, out _);
        throw new InvalidOperationException("負的 Tolerance 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.GenCircleSector(10, 10, -1, 0, 1);
        throw new InvalidOperationException("負半徑應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.GenEllipseSector(10, 10, 0, 0, 4, 0, 1);
        throw new InvalidOperationException("橢圓半徑 0 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.SelectRegionSpatial(square, square, "up");
        throw new InvalidOperationException("無效方位應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionThick()
{
    var square = SplitRect(8, 8, 2, 2, 6, 6);
    var empty = new Region(8, 8, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var point = new Region(5, 5, new[] { 2 }, new[] { 2 }, new[] { 1 });
    var line = new Region(9, 5, new[] { 2 }, new[] { 1 }, new[] { 7 });
    var full = SplitRect(4, 4, 0, 0, 3, 3);
    var dumbRows = new List<int>();
    var dumbCols = new List<int>();
    var dumbLens = new List<int>();
    for (int row = 2; row <= 8; row++)
    {
        if (row >= 4 && row <= 6)
        {
            dumbRows.Add(row);
            dumbCols.Add(1);
            dumbLens.Add(19);
        }
        else
        {
            dumbRows.Add(row);
            dumbCols.Add(1);
            dumbLens.Add(7);
            dumbRows.Add(row);
            dumbCols.Add(13);
            dumbLens.Add(7);
        }
    }
    var dumbbell = new Region(21, 11, dumbRows.ToArray(), dumbCols.ToArray(), dumbLens.ToArray());
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    ImageBuffer managedImage = Operators.ThicknessImage(square, "chessboard");
    Operators.ThicknessMax(square, "chessboard", out int[] managedRows, out int[] managedCols, out double[] managedDist);
    Operators.ThicknessNeck(dumbbell, "chessboard", out int[] managedNeckRows, out int[] managedNeckCols, out double[] managedNeck);
    double[] managedMean = Operators.ThicknessMean(dumbbell, "chessboard");
    double[] managedRatio = Operators.NeckRatio(dumbbell, "chessboard");
    double[] managedSum = Operators.ThicknessSum(square, "chessboard");
    Region managedBand = Operators.BandThickness(square, 3, 3, "chessboard");
    ImageBuffer managedEuclid = Operators.ThicknessImage(square, "euclidean");
    NativeCore.UseNative = true;
    ImageBuffer nativeImage = Operators.ThicknessImage(square, "chessboard");
    Operators.ThicknessMax(square, "chessboard", out int[] nativeRows, out int[] nativeCols, out double[] nativeDist);
    Operators.ThicknessNeck(dumbbell, "chessboard", out int[] neckRows, out int[] neckCols, out double[] neckDist);
    double[] nativeMean = Operators.ThicknessMean(dumbbell, "chessboard");
    double[] nativeRatio = Operators.NeckRatio(dumbbell, "chessboard");
    double[] nativeSum = Operators.ThicknessSum(square, "chessboard");
    Region nativeBand = Operators.BandThickness(square, 3, 3, "chessboard");
    ImageBuffer nativeEuclid = Operators.ThicknessImage(square, "euclidean");
    NativeCore.UseNative = previous;
    if (!managedImage.Pixels.AsSpan().SequenceEqual(nativeImage.Pixels) || !managedEuclid.Pixels.AsSpan().SequenceEqual(nativeEuclid.Pixels))
        throw new InvalidOperationException("厚度影像和後備不同");
    if (!managedRows.SequenceEqual(nativeRows) || !managedCols.SequenceEqual(nativeCols) || !managedDist.SequenceEqual(nativeDist))
        throw new InvalidOperationException("最遠點和後備不同");
    if (!managedNeckRows.SequenceEqual(neckRows) || !managedNeckCols.SequenceEqual(neckCols) || !managedNeck.SequenceEqual(neckDist))
        throw new InvalidOperationException("細腰和後備不同");
    if (!managedMean.SequenceEqual(nativeMean) || !managedRatio.SequenceEqual(nativeRatio) || !managedSum.SequenceEqual(nativeSum))
        throw new InvalidOperationException("厚度統計和後備不同");
    SameRegion(managedBand, nativeBand, "距離帶後備");
    if (nativeImage.Pixels[4 * 8 + 4] != 3 || nativeImage.Pixels[2 * 8 + 2] != 1 || nativeImage.Pixels[0] != 0)
        throw new InvalidOperationException("方塊厚度和 OpenCV 不同");
    if (nativeRows[0] != 4 || nativeCols[0] != 4 || nativeDist[0] != 3)
        throw new InvalidOperationException("方塊最遠點應在中心");
    if (nativeSum[0] != 35)
        throw new InvalidOperationException("方塊距離總和應是 35");
    if (neckRows[0] != 5 || neckCols[0] != 7 || neckDist[0] != 2)
        throw new InvalidOperationException("啞鈴最細處和 OpenCV 不同");
    if (Math.Abs(nativeMean[0] - 2.444444417953491) > 1e-6 || Math.Abs(nativeRatio[0] - 0.5) > 1e-6)
        throw new InvalidOperationException("啞鈴平均厚度或細腰比不對");
    if (nativeBand.Area != 1 || nativeBand.Rows[0] != 4 || nativeBand.Columns[0] != 4)
        throw new InvalidOperationException("距離 3 的帶應只留中心");
    Operators.ThicknessMax(point, "chessboard", out int[] pointRows, out int[] pointCols, out double[] pointDist);
    if (pointRows[0] != 2 || pointCols[0] != 2 || pointDist[0] != 1)
        throw new InvalidOperationException("單點厚度應是 1");
    Operators.ThicknessNeck(line, "city-block", out _, out _, out double[] lineNeck);
    if (lineNeck[0] != 1)
        throw new InvalidOperationException("細線最細處應是 1");
    if (Operators.ThicknessImage(full, "chessboard").Pixels[0] != 255)
        throw new InvalidOperationException("整張都是前景時厚度應截成 255");
    if (!double.IsPositiveInfinity(Operators.ThicknessSum(full, "chessboard")[0]))
        throw new InvalidOperationException("整張前景的距離總和應溢成無限大");
    Region swapped = Operators.BandThickness(square, 5, 2, "chessboard");
    if (swapped.Area != 9)
        throw new InvalidOperationException("寫反的上下限應自動對調");
    var thin = SplitRect(12, 8, 2, 1, 4, 3);
    var thick = SplitRect(12, 8, 1, 6, 6, 11);
    Region[] kept = Operators.SelectNeck(new[] { thin, thick }, 3, 5, "chessboard");
    if (kept.Length != 1 || kept[0].Columns[0] != 6)
        throw new InvalidOperationException("select_neck 應只留下較厚的物件");
    if (Operators.SelectNeck(new[] { thin, thick }, 5, 3, "chessboard").Length != 1)
        throw new InvalidOperationException("select_neck 寫反的上下限應自動對調");
    Operators.ThicknessMax(new[] { point, square }, "chessboard", out int[] bothRows, out _, out double[] bothDist);
    if (bothRows.Length != 2 || bothDist[0] != 1 || bothDist[1] != 3)
        throw new InvalidOperationException("多個物件應各自計算厚度");
    try
    {
        Operators.ThicknessImage(empty, "chessboard");
        throw new InvalidOperationException("空區域厚度應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.ThicknessMax(square, "diagonal", out _, out _, out _);
        throw new InvalidOperationException("無效 Metric 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.BandThickness(square, double.NaN, 2, "chessboard");
        throw new InvalidOperationException("非有限上下限應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
}

static void CompareRegionOverlap()
{
    var wide = SplitRect(80, 60, 10, 10, 19, 19);
    var shift = SplitRect(80, 60, 10, 15, 19, 24);
    var small = SplitRect(80, 60, 40, 40, 44, 44);
    var big = SplitRect(80, 60, 38, 38, 48, 48);
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var point = new Region(8, 8, new[] { 2 }, new[] { 2 }, new[] { 1 });
    var line = new Region(8, 8, new[] { 3 }, new[] { 1 }, new[] { 5 });
    var other = SplitRect(8, 8, 0, 0, 1, 1);
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedInter = Operators.AreaIntersection(new[] { wide, small }, new[] { shift, big });
    double[] managedUnion = Operators.AreaUnion(new[] { wide, small }, new[] { shift, big });
    double[] managedOnly = Operators.AreaDifference(new[] { wide, small }, new[] { shift, big });
    double[] managedIou = Operators.RegionIou(new[] { wide, small }, new[] { shift, big });
    double[] managedCover = Operators.RegionCover(new[] { wide, small }, new[] { shift, big });
    double[] managedInside = Operators.RegionInside(new[] { wide, small }, new[] { shift, big });
    Region[] managedKept = Operators.SelectCover(new[] { wide, small }, new[] { shift, big }, 0.9, 1);
    Region[] managedXor = Operators.SymDifference(new[] { wide, small }, new[] { shift, big });
    NativeCore.UseNative = true;
    double[] nativeInter = Operators.AreaIntersection(new[] { wide, small }, new[] { shift, big });
    double[] nativeUnion = Operators.AreaUnion(new[] { wide, small }, new[] { shift, big });
    double[] nativeOnly = Operators.AreaDifference(new[] { wide, small }, new[] { shift, big });
    double[] nativeIou = Operators.RegionIou(new[] { wide, small }, new[] { shift, big });
    double[] nativeCover = Operators.RegionCover(new[] { wide, small }, new[] { shift, big });
    double[] nativeInside = Operators.RegionInside(new[] { wide, small }, new[] { shift, big });
    Region[] nativeKept = Operators.SelectCover(new[] { wide, small }, new[] { shift, big }, 0.9, 1);
    Region[] nativeXor = Operators.SymDifference(new[] { wide, small }, new[] { shift, big });
    NativeCore.UseNative = previous;
    if (!managedInter.SequenceEqual(nativeInter) || !managedUnion.SequenceEqual(nativeUnion) || !managedOnly.SequenceEqual(nativeOnly))
        throw new InvalidOperationException("重疊面積和後備不同");
    if (!managedIou.SequenceEqual(nativeIou) || !managedCover.SequenceEqual(nativeCover) || !managedInside.SequenceEqual(nativeInside))
        throw new InvalidOperationException("重疊比例和後備不同");
    if (managedKept.Length != nativeKept.Length || managedXor.Length != nativeXor.Length)
        throw new InvalidOperationException("覆蓋篩選或對稱差數量和後備不同");
    SameRegion(managedKept[0], nativeKept[0], "覆蓋篩選後備");
    SameRegion(managedXor[0], nativeXor[0], "對稱差後備");
    SameRegion(managedXor[1], nativeXor[1], "第二對對稱差後備");
    if (nativeInter[0] != 50 || nativeInter[1] != 25)
        throw new InvalidOperationException("重疊面積和 Python 不同");
    if (nativeUnion[0] != 150 || nativeUnion[1] != 121)
        throw new InvalidOperationException("聯集面積和 Python 不同");
    if (nativeOnly[0] != 50 || nativeOnly[1] != 0)
        throw new InvalidOperationException("差集面積和 Python 不同");
    if (Math.Abs(nativeIou[0] - (1.0 / 3.0)) > 1e-12 || Math.Abs(nativeIou[1] - (25.0 / 121.0)) > 1e-12)
        throw new InvalidOperationException("重疊比例和 Python 不同");
    if (Math.Abs(nativeCover[0] - 0.5) > 1e-12 || nativeCover[1] != 1)
        throw new InvalidOperationException("覆蓋比例和 Python 不同");
    if (nativeInside[0] != 0 || nativeInside[1] != 1)
        throw new InvalidOperationException("包含判斷和 Python 不同");
    if (nativeKept.Length != 1 || nativeKept[0].Area != 25)
        throw new InvalidOperationException("select_cover 應只留下被蓋住的物件");
    if (Operators.SelectCover(new[] { wide, small }, new[] { shift, big }, 1, 0.9).Length != 1)
        throw new InvalidOperationException("select_cover 寫反的上下限應自動對調");
    if (Operators.SelectCover(new[] { wide, small }, new[] { shift, big }, 0.4, 0.6).Length != 1)
        throw new InvalidOperationException("select_cover 應留下覆蓋一半的物件");
    if (nativeXor.Length != 2 || nativeXor[0].Area != 100 || nativeXor[1].Area != 96)
        throw new InvalidOperationException("對稱差面積和 Python 不同");
    double[] broadcast = Operators.RegionCover(new[] { SplitRect(80, 60, 2, 2, 4, 4), SplitRect(80, 60, 30, 30, 32, 32) }, SplitRect(80, 60, 0, 0, 20, 20));
    if (broadcast.Length != 2 || broadcast[0] != 1 || broadcast[1] != 0)
        throw new InvalidOperationException("第二組只有一個物件時應配對每一個");
    if (Operators.AreaIntersection(wide, wide)[0] != 100 || Operators.RegionIou(wide, wide)[0] != 1)
        throw new InvalidOperationException("相同區域應完全重疊");
    if (Operators.SymDifference(wide, wide).Length != 0)
        throw new InvalidOperationException("相同區域的對稱差應是空的");
    if (Operators.AreaIntersection(point, point)[0] != 1 || Operators.AreaUnion(line, line)[0] != 5)
        throw new InvalidOperationException("單點或細線的面積不對");
    if (Operators.AreaIntersection(point, other)[0] != 0 || Operators.RegionIou(point, other)[0] != 0)
        throw new InvalidOperationException("沒碰到的物件重疊應是 0");
    try
    {
        Operators.AreaIntersection(new[] { wide, small }, new[] { shift, big, wide });
        throw new InvalidOperationException("物件數不同應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.AreaIntersection(empty, wide);
        throw new InvalidOperationException("空區域應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.AreaIntersection(wide, SplitRect(8, 8, 1, 1, 2, 2));
        throw new InvalidOperationException("尺寸不同應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectCover(wide, new[] { shift, big }, 0.9, 1);
        throw new InvalidOperationException("第一組只有一個物件時不應拿來篩選多個對照");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectCover(new[] { wide, small }, new[] { shift, big }, double.NaN, 1);
        throw new InvalidOperationException("非有限上下限應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
}

static void CompareRegionDistance()
{
    var gapA = SplitRect(80, 60, 10, 10, 19, 19);
    var gapB = SplitRect(80, 60, 10, 30, 19, 39);
    var touchA = SplitRect(80, 60, 40, 10, 44, 14);
    var touchB = SplitRect(80, 60, 40, 15, 44, 19);
    var overA = SplitRect(80, 60, 50, 40, 54, 49);
    var overB = SplitRect(80, 60, 50, 45, 54, 54);
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var pointA = new Region(8, 8, new[] { 1 }, new[] { 1 }, new[] { 1 });
    var pointB = new Region(8, 8, new[] { 4 }, new[] { 5 }, new[] { 1 });
    Region[] parts = { gapA, touchA, overA };
    Region[] other = { gapB, touchB, overB };
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedMin = Operators.DistanceObjects(parts, other, "chessboard");
    double[] managedFar = Operators.DistanceObjectsFar(parts, other, "chessboard");
    Operators.NearestObjectPoint(parts, other, "chessboard", out int[] managedNearR1, out int[] managedNearC1, out int[] managedNearR2, out int[] managedNearC2, out double[] managedNearD);
    Operators.FarthestObjectPoint(parts, other, "chessboard", out int[] managedFarR1, out int[] managedFarC1, out _, out _, out double[] managedFarD);
    Operators.CentroidOffset(parts, other, "chessboard", out double[] managedOffR, out double[] managedOffC);
    double[] managedCenter = Operators.CentroidDistance(parts, other, "chessboard");
    Region[] managedEdge = Operators.FacingRegion(parts, other, "chessboard");
    double[] managedEuclid = Operators.DistanceObjects(pointA, pointB, "euclidean");
    NativeCore.UseNative = true;
    double[] nativeMin = Operators.DistanceObjects(parts, other, "chessboard");
    double[] nativeFar = Operators.DistanceObjectsFar(parts, other, "chessboard");
    Operators.NearestObjectPoint(parts, other, "chessboard", out int[] nearR1, out int[] nearC1, out int[] nearR2, out int[] nearC2, out double[] nearD);
    Operators.FarthestObjectPoint(parts, other, "chessboard", out int[] farR1, out int[] farC1, out _, out _, out double[] farD);
    Operators.CentroidOffset(parts, other, "chessboard", out double[] offR, out double[] offC);
    double[] nativeCenter = Operators.CentroidDistance(parts, other, "chessboard");
    Region[] nativeEdge = Operators.FacingRegion(parts, other, "chessboard");
    double[] nativeEuclid = Operators.DistanceObjects(pointA, pointB, "euclidean");
    NativeCore.UseNative = previous;
    if (!managedMin.SequenceEqual(nativeMin) || !managedFar.SequenceEqual(nativeFar) || !managedNearD.SequenceEqual(nearD) || !managedFarD.SequenceEqual(farD))
        throw new InvalidOperationException("物件距離和後備不同");
    if (!managedNearR1.SequenceEqual(nearR1) || !managedNearC1.SequenceEqual(nearC1) || !managedNearR2.SequenceEqual(nearR2) || !managedNearC2.SequenceEqual(nearC2))
        throw new InvalidOperationException("最近點和後備不同");
    if (!managedFarR1.SequenceEqual(farR1) || !managedFarC1.SequenceEqual(farC1) || !managedOffR.SequenceEqual(offR) || !managedOffC.SequenceEqual(offC) || !managedCenter.SequenceEqual(nativeCenter))
        throw new InvalidOperationException("最遠點或中心和後備不同");
    if (Math.Abs(managedEuclid[0] - nativeEuclid[0]) > 1e-6)
        throw new InvalidOperationException("歐氏物件距離和後備不同");
    SameRegion(managedEdge[0], nativeEdge[0], "朝向邊後備");
    if (nativeMin[0] != 11 || nativeMin[1] != 1 || nativeMin[2] != 0)
        throw new InvalidOperationException("最近距離和 Python 不同");
    if (nativeFar[0] != 20 || nativeFar[1] != 5 || nativeFar[2] != 5)
        throw new InvalidOperationException("最遠距離和 Python 不同");
    if (nearR1[0] != 10 || nearC1[0] != 19 || nearR2[0] != 10 || nearC2[0] != 30 || nearD[0] != 11)
        throw new InvalidOperationException("最近點和 Python 不同");
    if (nearR1[1] != 40 || nearC1[1] != 14 || nearD[1] != 1 || nearR1[2] != 50 || nearC1[2] != 45 || nearD[2] != 0)
        throw new InvalidOperationException("相鄰或重疊的最近點和 Python 不同");
    if (farR1[0] != 10 || farC1[0] != 10 || farD[0] != 20)
        throw new InvalidOperationException("最遠點和 Python 不同");
    if (Math.Abs(offR[0]) > 1e-12 || Math.Abs(offC[0] - 20) > 1e-12 || Math.Abs(offC[1] - 5) > 1e-12)
        throw new InvalidOperationException("中心位移和 Python 不同");
    if (Math.Abs(nativeCenter[0] - 20) > 1e-12 || Math.Abs(nativeCenter[1] - 5) > 1e-12)
        throw new InvalidOperationException("中心距離和 Python 不同");
    if (nativeEdge[0].Area != 10 || nativeEdge[0].Columns[0] != 19)
        throw new InvalidOperationException("朝向邊和 Python 不同");
    if (Operators.SelectObjectDistance(parts, other, 11, 11, "chessboard").Length != 1)
        throw new InvalidOperationException("select_object_distance 應只留下距離 11 的物件");
    if (Operators.SelectObjectDistance(parts, other, 20, 11, "chessboard").Length != 1)
        throw new InvalidOperationException("select_object_distance 寫反的上下限應自動對調");
    if (Operators.SelectObjectDistance(parts, other, 1, 1, "chessboard").Length != 1 || Operators.SelectObjectDistance(parts, other, 0, 0, "chessboard").Length != 1)
        throw new InvalidOperationException("select_object_distance 應留下相鄰或重疊的物件");
    if (Math.Abs(Operators.DistanceObjects(gapA, gapB, "euclidean")[0] - 11) > 1e-6)
        throw new InvalidOperationException("水平間隔的歐氏距離應是 11");
    if (Math.Abs(nativeEuclid[0] - 4.996899604797363) > 1e-5)
        throw new InvalidOperationException("斜向單點的歐氏距離和 OpenCV 5 不同");
    if (Operators.DistanceObjects(pointA, pointA, "chessboard")[0] != 0)
        throw new InvalidOperationException("同一個單點距離應是 0");
    try
    {
        Operators.DistanceObjects(parts, new[] { gapB, touchB }, "chessboard");
        throw new InvalidOperationException("物件數不同應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.DistanceObjects(empty, gapB, "chessboard");
        throw new InvalidOperationException("空區域應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.DistanceObjects(gapA, gapB, "diagonal");
        throw new InvalidOperationException("無效 Metric 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectObjectDistance(gapA, new[] { gapB, touchB }, 0, 20, "chessboard");
        throw new InvalidOperationException("第一組只有一個物件時不應拿來篩選多個對照");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionSide()
{
    var refer = SplitRect(80, 60, 30, 30, 39, 39);
    var right = SplitRect(80, 60, 30, 50, 39, 59);
    var left = SplitRect(80, 60, 30, 22, 39, 26);
    var below = SplitRect(80, 60, 48, 30, 52, 39);
    var above = SplitRect(80, 60, 14, 30, 18, 39);
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var touchA = SplitRect(20, 20, 5, 2, 8, 5);
    var touchB = SplitRect(20, 20, 5, 6, 8, 9);
    var pointA = new Region(8, 8, new[] { 1 }, new[] { 1 }, new[] { 1 });
    var pointB = new Region(8, 8, new[] { 4 }, new[] { 5 }, new[] { 1 });
    var tieLeft = SplitRect(80, 60, 30, 20, 39, 24);
    var tieRight = SplitRect(80, 60, 30, 50, 39, 54);
    var tieRef = SplitRect(80, 60, 30, 35, 39, 39);
    Region[] parts = { right, left, below, above };
    Region[] ties = { tieLeft, tieRight };
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedAngle = Operators.RegionAngle(parts, refer);
    Region[] managedRight = Operators.SelectSide(parts, refer, "right");
    Region[] managedNear = Operators.SortDistance(parts, refer, "near", "city-block");
    Region[] managedFar = Operators.SortDistance(parts, refer, "far", "city-block");
    Region[] managedClosest = Operators.NearestOne(parts, refer, "city-block");
    Region[] managedFarthest = Operators.FarthestOne(parts, refer, "city-block");
    double[] managedGap = Operators.GapArea(parts, refer, "city-block");
    double[] managedWide = Operators.GapWidth(parts, refer, "city-block");
    Region[] managedSpace = Operators.GapRegion(right, refer, "city-block");
    double[] managedEuclid = Operators.GapWidth(pointA, pointB, "euclidean");
    NativeCore.UseNative = true;
    double[] nativeAngle = Operators.RegionAngle(parts, refer);
    Region[] nativeRight = Operators.SelectSide(parts, refer, "right");
    Region[] nativeNear = Operators.SortDistance(parts, refer, "near", "city-block");
    Region[] nativeFar = Operators.SortDistance(parts, refer, "far", "city-block");
    Region[] nativeClosest = Operators.NearestOne(parts, refer, "city-block");
    Region[] nativeFarthest = Operators.FarthestOne(parts, refer, "city-block");
    double[] nativeGap = Operators.GapArea(parts, refer, "city-block");
    double[] nativeWide = Operators.GapWidth(parts, refer, "city-block");
    Region[] nativeSpace = Operators.GapRegion(right, refer, "city-block");
    double[] nativeEuclid = Operators.GapWidth(pointA, pointB, "euclidean");
    NativeCore.UseNative = previous;
    if (!managedAngle.SequenceEqual(nativeAngle) || !managedGap.SequenceEqual(nativeGap) || !managedWide.SequenceEqual(nativeWide))
        throw new InvalidOperationException("方位角或空隙和後備不同");
    if (Math.Abs(managedEuclid[0] - nativeEuclid[0]) > 1e-6)
        throw new InvalidOperationException("歐氏空隙寬度和後備不同");
    SameObjects(managedRight, nativeRight, "右側後備");
    SameObjects(managedNear, nativeNear, "近距排序後備");
    SameObjects(managedFar, nativeFar, "遠距排序後備");
    SameObjects(managedClosest, nativeClosest, "最近物件後備");
    SameObjects(managedFarthest, nativeFarthest, "最遠物件後備");
    SameRegion(managedSpace[0], nativeSpace[0], "空隙後備");
    if (nativeAngle[0] != 0 || nativeAngle[1] != 180 || nativeAngle[2] != 90 || nativeAngle[3] != 270)
        throw new InvalidOperationException("方位角和 Python 不同");
    if (Operators.SelectSide(parts, refer, "right").Length != 1 || Operators.SelectSide(parts, refer, "left").Length != 1
        || Operators.SelectSide(parts, refer, "below").Length != 1 || Operators.SelectSide(parts, refer, "above").Length != 1)
        throw new InvalidOperationException("側邊篩選和 Python 不同");
    var nearCenter = Operators.AreaCenterOf(nativeNear)[0];
    var farCenter = Operators.AreaCenterOf(nativeFar)[0];
    var closeCenter = Operators.AreaCenterOf(nativeClosest)[0];
    var farMost = Operators.AreaCenterOf(nativeFarthest)[0];
    if (Math.Abs(nearCenter.Row - 34.5) > 1e-9 || Math.Abs(nearCenter.Column - 24) > 1e-9)
        throw new InvalidOperationException("由近到遠的第一個物件和 Python 不同");
    if (Math.Abs(farCenter.Row - 16) > 1e-9 || Math.Abs(farCenter.Column - 34.5) > 1e-9)
        throw new InvalidOperationException("由遠到近的第一個物件和 Python 不同");
    if (nativeClosest[0].Area != 50 || Math.Abs(closeCenter.Row - 34.5) > 1e-9 || Math.Abs(closeCenter.Column - 24) > 1e-9)
        throw new InvalidOperationException("最近物件和 Python 不同");
    if (nativeFarthest[0].Area != 50 || Math.Abs(farMost.Row - 16) > 1e-9 || Math.Abs(farMost.Column - 34.5) > 1e-9)
        throw new InvalidOperationException("最遠物件和 Python 不同");
    if (nativeGap[0] != 100 || nativeGap[1] != 30 || nativeGap[2] != 80 || nativeGap[3] != 110)
        throw new InvalidOperationException("空隙面積和 Python 不同");
    if (nativeWide[0] != 10 || nativeWide[1] != 3 || nativeWide[2] != 8 || nativeWide[3] != 11)
        throw new InvalidOperationException("空隙寬度和 Python 不同");
    if (nativeSpace[0].Area != 100 || nativeSpace[0].Columns[0] != 40)
        throw new InvalidOperationException("空隙區域和 Python 不同");
    if (Operators.RegionAngle(refer, refer)[0] != 0)
        throw new InvalidOperationException("中心重合的方位角應是 0");
    if (Operators.SelectSide(above, refer, "right").Length != 0)
        throw new InvalidOperationException("中心對齊的不應算在右側");
    if (Operators.GapArea(touchA, touchB, "city-block")[0] != 0 || Operators.GapWidth(touchA, touchB, "city-block")[0] != 0
        || Operators.GapRegion(touchA, touchB, "city-block").Length != 0)
        throw new InvalidOperationException("相鄰物件不應留下空隙");
    if (Operators.GapArea(touchA, touchA, "city-block")[0] != 0 || Operators.GapWidth(refer, refer, "city-block")[0] != 0)
        throw new InvalidOperationException("重疊物件的空隙應是 0");
    if (Math.Abs(nativeEuclid[0] - 3.996899604797363) > 1e-5)
        throw new InvalidOperationException("斜向單點的歐氏空隙寬度和 OpenCV 5 不同");
    if (Operators.GapArea(pointA, pointB, "chessboard")[0] != 6 || Operators.GapWidth(pointA, pointB, "chessboard")[0] != 3)
        throw new InvalidOperationException("斜向單點的棋盤空隙和 Python 不同");
    var tied = Operators.SortDistance(ties, tieRef, "near", "city-block");
    if (tied.Length != 2 || tied[0].Columns[0] != 20)
        throw new InvalidOperationException("距離一樣時應維持原來的順序");
    if (Operators.NearestOne(ties, tieRef, "city-block")[0].Columns[0] != 20 || Operators.FarthestOne(ties, tieRef, "city-block")[0].Columns[0] != 20)
        throw new InvalidOperationException("一樣近或一樣遠時應留原來排前面的物件");
    try
    {
        Operators.RegionAngle(parts, new[] { refer, right });
        throw new InvalidOperationException("物件數不同應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.RegionAngle(empty, refer);
        throw new InvalidOperationException("空區域應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectSide(parts, refer, "beside");
        throw new InvalidOperationException("無效 Side 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SortDistance(parts, refer, "middle", "city-block");
        throw new InvalidOperationException("無效 Order 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GapArea(right, refer, "diagonal");
        throw new InvalidOperationException("無效 Metric 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectSide(refer, parts, "right");
        throw new InvalidOperationException("第一組只有一個物件時不應拿來篩選多個對照");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionPartition()
{
    var left = SplitRect(80, 60, 10, 10, 19, 19);
    var right = SplitRect(80, 60, 10, 30, 19, 39);
    var strip = SplitRect(80, 60, 0, 20, 59, 29);
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var sameA = SplitRect(20, 10, 0, 0, 9, 9);
    var sameB = SplitRect(20, 10, 0, 0, 9, 9);
    var dotA = new Region(80, 60, new[] { 40 }, new[] { 10 }, new[] { 1 });
    var dotB = new Region(80, 60, new[] { 40 }, new[] { 12 }, new[] { 1 });
    var single = SplitRect(8, 6, 1, 1, 2, 2);
    Region[] parts = { left, right };
    Region[] overlap = { sameA, sameB };
    Region[] dots = { dotA, dotB };
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    Region[] managedGrown = Operators.PartitionNearest(parts, "city-block");
    double[] managedArea = Operators.PartitionArea(parts, "city-block");
    ImageBuffer managedLabel = Operators.PartitionLabel(parts, "city-block");
    double[] managedOwn = Operators.OwnerIndex(parts, new[] { 14.0, 14.0 }, new[] { 24.0, 25.0 }, "city-block");
    Region[] managedBorder = Operators.PartitionBorder(parts, "city-block");
    Region[] managedBig = Operators.SelectTerritory(parts, "large", "city-block");
    Region[] managedSmall = Operators.SelectTerritory(parts, "small", "city-block");
    Region[] managedInside = Operators.PartitionDomain(parts, strip, "city-block");
    Region[] managedTies = Operators.TieRegion(dots, "city-block");
    NativeCore.UseNative = true;
    Region[] nativeGrown = Operators.PartitionNearest(parts, "city-block");
    double[] nativeArea = Operators.PartitionArea(parts, "city-block");
    ImageBuffer nativeLabel = Operators.PartitionLabel(parts, "city-block");
    double[] nativeOwn = Operators.OwnerIndex(parts, new[] { 14.0, 14.0 }, new[] { 24.0, 25.0 }, "city-block");
    Region[] nativeBorder = Operators.PartitionBorder(parts, "city-block");
    Region[] nativeBig = Operators.SelectTerritory(parts, "large", "city-block");
    Region[] nativeSmall = Operators.SelectTerritory(parts, "small", "city-block");
    Region[] nativeInside = Operators.PartitionDomain(parts, strip, "city-block");
    Region[] nativeTies = Operators.TieRegion(dots, "city-block");
    NativeCore.UseNative = previous;
    SameObjects(managedGrown, nativeGrown, "地盤後備");
    SameObjects(managedBorder, nativeBorder, "地盤交界後備");
    SameObjects(managedBig, nativeBig, "最大地盤後備");
    SameObjects(managedSmall, nativeSmall, "最小地盤後備");
    SameObjects(managedInside, nativeInside, "範圍地盤後備");
    SameObjects(managedTies, nativeTies, "平手後備");
    if (!managedArea.SequenceEqual(nativeArea) || !managedOwn.SequenceEqual(nativeOwn) || !managedLabel.Pixels.SequenceEqual(nativeLabel.Pixels))
        throw new InvalidOperationException("地盤面積、歸屬或標籤和後備不同");
    if (nativeGrown.Length != 2 || nativeBorder.Length != 2 || nativeInside.Length != 2 || nativeTies.Length != 1)
        throw new InvalidOperationException("地盤物件數和 Python 不同");
    if (nativeArea[0] != 1500 || nativeArea[1] != 3300 || nativeGrown[0].Area != 1500 || nativeGrown[1].Area != 3300)
        throw new InvalidOperationException("地盤面積和 Python 不同");
    var grownCenter = Operators.AreaCenterOf(nativeGrown);
    if (Math.Abs(grownCenter[0].Row - 29.5) > 1e-9 || Math.Abs(grownCenter[0].Column - 12) > 1e-9 || Math.Abs(grownCenter[1].Column - 52) > 1e-9)
        throw new InvalidOperationException("地盤中心和 Python 不同");
    if (nativeOwn[0] != 1 || nativeOwn[1] != 2)
        throw new InvalidOperationException("空隙歸屬和 Python 不同");
    if (Operators.OwnerIndex(parts, new[] { 0.0, 59.0 }, new[] { 0.0, 79.0 }, "city-block")[0] != 1
        || Operators.OwnerIndex(parts, new[] { 0.0, 59.0 }, new[] { 0.0, 79.0 }, "city-block")[1] != 2)
        throw new InvalidOperationException("角落歸屬和 Python 不同");
    if (nativeBorder[0].Area != 60 || nativeBorder[1].Area != 60)
        throw new InvalidOperationException("地盤交界和 Python 不同");
    var borderCenter = Operators.AreaCenterOf(nativeBorder);
    if (Math.Abs(borderCenter[0].Column - 24) > 1e-9 || Math.Abs(borderCenter[1].Column - 25) > 1e-9)
        throw new InvalidOperationException("地盤交界位置和 Python 不同");
    if (nativeBig[0].Area != 3300 || nativeSmall[0].Area != 1500)
        throw new InvalidOperationException("最大或最小地盤和 Python 不同");
    if (nativeInside[0].Area != 300 || nativeInside[1].Area != 300)
        throw new InvalidOperationException("範圍地盤和 Python 不同");
    if (nativeLabel.Pixels[14 * 80 + 24] != 1 || nativeLabel.Pixels[14 * 80 + 25] != 2)
        throw new InvalidOperationException("地盤標籤和 Python 不同");
    if (nativeTies[0].Area != 60 || nativeTies[0].Columns[0] != 11)
        throw new InvalidOperationException("平手像素和 Python 不同");
    double[] overlapArea = Operators.PartitionArea(overlap, "city-block");
    if (overlapArea[0] != 200 || overlapArea[1] != 0 || Operators.PartitionNearest(overlap, "city-block").Length != 1)
        throw new InvalidOperationException("重疊物件應把地盤都給前面的物件");
    if (Operators.PartitionArea(single, "chessboard")[0] != 48 || Operators.PartitionBorder(single, "chessboard").Length != 0
        || Operators.TieRegion(single, "chessboard").Length != 0)
        throw new InvalidOperationException("單一物件應分到整張影像，而且沒有交界或平手");
    if (Operators.OwnerIndex(single, new[] { 1.5 }, new[] { 1.5 }, "chessboard")[0] != 1)
        throw new InvalidOperationException("座標應先四捨五入再查歸屬");
    var euclidA = new Region(8, 8, new[] { 1 }, new[] { 1 }, new[] { 1 });
    var euclidB = new Region(8, 8, new[] { 4 }, new[] { 5 }, new[] { 1 });
    double[] euclidArea = Operators.PartitionArea(new[] { euclidA, euclidB }, "euclidean");
    if (euclidArea[0] != 22 || euclidArea[1] != 42)
        throw new InvalidOperationException("斜向單點的歐氏地盤和 OpenCV 5 不同");
    try
    {
        Operators.PartitionNearest(empty, "city-block");
        throw new InvalidOperationException("空區域應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.PartitionNearest(parts, "diagonal");
        throw new InvalidOperationException("無效 Metric 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectTerritory(parts, "middle", "city-block");
        throw new InvalidOperationException("無效 Which 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.OwnerIndex(parts, new[] { 60.0 }, new[] { 0.0 }, "city-block");
        throw new InvalidOperationException("越界的點應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.OwnerIndex(parts, new[] { 14.0 }, new[] { 24.0, 25.0 }, "city-block");
        throw new InvalidOperationException("列和行長度不同應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.PartitionDomain(parts, empty, "city-block");
        throw new InvalidOperationException("空範圍應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        var many = new Region[256];
        for (int i = 0; i < many.Length; i++)
            many[i] = new Region(16, 16, new[] { i / 16 }, new[] { i % 16 }, new[] { 1 });
        Operators.PartitionLabel(many, "chessboard");
        throw new InvalidOperationException("超過 255 個物件不應編成標籤");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionDefect()
{
    var notched = SplitRect(80, 60, 10, 10, 39, 39);
    notched = Operators.Difference(notched, SplitRect(80, 60, 20, 30, 29, 39));
    var plain = SplitRect(80, 60, 45, 45, 54, 54);
    var corner = Operators.Difference(SplitRect(80, 60, 10, 50, 29, 69), SplitRect(80, 60, 10, 65, 14, 69));
    Region[] parts = { notched, plain, corner };
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var point = new Region(8, 8, new[] { 3 }, new[] { 3 }, new[] { 1 });
    var line = new Region(10, 10, new[] { 4 }, new[] { 1 }, new[] { 8 });
    var diag = new Region(8, 8, new[] { 1, 3 }, new[] { 1, 3 }, new[] { 1, 1 });
    var hole = Operators.Difference(SplitRect(16, 16, 2, 2, 13, 13), SplitRect(16, 16, 6, 6, 9, 9));
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    Region[] managedBites = Operators.RegionDefects(parts, 1, "city-block");
    double[] managedCount = Operators.DefectCount(parts, 1, "city-block");
    double[] managedArea = Operators.DefectArea(parts, 1, "city-block");
    double[] managedDepth = Operators.DefectDepth(parts, 1, "city-block");
    Operators.DefectPoint(parts, 1, "city-block", out double[] managedRows, out double[] managedCols, out double[] managedPointDepth);
    Region[] managedSelect = Operators.SelectDefect(parts, 2, "city-block");
    Region[] managedDeep = Operators.DeepestDefect(parts, "city-block");
    Region[] managedFill = Operators.FillDefects(parts, 1, "city-block");
    NativeCore.UseNative = true;
    Region[] nativeBites = Operators.RegionDefects(parts, 1, "city-block");
    double[] nativeCount = Operators.DefectCount(parts, 1, "city-block");
    double[] nativeArea = Operators.DefectArea(parts, 1, "city-block");
    double[] nativeDepth = Operators.DefectDepth(parts, 1, "city-block");
    Operators.DefectPoint(parts, 1, "city-block", out double[] nativeRows, out double[] nativeCols, out double[] nativePointDepth);
    Region[] nativeSelect = Operators.SelectDefect(parts, 2, "city-block");
    Region[] nativeDeep = Operators.DeepestDefect(parts, "city-block");
    Region[] nativeFill = Operators.FillDefects(parts, 1, "city-block");
    NativeCore.UseNative = previous;
    SameObjects(managedBites, nativeBites, "缺口後備");
    SameObjects(managedSelect, nativeSelect, "缺口篩選後備");
    SameObjects(managedDeep, nativeDeep, "最深缺口後備");
    SameObjects(managedFill, nativeFill, "補缺口後備");
    if (!managedCount.SequenceEqual(nativeCount) || !managedArea.SequenceEqual(nativeArea) || !managedDepth.SequenceEqual(nativeDepth)
        || !managedRows.SequenceEqual(nativeRows) || !managedCols.SequenceEqual(nativeCols) || !managedPointDepth.SequenceEqual(nativePointDepth))
        throw new InvalidOperationException("缺口計數、面積、深度或最深點和後備不同");
    if (nativeBites.Length != 2 || nativeCount[0] != 1 || nativeCount[1] != 0 || nativeCount[2] != 1)
        throw new InvalidOperationException("缺口個數和 Python 不同");
    if (nativeArea[0] != 100 || nativeArea[1] != 10 || nativeBites[0].Area != 100 || nativeBites[1].Area != 10)
        throw new InvalidOperationException("缺口面積和 Python 不同");
    var biteCenter = Operators.AreaCenterOf(nativeBites);
    if (Math.Abs(biteCenter[0].Row - 24.5) > 1e-9 || Math.Abs(biteCenter[0].Column - 34.5) > 1e-9
        || Math.Abs(biteCenter[1].Row - 13) > 1e-9 || Math.Abs(biteCenter[1].Column - 66) > 1e-9)
        throw new InvalidOperationException("缺口中心和 Python 不同");
    if (Math.Abs(nativeDepth[0] - 10) > 1e-6 || Math.Abs(nativeDepth[1] - 4) > 1e-6)
        throw new InvalidOperationException("缺口深度和 Python 不同");
    if (nativeRows[0] != 20 || nativeCols[0] != 30 || nativeRows[1] != 14 || nativeCols[1] != 65)
        throw new InvalidOperationException("缺口最深點和 Python 不同");
    if (nativeSelect.Length != 2 || nativeSelect[0].Area != 800 || nativeSelect[1].Area != 375)
        throw new InvalidOperationException("有缺口的物件和 Python 不同");
    if (Operators.RegionDefects(parts, 6, "city-block").Length != 1 || Operators.RegionDefects(parts, 6, "city-block")[0].Area != 100)
        throw new InvalidOperationException("MinDepth 6 應只留下較深的缺口");
    if (nativeDeep.Length != 1 || nativeDeep[0].Area != 100)
        throw new InvalidOperationException("最深缺口和 Python 不同");
    if (nativeFill.Length != 3 || nativeFill[0].Area != 900 || nativeFill[1].Area != 100 || nativeFill[2].Area != 385)
        throw new InvalidOperationException("補缺口和 Python 不同");
    Region[] holeBites = Operators.RegionDefects(hole, 1, "city-block");
    Operators.DefectPoint(hole, 1, "city-block", out double[] holeRows, out double[] holeCols, out double[] holeDepths);
    if (holeBites.Length != 1 || holeBites[0].Area != 16 || Math.Abs(holeDepths[0] - 6) > 1e-6 || holeRows[0] != 7 || holeCols[0] != 7)
        throw new InvalidOperationException("孔洞缺口和 Python 不同");
    if (Operators.RegionDefects(point, 0, "chessboard").Length != 0 || Operators.DeepestDefect(point, "chessboard").Length != 0
        || Operators.RegionDefects(line, 0, "chessboard").Length != 0 || Operators.FillDefects(plain, 1, "city-block")[0].Area != 100)
        throw new InvalidOperationException("單點、細線或完整方塊不應留下缺口");
    Region[] diagBites = Operators.RegionDefects(diag, 0, "chessboard");
    if (diagBites.Length != 1 || diagBites[0].Area != 1 || diagBites[0].Rows[0] != 2 || diagBites[0].Columns[0] != 2)
        throw new InvalidOperationException("斜向兩點的凸包缺口和 OpenCV 5 不同");
    double[] euclidDepth = Operators.DefectDepth(notched, 1, "euclidean");
    Operators.DefectPoint(notched, 1, "euclidean", out double[] euclidRows, out double[] euclidCols, out _);
    if (euclidDepth.Length != 1 || Math.Abs(euclidDepth[0] - 10) > 1e-6 || euclidRows[0] != 20 || euclidCols[0] != 30)
        throw new InvalidOperationException("歐氏缺口深度和 OpenCV 5 不同");
    if (Operators.RegionDefects(notched, 10, "city-block").Length != 1 || Operators.RegionDefects(notched, 10.0001, "city-block").Length != 0)
        throw new InvalidOperationException("MinDepth 門檻和 Python 不同");
    if (Operators.DefectCount(plain, 1, "city-block")[0] != 0 || Operators.DefectArea(plain, 1, "city-block").Length != 0)
        throw new InvalidOperationException("沒有缺口時應回傳 0 或空 tuple");
    var two = Operators.Difference(SplitRect(40, 40, 5, 5, 34, 34), SplitRect(40, 40, 10, 30, 14, 34));
    two = Operators.Difference(two, SplitRect(40, 40, 20, 5, 27, 9));
    Region[] twoBites = Operators.RegionDefects(two, 1, "city-block");
    double[] twoArea = Operators.DefectArea(two, 1, "city-block");
    Operators.DefectPoint(two, 1, "city-block", out double[] twoRows, out double[] twoCols, out double[] twoDepths);
    if (twoBites.Length != 2 || twoArea[0] != 25 || twoArea[1] != 40 || twoDepths[0] != 5 || twoDepths[1] != 5
        || twoRows[0] != 10 || twoCols[0] != 30 || twoRows[1] != 20 || twoCols[1] != 9)
        throw new InvalidOperationException("兩個缺口的順序、面積或最深點和 OpenCV 5 不同");
    try
    {
        Operators.RegionDefects(empty, 1, "city-block");
        throw new InvalidOperationException("空區域應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.RegionDefects(parts, -1, "city-block");
        throw new InvalidOperationException("負的 MinDepth 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.RegionDefects(parts, 1, "diagonal");
        throw new InvalidOperationException("無效 Metric 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.RegionDefects(new Region[] { notched, empty }, 1, "city-block");
        throw new InvalidOperationException("空物件應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionNest()
{
    var frame = Operators.Difference(SplitRect(80, 60, 5, 5, 44, 44), SplitRect(80, 60, 15, 15, 34, 34));
    var middle = SplitRect(80, 60, 18, 18, 31, 31);
    var tiny = SplitRect(80, 60, 22, 22, 25, 25);
    var outside = SplitRect(80, 60, 50, 50, 54, 54);
    Region[] parts = { frame, middle, tiny, outside };
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var sameA = SplitRect(20, 10, 0, 0, 4, 4);
    var sameB = SplitRect(20, 10, 0, 0, 4, 4);
    Region[] same = { sameA, sameB };
    var ringA = Operators.Difference(SplitRect(20, 20, 2, 2, 12, 12), SplitRect(20, 20, 5, 5, 8, 8));
    var ringB = Operators.Difference(SplitRect(20, 20, 2, 2, 12, 12), SplitRect(20, 20, 5, 5, 8, 8));
    Region[] rings = { ringA, ringB };
    var box = SplitRect(16, 16, 2, 2, 10, 10);
    var point = new Region(16, 16, new[] { 5 }, new[] { 5 }, new[] { 1 });
    Region[] boxed = { box, point };
    var left = SplitRect(16, 16, 2, 2, 10, 3);
    var right = SplitRect(16, 16, 2, 8, 10, 9);
    var bottom = SplitRect(16, 16, 9, 2, 10, 9);
    var mouth = Operators.Union(new[] { left, right, bottom });
    Region[] cupped = { mouth, point };
    var holeRing = Operators.Difference(SplitRect(20, 20, 2, 2, 14, 14), SplitRect(20, 20, 4, 4, 12, 12));
    var blob = SplitRect(20, 20, 5, 5, 11, 11);
    Region[] nestedHole = { holeRing, blob };
    var line = new Region(16, 16, new[] { 4 }, new[] { 2 }, new[] { 8 });
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    Region[] managedInner = Operators.SelectInner(parts);
    Region[] managedOuter = Operators.SelectOuter(parts);
    Region[] managedHolder = Operators.SelectContainer(parts);
    Region[] managedLeaf = Operators.Innermost(parts);
    Region[] managedLevel = Operators.SelectDepth(parts, 1);
    double[] managedIndex = Operators.ContainerIndex(parts);
    double[] managedInside = Operators.InnerCount(parts);
    double[] managedDepth = Operators.NestingDepth(parts);
    NativeCore.UseNative = true;
    Region[] nativeInner = Operators.SelectInner(parts);
    Region[] nativeOuter = Operators.SelectOuter(parts);
    Region[] nativeHolder = Operators.SelectContainer(parts);
    Region[] nativeLeaf = Operators.Innermost(parts);
    Region[] nativeLevel = Operators.SelectDepth(parts, 1);
    double[] nativeIndex = Operators.ContainerIndex(parts);
    double[] nativeInside = Operators.InnerCount(parts);
    double[] nativeDepth = Operators.NestingDepth(parts);
    NativeCore.UseNative = previous;
    SameObjects(managedInner, nativeInner, "內層後備");
    SameObjects(managedOuter, nativeOuter, "外層後備");
    SameObjects(managedHolder, nativeHolder, "容器後備");
    SameObjects(managedLeaf, nativeLeaf, "最內層後備");
    SameObjects(managedLevel, nativeLevel, "層級後備");
    if (!managedIndex.SequenceEqual(nativeIndex) || !managedInside.SequenceEqual(nativeInside) || !managedDepth.SequenceEqual(nativeDepth))
        throw new InvalidOperationException("包住編號、內含數或層數和後備不同");
    if (nativeInner.Length != 2 || nativeInner[0].Area != 196 || nativeInner[1].Area != 16)
        throw new InvalidOperationException("被包住的物件和 Python 不同");
    if (nativeOuter.Length != 2 || nativeOuter[0].Area != 1200 || nativeOuter[1].Area != 25)
        throw new InvalidOperationException("沒有被包住的物件和 Python 不同");
    if (nativeHolder.Length != 2 || nativeHolder[0].Area != 1200 || nativeHolder[1].Area != 196)
        throw new InvalidOperationException("容器物件和 Python 不同");
    if (nativeLeaf.Length != 1 || nativeLeaf[0].Area != 16)
        throw new InvalidOperationException("最裡面的物件和 Python 不同");
    var leafCenter = Operators.AreaCenterOf(nativeLeaf);
    if (Math.Abs(leafCenter[0].Row - 23.5) > 1e-9 || Math.Abs(leafCenter[0].Column - 23.5) > 1e-9)
        throw new InvalidOperationException("最裡面物件的中心和 Python 不同");
    if (nativeLevel.Length != 1 || nativeLevel[0].Area != 196)
        throw new InvalidOperationException("第 1 層和 Python 不同");
    if (Operators.SelectDepth(parts, 2).Length != 1 || Operators.SelectDepth(parts, 0).Length != 2 || Operators.SelectDepth(parts, 3).Length != 0)
        throw new InvalidOperationException("層級篩選和 Python 不同");
    if (nativeIndex[0] != 0 || nativeIndex[1] != 1 || nativeIndex[2] != 2 || nativeIndex[3] != 0)
        throw new InvalidOperationException("包住編號和 Python 不同");
    if (nativeInside[0] != 2 || nativeInside[1] != 1 || nativeInside[2] != 0 || nativeInside[3] != 0)
        throw new InvalidOperationException("內含數和 Python 不同");
    if (nativeDepth[0] != 0 || nativeDepth[1] != 1 || nativeDepth[2] != 2 || nativeDepth[3] != 0)
        throw new InvalidOperationException("層數和 Python 不同");
    if (Operators.SelectInner(same).Length != 0 || Operators.ContainerIndex(same)[0] != 0 || Operators.ContainerIndex(same)[1] != 0)
        throw new InvalidOperationException("一樣大的兩塊不應互相包住");
    double[] ringIndex = Operators.ContainerIndex(rings);
    double[] ringDepth = Operators.NestingDepth(rings);
    if (Operators.SelectInner(rings).Length != 2 || ringIndex[0] != 2 || ringIndex[1] != 1 || ringDepth[0] != 1 || ringDepth[1] != 1)
        throw new InvalidOperationException("一樣大的兩個環應互相包住，因為孔洞填滿後實心比較大");
    if (Operators.ContainerIndex(boxed)[1] != 1 || Operators.NestingDepth(boxed)[1] != 1)
        throw new InvalidOperationException("方塊裡的單點應被包住");
    if (Operators.SelectInner(cupped).Length != 0 || Operators.ContainerIndex(cupped)[1] != 0)
        throw new InvalidOperationException("開口裡的點不應算被包住");
    if (Operators.ContainerIndex(nestedHole)[1] != 1 || Operators.InnerCount(nestedHole)[0] != 1)
        throw new InvalidOperationException("孔洞裡的物件應算被包住");
    if (Operators.SelectInner(box).Length != 0 || Operators.SelectOuter(box).Length != 1 || Operators.Innermost(box).Length != 0
        || Operators.ContainerIndex(box)[0] != 0 || Operators.InnerCount(line)[0] != 0 || Operators.NestingDepth(line)[0] != 0)
        throw new InvalidOperationException("單一物件或細線的包住結果不對");
    if (Operators.SelectDepth(parts, 0.4).Length != 2 || Operators.SelectDepth(parts, 1.5).Length != 1)
        throw new InvalidOperationException("Depth 四捨五入和 Python 不同");
    try
    {
        Operators.SelectInner(empty);
        throw new InvalidOperationException("空區域應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectInner(new Region[] { frame, empty });
        throw new InvalidOperationException("空物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectDepth(parts, -1);
        throw new InvalidOperationException("負的 Depth 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.NestingDepth(Array.Empty<Region>());
        throw new InvalidOperationException("空集合物件應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionBorder()
{
    var touchTop = SplitRect(80, 60, 0, 20, 9, 29);
    var touchLeft = SplitRect(80, 60, 20, 0, 29, 4);
    var center = SplitRect(80, 60, 25, 35, 34, 44);
    var nearRight = SplitRect(80, 60, 40, 70, 49, 77);
    Region[] parts = { touchTop, touchLeft, center, nearRight };
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var corner = SplitRect(30, 20, 0, 0, 3, 3);
    var pixel = new Region(1, 1, new[] { 0 }, new[] { 0 }, new[] { 1 });
    var thin = new Region(1, 5, new[] { 2 }, new[] { 0 }, new[] { 1 });
    var line = new Region(20, 10, new[] { 2 }, new[] { 4 }, new[] { 7 });
    var tieA = SplitRect(20, 20, 5, 5, 6, 6);
    var tieB = SplitRect(20, 20, 5, 13, 6, 14);
    Region[] ties = { tieA, tieB };
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    Region[] managedTouch = Operators.SelectBorder(parts, "touch");
    Region[] managedInner = Operators.SelectBorder(parts, "inner");
    Region[] managedTop = Operators.SelectBorderSide(parts, "top");
    Region[] managedMargin = Operators.SelectMargin(parts, 3);
    Region[] managedBand = Operators.SelectBorderRange(parts, 1, 10);
    Region[] managedFar = Operators.FarthestBorder(parts);
    double[] managedDistance = Operators.BorderDistance(parts);
    Operators.BorderGap(parts, out double[] managedGapTop, out double[] managedGapBottom, out double[] managedGapLeft, out double[] managedGapRight);
    Operators.BorderPoint(parts, out double[] managedRows, out double[] managedCols, out string[] managedSides);
    NativeCore.UseNative = true;
    Region[] nativeTouch = Operators.SelectBorder(parts, "touch");
    Region[] nativeInner = Operators.SelectBorder(parts, "inner");
    Region[] nativeTop = Operators.SelectBorderSide(parts, "top");
    Region[] nativeMargin = Operators.SelectMargin(parts, 3);
    Region[] nativeBand = Operators.SelectBorderRange(parts, 1, 10);
    Region[] nativeFar = Operators.FarthestBorder(parts);
    double[] nativeDistance = Operators.BorderDistance(parts);
    Operators.BorderGap(parts, out double[] nativeGapTop, out double[] nativeGapBottom, out double[] nativeGapLeft, out double[] nativeGapRight);
    Operators.BorderPoint(parts, out double[] nativeRows, out double[] nativeCols, out string[] nativeSides);
    NativeCore.UseNative = previous;
    SameObjects(managedTouch, nativeTouch, "碰邊後備");
    SameObjects(managedInner, nativeInner, "內緣後備");
    SameObjects(managedTop, nativeTop, "上邊後備");
    SameObjects(managedMargin, nativeMargin, "邊距後備");
    SameObjects(managedBand, nativeBand, "邊距範圍後備");
    SameObjects(managedFar, nativeFar, "最遠邊緣後備");
    if (!managedDistance.SequenceEqual(nativeDistance) || !managedGapTop.SequenceEqual(nativeGapTop) || !managedGapBottom.SequenceEqual(nativeGapBottom)
        || !managedGapLeft.SequenceEqual(nativeGapLeft) || !managedGapRight.SequenceEqual(nativeGapRight)
        || !managedRows.SequenceEqual(nativeRows) || !managedCols.SequenceEqual(nativeCols) || !managedSides.SequenceEqual(nativeSides))
        throw new InvalidOperationException("邊緣距離、空隙或最近點和後備不同");
    if (nativeTouch.Length != 2 || nativeTouch[0].Area != 100 || nativeTouch[1].Area != 50)
        throw new InvalidOperationException("碰到邊緣的物件和 Python 不同");
    if (nativeInner.Length != 2 || nativeInner[0].Area != 100 || nativeInner[1].Area != 80)
        throw new InvalidOperationException("完全在裡面的物件和 Python 不同");
    if (nativeTop.Length != 1 || nativeTop[0].Area != 100 || Operators.SelectBorderSide(parts, "right").Length != 0)
        throw new InvalidOperationException("某一邊的物件和 Python 不同");
    if (nativeMargin.Length != 1 || nativeMargin[0].Area != 100)
        throw new InvalidOperationException("邊距篩選和 Python 不同");
    if (nativeBand.Length != 1 || nativeBand[0].Area != 80 || Operators.SelectBorderRange(parts, 10, 1)[0].Area != 80)
        throw new InvalidOperationException("邊緣距離範圍和 Python 不同");
    if (nativeFar.Length != 1 || nativeFar[0].Area != 100)
        throw new InvalidOperationException("離邊緣最遠的物件和 Python 不同");
    var farCenter = Operators.AreaCenterOf(nativeFar);
    if (Math.Abs(farCenter[0].Row - 29.5) > 1e-9 || Math.Abs(farCenter[0].Column - 39.5) > 1e-9)
        throw new InvalidOperationException("最遠物件的中心和 Python 不同");
    if (nativeDistance[0] != 0 || nativeDistance[1] != 0 || nativeDistance[2] != 25 || nativeDistance[3] != 2)
        throw new InvalidOperationException("邊緣距離和 Python 不同");
    if (nativeGapTop[0] != 0 || nativeGapTop[1] != 20 || nativeGapTop[2] != 25 || nativeGapTop[3] != 40)
        throw new InvalidOperationException("上邊空隙和 Python 不同");
    if (nativeGapBottom[0] != 50 || nativeGapBottom[2] != 25 || nativeGapBottom[3] != 10)
        throw new InvalidOperationException("下邊空隙和 Python 不同");
    if (nativeGapLeft[1] != 0 || nativeGapLeft[2] != 35 || nativeGapRight[1] != 75 || nativeGapRight[3] != 2)
        throw new InvalidOperationException("左右空隙和 Python 不同");
    if (nativeRows[0] != 0 || nativeCols[0] != 20 || nativeSides[0] != "top"
        || nativeRows[1] != 20 || nativeCols[1] != 0 || nativeSides[1] != "left"
        || nativeRows[2] != 25 || nativeCols[2] != 35 || nativeSides[2] != "top"
        || nativeRows[3] != 40 || nativeCols[3] != 77 || nativeSides[3] != "right")
        throw new InvalidOperationException("最近邊緣點和 Python 不同");
    Operators.BorderPoint(corner, out double[] cornerRows, out double[] cornerCols, out string[] cornerSides);
    Operators.BorderGap(corner, out double[] cornerTop, out _, out double[] cornerLeft, out _);
    if (cornerRows[0] != 0 || cornerCols[0] != 0 || cornerSides[0] != "top" || cornerTop[0] != 0 || cornerLeft[0] != 0)
        throw new InvalidOperationException("左上角應優先算上邊");
    Operators.BorderPoint(pixel, out double[] pixelRows, out double[] pixelCols, out string[] pixelSides);
    if (Operators.BorderDistance(pixel)[0] != 0 || pixelRows[0] != 0 || pixelCols[0] != 0 || pixelSides[0] != "top")
        throw new InvalidOperationException("1x1 畫布的邊緣點不對");
    Operators.BorderPoint(thin, out _, out _, out string[] thinSides);
    Operators.BorderGap(thin, out double[] thinTop, out _, out double[] thinLeft, out double[] thinRight);
    if (thinSides[0] != "left" || thinTop[0] != 2 || thinLeft[0] != 0 || thinRight[0] != 0)
        throw new InvalidOperationException("寬度 1 的畫布應優先算左邊");
    Operators.BorderPoint(line, out double[] lineRows, out double[] lineCols, out string[] lineSides);
    if (Operators.BorderDistance(line)[0] != 2 || lineRows[0] != 2 || lineCols[0] != 4 || lineSides[0] != "top")
        throw new InvalidOperationException("細線的最近邊緣點和 Python 不同");
    if (Operators.SelectMargin(nearRight, 0).Length != 1 || Operators.SelectMargin(nearRight, 2).Length != 1 || Operators.SelectMargin(nearRight, 2.000001).Length != 1)
        throw new InvalidOperationException("Margin 門檻和 Python 不同");
    var tieCenter = Operators.AreaCenterOf(Operators.FarthestBorder(ties));
    if (Math.Abs(tieCenter[0].Row - 5.5) > 1e-9 || Math.Abs(tieCenter[0].Column - 5.5) > 1e-9)
        throw new InvalidOperationException("一樣遠時應留排前面的物件");
    if (Operators.SelectBorderSide(corner, "top").Length != 1 || Operators.SelectBorderSide(corner, "left").Length != 1)
        throw new InvalidOperationException("左上角應同時碰到上邊和左邊");
    try
    {
        Operators.SelectBorder(empty, "inner");
        throw new InvalidOperationException("空區域應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectBorder(new Region[] { center, empty }, "inner");
        throw new InvalidOperationException("空物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectBorder(parts, "edge");
        throw new InvalidOperationException("無效 Mode 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectBorderSide(parts, "up");
        throw new InvalidOperationException("無效 Side 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectMargin(parts, -1);
        throw new InvalidOperationException("負的 Margin 應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionNeighbor()
{
    var block = SplitRect(80, 60, 10, 10, 19, 19);
    var beside = SplitRect(80, 60, 10, 20, 19, 24);
    var below = SplitRect(80, 60, 20, 20, 24, 24);
    var far = SplitRect(80, 60, 40, 40, 44, 44);
    Region[] parts = { block, beside, below, far };
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var outside = new Region(40, 30, new[] { 2 }, new[] { 80 }, new[] { 3 });
    var pixelA = new Region(10, 10, new[] { 2 }, new[] { 2 }, new[] { 1 });
    var pixelB = new Region(10, 10, new[] { 3 }, new[] { 3 }, new[] { 1 });
    Region[] diagonal = { pixelA, pixelB };
    var overlapA = SplitRect(12, 12, 2, 2, 6, 6);
    var overlapB = SplitRect(12, 12, 4, 4, 8, 8);
    var overlapC = SplitRect(12, 12, 2, 7, 6, 8);
    Region[] overlap = { overlapA, overlapB };
    Region[] overlap3 = { overlapA, overlapB, overlapC };
    var tieA = new Region(20, 10, new[] { 4 }, new[] { 2 }, new[] { 1 });
    var tieB = new Region(20, 10, new[] { 4 }, new[] { 6 }, new[] { 1 });
    var tieC = new Region(20, 10, new[] { 4 }, new[] { 10 }, new[] { 1 });
    Region[] ties = { tieA, tieB, tieC };
    var chainA = SplitRect(20, 10, 2, 2, 3, 5);
    var chainB = SplitRect(20, 10, 2, 6, 3, 9);
    var chainC = SplitRect(20, 10, 2, 10, 3, 13);
    var chainD = SplitRect(20, 10, 7, 2, 8, 5);
    Region[] chain = { chainA, chainB, chainC, chainD };
    Region[] skip = { block, far, beside };
    var lineA = new Region(20, 10, new[] { 2 }, new[] { 2 }, new[] { 7 });
    var lineB = new Region(20, 10, new[] { 4 }, new[] { 2 }, new[] { 7 });
    Region[] lines = { lineA, lineB };
    var apartA = SplitRect(40, 30, 0, 0, 4, 4);
    var apartB = SplitRect(40, 30, 0, 6, 4, 10);
    Region[] apart = { apartA, apartB };
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedDistance = Operators.NeighborDistance(parts, "chessboard");
    double[] managedIndex = Operators.NeighborIndex(parts, "chessboard");
    Operators.NeighborPoint(parts, "chessboard", out double[] managedRows, out double[] managedCols, out double[] managedGaps);
    double[] managedCount = Operators.NeighborCount(parts, 1, "chessboard");
    Region[] managedTouch = Operators.SelectTouching(parts, 1, "chessboard");
    Region[] managedAlone = Operators.SelectIsolated(parts, 1, "chessboard");
    Region[] managedContact = Operators.ContactRegion(parts, 1, "chessboard");
    Region[] managedUnion = Operators.UnionTouching(parts, 1, "chessboard");
    NativeCore.UseNative = true;
    double[] nativeDistance = Operators.NeighborDistance(parts, "chessboard");
    double[] nativeIndex = Operators.NeighborIndex(parts, "chessboard");
    Operators.NeighborPoint(parts, "chessboard", out double[] nativeRows, out double[] nativeCols, out double[] nativeGaps);
    double[] nativeCount = Operators.NeighborCount(parts, 1, "chessboard");
    Region[] nativeTouch = Operators.SelectTouching(parts, 1, "chessboard");
    Region[] nativeAlone = Operators.SelectIsolated(parts, 1, "chessboard");
    Region[] nativeContact = Operators.ContactRegion(parts, 1, "chessboard");
    Region[] nativeUnion = Operators.UnionTouching(parts, 1, "chessboard");
    NativeCore.UseNative = previous;
    if (!managedDistance.SequenceEqual(nativeDistance) || !managedIndex.SequenceEqual(nativeIndex)
        || !managedRows.SequenceEqual(nativeRows) || !managedCols.SequenceEqual(nativeCols) || !managedGaps.SequenceEqual(nativeGaps)
        || !managedCount.SequenceEqual(nativeCount))
        throw new InvalidOperationException("鄰居距離、編號、最近點或個數和後備不同");
    SameObjects(managedTouch, nativeTouch, "碰到後備");
    SameObjects(managedAlone, nativeAlone, "孤立後備");
    SameObjects(managedContact, nativeContact, "接觸層後備");
    SameObjects(managedUnion, nativeUnion, "合成後備");
    if (nativeDistance[0] != 1 || nativeDistance[1] != 1 || nativeDistance[2] != 1 || nativeDistance[3] != 16)
        throw new InvalidOperationException("鄰居距離和 Python 不同");
    if (nativeIndex[0] != 2 || nativeIndex[1] != 1 || nativeIndex[2] != 1 || nativeIndex[3] != 3)
        throw new InvalidOperationException("最近物件編號和 Python 不同");
    if (nativeRows[0] != 10 || nativeCols[0] != 19 || nativeGaps[0] != 1
        || nativeRows[1] != 10 || nativeCols[1] != 20
        || nativeRows[3] != 40 || nativeCols[3] != 40 || nativeGaps[3] != 16)
        throw new InvalidOperationException("最近點和 Python 不同");
    if (nativeCount[0] != 2 || nativeCount[1] != 2 || nativeCount[2] != 2 || nativeCount[3] != 0)
        throw new InvalidOperationException("鄰居個數和 Python 不同");
    if (nativeTouch.Length != 3 || nativeTouch[0].Area != 100 || nativeTouch[1].Area != 50 || nativeTouch[2].Area != 25)
        throw new InvalidOperationException("有鄰居的物件和 Python 不同");
    if (nativeAlone.Length != 1 || nativeAlone[0].Area != 25)
        throw new InvalidOperationException("孤立物件和 Python 不同");
    var aloneCenter = Operators.AreaCenterOf(nativeAlone);
    if (Math.Abs(aloneCenter[0].Row - 42) > 1e-9 || Math.Abs(aloneCenter[0].Column - 42) > 1e-9)
        throw new InvalidOperationException("孤立物件中心和 Python 不同");
    if (nativeContact.Length != 3 || nativeContact[0].Area != 10 || nativeContact[1].Area != 14 || nativeContact[2].Area != 5)
        throw new InvalidOperationException("接觸層面積和 Python 不同");
    var contactCenter = Operators.AreaCenterOf(nativeContact);
    if (Math.Abs(contactCenter[0].Row - 14.5) > 1e-9 || Math.Abs(contactCenter[0].Column - 19) > 1e-9)
        throw new InvalidOperationException("接觸層中心和 Python 不同");
    if (nativeUnion.Length != 2 || nativeUnion[0].Area != 175 || nativeUnion[1].Area != 25)
        throw new InvalidOperationException("合成物件和 Python 不同");
    var unionCenter = Operators.AreaCenterOf(nativeUnion);
    if (Math.Abs(unionCenter[0].Row - 2725.0 / 175.0) > 1e-4 || Math.Abs(unionCenter[0].Column - 3100.0 / 175.0) > 1e-4)
        throw new InvalidOperationException("合成物件中心和 Python 不同");
    if (Operators.NeighborDistance(diagonal, "chessboard")[0] != 1 || Operators.NeighborCount(diagonal, 1, "chessboard")[0] != 1)
        throw new InvalidOperationException("斜角 chessboard 距離和 Python 不同");
    if (Operators.NeighborDistance(diagonal, "city-block")[0] != 2 || Operators.NeighborCount(diagonal, 1, "city-block")[0] != 0)
        throw new InvalidOperationException("斜角 city-block 距離和 Python 不同");
    if (Operators.NeighborCount(diagonal, 2, "city-block")[0] != 1)
        throw new InvalidOperationException("city-block 上限 2 應算斜角鄰居");
    if (Math.Abs(Operators.NeighborDistance(diagonal, "euclidean")[0] - 1.4) > 1e-5)
        throw new InvalidOperationException("斜角 euclidean 距離和 OpenCV 5 不同");
    Operators.NeighborPoint(overlap, "chessboard", out double[] overlapRows, out double[] overlapCols, out double[] overlapGaps);
    if (Operators.NeighborDistance(overlap, "chessboard")[0] != 0 || overlapRows[0] != 4 || overlapCols[0] != 4 || overlapGaps[0] != 0)
        throw new InvalidOperationException("重疊距離和最近點和 Python 不同");
    if (Operators.NeighborCount(overlap, 0, "chessboard")[0] != 1)
        throw new InvalidOperationException("MaxDistance 0 應只算重疊");
    if (Operators.NeighborIndex(ties, "chessboard")[1] != 1 || Operators.NeighborDistance(ties, "chessboard")[1] != 4)
        throw new InvalidOperationException("一樣近時應留編號較小的物件");
    Operators.NeighborPoint(ties, "chessboard", out double[] tieRows, out double[] tieCols, out _);
    if (tieRows[1] != 4 || tieCols[1] != 6)
        throw new InvalidOperationException("平手最近點和 Python 不同");
    Region[] merged = Operators.UnionTouching(chain, 1, "chessboard");
    if (merged.Length != 2 || merged[0].Area != 24 || merged[1].Area != 8)
        throw new InvalidOperationException("間接碰到應合成一塊");
    double[] zeroCount = Operators.NeighborCount(overlap3, 0, "chessboard");
    Region[] zeroContact = Operators.ContactRegion(overlap3, 0, "chessboard");
    if (zeroCount[0] != 1 || zeroCount[1] != 2 || zeroCount[2] != 1)
        throw new InvalidOperationException("MaxDistance 0 的鄰居數和 Python 不同");
    if (zeroContact.Length != 3 || zeroContact[0].Area != 9 || zeroContact[1].Area != 15 || zeroContact[2].Area != 6)
        throw new InvalidOperationException("MaxDistance 0 的接觸層和 Python 不同");
    Region[] skipped = Operators.ContactRegion(skip, 1, "chessboard");
    if (skipped.Length != 2 || skipped[0].Area != 10 || skipped[1].Area != 10)
        throw new InvalidOperationException("沒碰到的物件不應留下接觸層");
    if (Operators.NeighborDistance(lines, "chessboard")[0] != 2 || Operators.NeighborCount(lines, 1, "chessboard")[0] != 0)
        throw new InvalidOperationException("細線距離和 Python 不同");
    if (Operators.SelectTouching(apart, 0, "chessboard").Length != 0 || Operators.NeighborDistance(apart, "chessboard")[0] != 2)
        throw new InvalidOperationException("MaxDistance 0 不應留下沒重疊的物件");
    if (Operators.ContactRegion(apart, 0, "chessboard").Length != 0)
        throw new InvalidOperationException("沒有重疊時接觸層應是空的");
    try
    {
        Operators.NeighborDistance(block, "chessboard");
        throw new InvalidOperationException("單一物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.NeighborDistance(empty, "chessboard");
        throw new InvalidOperationException("空區域應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.NeighborDistance(new Region[] { block, empty }, "chessboard");
        throw new InvalidOperationException("空物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.NeighborDistance(new Region[] { apartA, outside }, "chessboard");
        throw new InvalidOperationException("畫布外的物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.NeighborDistance(parts, "manhattan");
        throw new InvalidOperationException("無效 Metric 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.NeighborCount(parts, -1, "chessboard");
        throw new InvalidOperationException("負的 MaxDistance 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.NeighborCount(parts, double.NaN, "chessboard");
        throw new InvalidOperationException("NaN 的 MaxDistance 應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static Region MatchRuns(int width, int height, int[] rows, int[] columns, int[] lengths)
{
    return new Region(width, height, rows, columns, lengths);
}

static void CompareRegionMatch()
{
    var template = SplitRect(80, 60, 10, 10, 19, 19);
    var same = SplitRect(80, 60, 10, 40, 19, 49);
    var bigger = SplitRect(80, 60, 40, 40, 54, 54);
    var tilted = MatchRuns(80, 60,
        new[] { 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38 },
        new[] { 56, 56, 55, 55, 55, 54, 54, 54, 53, 53, 53, 52, 52, 54, 57, 60, 63 },
        new[] { 2, 5, 9, 12, 14, 15, 14, 14, 15, 14, 14, 15, 14, 12, 9, 5, 2 });
    var bar = SplitRect(80, 60, 30, 10, 34, 39);
    Region[] parts = { same, bigger, tilted, bar };
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var pixel = new Region(80, 60, new[] { 3 }, new[] { 3 }, new[] { 1 });
    var line = new Region(20, 10, new[] { 2 }, new[] { 2 }, new[] { 7 });
    var hole = MatchRuns(10, 10,
        new[] { 2, 3, 4, 4, 5, 5, 6, 7 },
        new[] { 2, 2, 2, 6, 2, 6, 2, 2 },
        new[] { 6, 6, 2, 2, 2, 2, 6, 6 });
    var pairA = SplitRect(40, 20, 0, 0, 4, 4);
    var pairB = SplitRect(40, 20, 0, 8, 4, 12);
    var pairC = SplitRect(40, 20, 8, 0, 12, 8);
    Region[] two = { pairA, pairB };
    Region[] patterns = { pairA, pairC };
    var tieA = SplitRect(40, 20, 0, 10, 4, 14);
    var tieB = SplitRect(40, 20, 8, 10, 12, 14);
    Region[] ties = { tieA, tieB };
    var smallPattern = SplitRect(40, 20, 0, 0, 4, 4);
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedScore = Operators.ShapeScore(parts, new[] { template }, "i1");
    double[] managedI2 = Operators.ShapeScore(parts, new[] { template }, "i2");
    double[] managedI3 = Operators.ShapeScore(parts, new[] { template }, "i3");
    Region[] managedBest = Operators.MostSimilar(parts, new[] { template }, "i1");
    Region[] managedWorst = Operators.LeastSimilar(parts, new[] { template }, "i1");
    Region[] managedNear = Operators.SortShape(parts, new[] { template }, "near", "i1");
    Region[] managedFar = Operators.SortShape(parts, new[] { template }, "far", "i1");
    double[] managedRank = Operators.ShapeRank(parts, new[] { template }, "i1");
    double[] managedIndex = Operators.ShapeIndex(parts, new[] { template }, "i1");
    Region[] managedKeep = Operators.SelectSimilar(parts, new[] { template }, 0.01, "i1");
    Operators.HuMoments(parts, out double[] managedHu1, out double[] managedHu2, out double[] managedHu3, out double[] managedHu4, out double[] managedHu5, out double[] managedHu6, out double[] managedHu7);
    NativeCore.UseNative = true;
    double[] nativeScore = Operators.ShapeScore(parts, new[] { template }, "i1");
    double[] nativeI2 = Operators.ShapeScore(parts, new[] { template }, "i2");
    double[] nativeI3 = Operators.ShapeScore(parts, new[] { template }, "i3");
    Region[] nativeBest = Operators.MostSimilar(parts, new[] { template }, "i1");
    Region[] nativeWorst = Operators.LeastSimilar(parts, new[] { template }, "i1");
    Region[] nativeNear = Operators.SortShape(parts, new[] { template }, "near", "i1");
    Region[] nativeFar = Operators.SortShape(parts, new[] { template }, "far", "i1");
    double[] nativeRank = Operators.ShapeRank(parts, new[] { template }, "i1");
    double[] nativeIndex = Operators.ShapeIndex(parts, new[] { template }, "i1");
    Region[] nativeKeep = Operators.SelectSimilar(parts, new[] { template }, 0.01, "i1");
    Operators.HuMoments(parts, out double[] nativeHu1, out double[] nativeHu2, out double[] nativeHu3, out double[] nativeHu4, out double[] nativeHu5, out double[] nativeHu6, out double[] nativeHu7);
    NativeCore.UseNative = previous;
    if (!managedScore.SequenceEqual(nativeScore) || !managedI2.SequenceEqual(nativeI2) || !managedI3.SequenceEqual(nativeI3) || !managedRank.SequenceEqual(nativeRank) || !managedIndex.SequenceEqual(nativeIndex))
        throw new InvalidOperationException("形狀分數、名次或 Hu 矩和後備不同");
    if (!managedHu1.SequenceEqual(nativeHu1) || !managedHu2.SequenceEqual(nativeHu2) || !managedHu3.SequenceEqual(nativeHu3) || !managedHu4.SequenceEqual(nativeHu4) || !managedHu5.SequenceEqual(nativeHu5) || !managedHu6.SequenceEqual(nativeHu6) || !managedHu7.SequenceEqual(nativeHu7))
        throw new InvalidOperationException("形狀分數、名次或 Hu 矩和後備不同");
    SameObjects(managedBest, nativeBest, "最像後備");
    SameObjects(managedWorst, nativeWorst, "最不像後備");
    SameObjects(managedNear, nativeNear, "最像排序後備");
    SameObjects(managedFar, nativeFar, "最不像排序後備");
    SameObjects(managedKeep, nativeKeep, "夠像後備");
    if (nativeScore[0] != 0 || Math.Abs(nativeScore[1]) > 1e-12)
        throw new InvalidOperationException("方塊分數和 Python 不同");
    if (Math.Abs(nativeScore[2] - 0.001793327482459972) > 1e-9 || Math.Abs(nativeScore[3] - 3.461924208773209) > 1e-9)
        throw new InvalidOperationException("轉角或長條分數和 OpenCV 5 不同");
    if (nativeBest.Length != 1 || nativeBest[0].Area != 100 || nativeWorst.Length != 1 || nativeWorst[0].Area != 150)
        throw new InvalidOperationException("最像或最不像的物件和 Python 不同");
    var bestCenter = Operators.AreaCenterOf(nativeBest);
    var worstCenter = Operators.AreaCenterOf(nativeWorst);
    if (Math.Abs(bestCenter[0].Row - 14.5) > 1e-9 || Math.Abs(bestCenter[0].Column - 44.5) > 1e-9)
        throw new InvalidOperationException("最像物件的中心和 Python 不同");
    if (Math.Abs(worstCenter[0].Row - 32) > 1e-9 || Math.Abs(worstCenter[0].Column - 24.5) > 1e-9)
        throw new InvalidOperationException("最不像物件的中心和 Python 不同");
    if (nativeNear[0].Area != 100 || nativeNear[1].Area != 225 || nativeFar[0].Area != 150)
        throw new InvalidOperationException("相似度排序和 Python 不同");
    if (nativeRank[0] != 1 || nativeRank[1] != 2 || nativeRank[2] != 3 || nativeRank[3] != 4)
        throw new InvalidOperationException("形狀名次和 Python 不同");
    if (nativeIndex[0] != 1 || nativeIndex[1] != 2 || nativeIndex[2] != 3 || nativeIndex[3] != 4)
        throw new InvalidOperationException("形狀編號和 Python 不同");
    if (nativeKeep.Length != 3 || nativeKeep[0].Area != 100 || nativeKeep[1].Area != 225 || nativeKeep[2].Area != 185)
        throw new InvalidOperationException("夠像的物件和 Python 不同");
    Operators.HuMoments(template, out double[] templateHu1, out _, out _, out _, out _, out _, out _);
    if (Math.Abs(templateHu1[0] - 1.0 / 6.0) > 1e-9)
        throw new InvalidOperationException("方塊 Hu1 和 OpenCV 5 不同");
    Operators.HuMoments(same, out double[] sameHu, out _, out _, out _, out _, out _, out _);
    if (Math.Abs(sameHu[0] - templateHu1[0]) > 1e-12)
        throw new InvalidOperationException("搬家後的 Hu1 應相同");
    if (Math.Abs(Operators.ShapeScore(parts, new[] { template }, "'i1'")[2] - nativeScore[2]) > 1e-15)
        throw new InvalidOperationException("帶引號的 Method 應和 i1 相同");
    var edge = SplitRect(10, 10, 0, 0, 9, 9);
    Operators.HuMoments(edge, out double[] edgeHu, out _, out _, out _, out _, out _, out _);
    if (Math.Abs(edgeHu[0] - 1.0 / 6.0) > 1e-9)
        throw new InvalidOperationException("貼邊方塊的 Hu1 和 OpenCV 5 不同");
    var clipped = MatchRuns(10, 10, new[] { -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, new[] { 0, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 0 }, new[] { 4, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 4 });
    Operators.HuMoments(clipped, out double[] clippedHu, out _, out _, out _, out _, out _, out _);
    if (Math.Abs(clippedHu[0] - 1.0 / 6.0) > 1e-9)
        throw new InvalidOperationException("越界行程裁切後的 Hu1 和 OpenCV 5 不同");
    if (Math.Abs(Operators.ShapeScore(new[] { bar }, new[] { template }, "i2")[0] - 0.5674928370322976) > 1e-9)
        throw new InvalidOperationException("i2 分數和 OpenCV 5 不同");
    if (Math.Abs(Operators.ShapeScore(new[] { bar }, new[] { template }, "i3")[0] - 2.6939006517902793) > 1e-9)
        throw new InvalidOperationException("i3 分數和 OpenCV 5 不同");
    double[] pairScore = Operators.ShapeScore(two, patterns, "i1");
    if (pairScore[0] != 0 || Math.Abs(pairScore[1] - 0.18281158039495282) > 1e-9)
        throw new InvalidOperationException("逐一配對分數和 Python 不同");
    Region[] tieBest = Operators.MostSimilar(ties, new[] { smallPattern }, "i1");
    var tieCenter = Operators.AreaCenterOf(tieBest);
    if (tieBest[0].Area != 25 || Math.Abs(tieCenter[0].Row - 2) > 1e-9 || Math.Abs(tieCenter[0].Column - 12) > 1e-9)
        throw new InvalidOperationException("一樣像時應留排前面的物件");
    double[] tieRank = Operators.ShapeRank(ties, new[] { smallPattern }, "i1");
    double[] tieIndex = Operators.ShapeIndex(ties, new[] { smallPattern }, "i1");
    if (tieRank[0] != 1 || tieRank[1] != 2 || tieIndex[0] != 1 || tieIndex[1] != 2)
        throw new InvalidOperationException("一樣像時名次應維持原來順序");
    Operators.HuMoments(hole, out double[] holeHu, out _, out _, out _, out _, out _, out _);
    if (Math.Abs(holeHu[0] - 1.0 / 6.0) > 1e-9)
        throw new InvalidOperationException("有孔方塊的外輪廓 Hu1 和 OpenCV 5 不同");
    Region[] zeroKeep = Operators.SelectSimilar(parts, new[] { template }, 0, "i1");
    if (zeroKeep.Length != 2 || zeroKeep[0].Area != 100 || zeroKeep[1].Area != 225)
        throw new InvalidOperationException("MaxScore 0 應留下分數在 1e-9 內的兩個方塊");
    try
    {
        Operators.ShapeScore(new[] { pixel }, new[] { template }, "i1");
        throw new InvalidOperationException("單點應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.ShapeScore(new[] { line }, new[] { smallPattern }, "i1");
        throw new InvalidOperationException("細線應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.ShapeScore(new[] { empty }, new[] { template }, "i1");
        throw new InvalidOperationException("空區域應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.ShapeScore(parts, new[] { template, template, template }, "i1");
        throw new InvalidOperationException("範本個數不合應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.ShapeScore(parts, new[] { template }, "i4");
        throw new InvalidOperationException("無效 Method 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SortShape(parts, new[] { template }, "up", "i1");
        throw new InvalidOperationException("無效 Order 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectSimilar(parts, new[] { template }, double.NaN, "i1");
        throw new InvalidOperationException("NaN 的 MaxScore 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectSimilar(parts, new[] { template }, double.PositiveInfinity, "i1");
        throw new InvalidOperationException("無限大的 MaxScore 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.HuMoments(pixel, out _, out _, out _, out _, out _, out _, out _);
        throw new InvalidOperationException("單點 Hu 矩應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.ShapeScore(Array.Empty<Region>(), new[] { template }, "i1");
        throw new InvalidOperationException("空清單應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.ShapeScore(parts, Array.Empty<Region>(), "i1");
        throw new InvalidOperationException("空範本應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.ShapeScore(parts, new[] { empty }, "i1");
        throw new InvalidOperationException("空範本物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        var dots = MatchRuns(10, 10, new[] { 2, 7 }, new[] { 2, 7 }, new[] { 1, 1 });
        Operators.HuMoments(dots, out _, out _, out _, out _, out _, out _, out _);
        throw new InvalidOperationException("兩個孤立點應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        var pair = new Region(20, 10, new[] { 1 }, new[] { 1 }, new[] { 2 });
        Operators.HuMoments(pair, out _, out _, out _, out _, out _, out _, out _);
        throw new InvalidOperationException("兩點應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionAlign()
{
    var template = SplitRect(80, 60, 10, 10, 19, 19);
    var shifted = SplitRect(80, 60, 10, 40, 19, 49);
    var small = SplitRect(80, 60, 40, 40, 45, 45);
    var bar = SplitRect(80, 60, 30, 50, 34, 69);
    Region[] parts = { shifted, small, bar };
    var wide = SplitRect(80, 60, 50, 10, 54, 29);
    var tall = SplitRect(80, 60, 10, 70, 29, 74);
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var pixel = new Region(8, 8, new[] { 3 }, new[] { 3 }, new[] { 1 });
    var pairA = SplitRect(40, 20, 0, 0, 4, 4);
    var pairB = SplitRect(40, 20, 0, 8, 4, 12);
    var pairC = SplitRect(40, 20, 8, 0, 12, 4);
    Region[] two = { pairA, pairB };
    Region[] patterns = { pairA, pairC };
    var evenPattern = SplitRect(30, 30, 10, 10, 13, 13);
    var oddObject = SplitRect(30, 30, 8, 10, 12, 14);
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    Operators.AlignDelta(parts, new[] { template }, out double[] managedRow, out double[] managedCol);
    double[] managedPhi = Operators.AlignAngle(new[] { tall }, new[] { wide });
    double[] managedOverlap = Operators.AlignOverlap(parts, new[] { template }, "center");
    double[] managedCover = Operators.AlignCover(parts, new[] { template }, "center");
    double[] managedMiss = Operators.MismatchArea(parts, new[] { template }, "center");
    Region[] managedMoved = Operators.AlignRegion(parts, new[] { template }, "center");
    Region[] managedMismatch = Operators.MismatchRegion(parts, new[] { template }, "center");
    Region[] managedKept = Operators.SelectAligned(parts, new[] { template }, 0.95, "center");
    Region[] managedTurned = Operators.AlignRegion(new[] { tall }, new[] { wide }, "rigid");
    double[] managedCross = Operators.AlignOverlap(new[] { tall }, new[] { wide }, "center");
    double[] managedTurn = Operators.AlignOverlap(new[] { tall }, new[] { wide }, "rigid");
    NativeCore.UseNative = true;
    Operators.AlignDelta(parts, new[] { template }, out double[] nativeRow, out double[] nativeCol);
    double[] nativePhi = Operators.AlignAngle(new[] { tall }, new[] { wide });
    double[] nativeOverlap = Operators.AlignOverlap(parts, new[] { template }, "center");
    double[] nativeCover = Operators.AlignCover(parts, new[] { template }, "center");
    double[] nativeMiss = Operators.MismatchArea(parts, new[] { template }, "center");
    Region[] nativeMoved = Operators.AlignRegion(parts, new[] { template }, "center");
    Region[] nativeMismatch = Operators.MismatchRegion(parts, new[] { template }, "center");
    Region[] nativeKept = Operators.SelectAligned(parts, new[] { template }, 0.95, "center");
    Region[] nativeTurned = Operators.AlignRegion(new[] { tall }, new[] { wide }, "rigid");
    double[] nativeCross = Operators.AlignOverlap(new[] { tall }, new[] { wide }, "center");
    double[] nativeTurn = Operators.AlignOverlap(new[] { tall }, new[] { wide }, "rigid");
    NativeCore.UseNative = previous;
    if (!managedRow.SequenceEqual(nativeRow) || !managedCol.SequenceEqual(nativeCol) || !managedPhi.SequenceEqual(nativePhi))
        throw new InvalidOperationException("對齊位移或轉角和後備不同");
    if (!managedOverlap.SequenceEqual(nativeOverlap) || !managedCover.SequenceEqual(nativeCover) || !managedMiss.SequenceEqual(nativeMiss) || !managedCross.SequenceEqual(nativeCross) || !managedTurn.SequenceEqual(nativeTurn))
        throw new InvalidOperationException("對齊重疊、覆蓋或差集和後備不同");
    SameObjects(managedMoved, nativeMoved, "搬移後備");
    SameObjects(managedMismatch, nativeMismatch, "差集後備");
    SameObjects(managedKept, nativeKept, "夠重合後備");
    SameObjects(managedTurned, nativeTurned, "剛體後備");
    if (nativeRow[0] != 0 || nativeCol[0] != -30 || nativeRow[1] != -28 || nativeCol[1] != -28)
        throw new InvalidOperationException("方塊位移和 Python 不同");
    if (Math.Abs(nativeRow[2] + 17.5) > 1e-9 || nativeCol[2] != -45)
        throw new InvalidOperationException("長條位移和 Python 不同");
    if (nativeOverlap[0] != 100 || nativeOverlap[1] != 36 || nativeOverlap[2] != 50)
        throw new InvalidOperationException("對齊重疊和 Python 不同");
    if (nativeCover[0] != 1 || Math.Abs(nativeCover[1] - 0.36) > 1e-9 || Math.Abs(nativeCover[2] - 0.5) > 1e-9)
        throw new InvalidOperationException("對齊覆蓋和 Python 不同");
    if (nativeMiss[0] != 0 || nativeMiss[1] != 64 || nativeMiss[2] != 100)
        throw new InvalidOperationException("對齊差集和 Python 不同");
    if (nativeMismatch.Length != 2 || nativeMismatch[0].Area != 64 || nativeMismatch[1].Area != 100)
        throw new InvalidOperationException("差集物件和 Python 不同");
    if (nativeKept.Length != 1 || nativeKept[0].Area != 100)
        throw new InvalidOperationException("夠重合的物件和 Python 不同");
    var keepCenter = Operators.AreaCenterOf(nativeKept);
    if (Math.Abs(keepCenter[0].Column - 44.5) > 1e-9)
        throw new InvalidOperationException("留下的仍應是原來的位置");
    if (nativeMoved.Length != 3 || nativeMoved[0].Area != 100)
        throw new InvalidOperationException("搬移後的物件和 Python 不同");
    var moveCenter = Operators.AreaCenterOf(nativeMoved);
    if (Math.Abs(moveCenter[0].Row - 14.5) > 1e-9 || Math.Abs(moveCenter[0].Column - 14.5) > 1e-9)
        throw new InvalidOperationException("搬移後的中心和 Python 不同");
    if (Math.Abs(moveCenter[2].Row - 14.0) > 1e-9)
        throw new InvalidOperationException("長條列差四捨五入和 Python 不同");
    if (Math.Abs(nativePhi[0] + Math.PI / 2) > 1e-9)
        throw new InvalidOperationException("長軸轉角和 Python 不同");
    if (nativeCross[0] != 25 || nativeTurn[0] != 100)
        throw new InvalidOperationException("center 或 rigid 重疊和 OpenCV 5 不同");
    var turnCenter = Operators.AreaCenterOf(nativeTurned);
    if (nativeTurned.Length != 1 || nativeTurned[0].Area != 100 || Math.Abs(turnCenter[0].Row - 52) > 1e-9 || Math.Abs(turnCenter[0].Column - 19.5) > 1e-9)
        throw new InvalidOperationException("剛體搬移和 Python 不同");
    Operators.AlignDelta(new[] { pixel }, new[] { pixel }, out double[] pixelRow, out double[] pixelCol);
    if (pixelRow[0] != 0 || pixelCol[0] != 0)
        throw new InvalidOperationException("單點對齊自己應是 0");
    Operators.AlignDelta(two, patterns, out double[] pairRow, out double[] pairCol);
    if (pairRow[0] != 0 || pairCol[0] != 0 || pairRow[1] != 8 || pairCol[1] != -8)
        throw new InvalidOperationException("逐一配對位移和預期不同");
    Operators.AlignDelta(new[] { oddObject }, new[] { evenPattern }, out double[] evenRow, out _);
    if (Math.Abs(evenRow[0] - 1.5) > 1e-12)
        throw new InvalidOperationException("1.5 的列差應保持原值");
    Region[] evenMoved = Operators.AlignRegion(new[] { oddObject }, new[] { evenPattern }, "center");
    var evenCenter = Operators.AreaCenterOf(evenMoved);
    if (evenMoved.Length != 1 || Math.Abs(evenCenter[0].Row - 12.0) > 1e-9)
        throw new InvalidOperationException("1.5 應依 Python round 取偶數成 2");
    var clipped = MatchRuns(80, 60, new[] { -1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 60 }, new[] { 0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 0 }, new[] { 4, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 4 });
    Operators.AlignDelta(new[] { clipped }, new[] { template }, out double[] clipRow, out double[] clipCol);
    if (clipRow[0] != 0 || clipCol[0] != 0)
        throw new InvalidOperationException("越界行程裁切後應對上範本");
    if (Operators.SelectAligned(parts, new[] { template }, 0, "center").Length != 3)
        throw new InvalidOperationException("MinCover 0 應全部留下");
    try
    {
        Operators.AlignDelta(new[] { empty }, new[] { template }, out _, out _);
        throw new InvalidOperationException("空物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.AlignDelta(parts, new[] { template, template }, out _, out _);
        throw new InvalidOperationException("範本個數不合應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.AlignRegion(parts, new[] { template }, "spin");
        throw new InvalidOperationException("無效 Mode 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectAligned(parts, new[] { template }, -0.1, "center");
        throw new InvalidOperationException("負的 MinCover 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectAligned(parts, new[] { template }, double.NaN, "center");
        throw new InvalidOperationException("NaN 的 MinCover 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.AlignDelta(Array.Empty<Region>(), new[] { template }, out _, out _);
        throw new InvalidOperationException("空清單應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        var other = SplitRect(40, 20, 0, 0, 4, 4);
        Operators.AlignDelta(new[] { template }, new[] { other }, out _, out _);
        throw new InvalidOperationException("尺寸不同應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionGrid()
{
    var a = SplitRect(80, 60, 10, 10, 13, 13);
    var b = SplitRect(80, 60, 10, 30, 13, 33);
    var c = SplitRect(80, 60, 10, 50, 13, 53);
    var d = SplitRect(80, 60, 30, 10, 33, 13);
    var e = SplitRect(80, 60, 30, 50, 33, 53);
    Region[] parts = { a, b, c, d, e };
    var pixel = new Region(8, 8, new[] { 3 }, new[] { 3 }, new[] { 1 });
    var line = new Region(20, 20, new[] { 5 }, new[] { 2 }, new[] { 8 });
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var shortBox = SplitRect(80, 60, 0, 0, 2, 2);
    var tallBox = SplitRect(80, 60, 10, 0, 13, 2);
    var stayA = SplitRect(80, 60, 10, 10, 13, 13);
    var stayB = SplitRect(80, 60, 14, 10, 17, 13);
    var bank0 = new Region(10, 10, new[] { 1 }, new[] { 0 }, new[] { 1 });
    var bank1 = new Region(10, 10, new[] { 1 }, new[] { 2 }, new[] { 1 });
    var bank2 = new Region(10, 10, new[] { 1 }, new[] { 5 }, new[] { 1 });
    var twin = SplitRect(80, 60, 10, 10, 13, 13);
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    Operators.GridIndex(parts, 0, out double[] managedRow, out double[] managedCol);
    Region[] managedSort = Operators.SortGrid(parts, 0);
    Operators.GridSize(parts, 0, out double managedRows, out double managedCols);
    Operators.GridPitch(parts, 0, out double managedRowPitch, out double managedColPitch);
    Region[] managedMiss = Operators.MissingCell(parts, 0);
    Region[] managedCell = Operators.SelectGrid(parts, 2, 3, 0);
    Operators.CellCenter(parts, 2, 2, 0, out double managedHoleR, out double managedHoleC);
    ImageBuffer managedLabel = Operators.GridLabel(parts, 0);
    NativeCore.UseNative = true;
    Operators.GridIndex(parts, 0, out double[] nativeRow, out double[] nativeCol);
    Region[] nativeSort = Operators.SortGrid(parts, 0);
    Operators.GridSize(parts, 0, out double nativeRows, out double nativeCols);
    Operators.GridPitch(parts, 0, out double nativeRowPitch, out double nativeColPitch);
    Region[] nativeMiss = Operators.MissingCell(parts, 0);
    Region[] nativeCell = Operators.SelectGrid(parts, 2, 3, 0);
    Operators.CellCenter(parts, 2, 2, 0, out double nativeHoleR, out double nativeHoleC);
    ImageBuffer nativeLabel = Operators.GridLabel(parts, 0);
    NativeCore.UseNative = previous;
    if (!managedRow.SequenceEqual(nativeRow) || !managedCol.SequenceEqual(nativeCol))
        throw new InvalidOperationException("格子編號和後備不同");
    SameObjects(managedSort, nativeSort, "格子排序後備");
    SameObjects(managedMiss, nativeMiss, "缺格後備");
    SameObjects(managedCell, nativeCell, "取格後備");
    if (managedRows != nativeRows || managedCols != nativeCols || managedRowPitch != nativeRowPitch || managedColPitch != nativeColPitch)
        throw new InvalidOperationException("格子大小或間距和後備不同");
    if (managedHoleR != nativeHoleR || managedHoleC != nativeHoleC)
        throw new InvalidOperationException("空格中心和後備不同");
    if (!managedLabel.Pixels.SequenceEqual(nativeLabel.Pixels))
        throw new InvalidOperationException("行號圖和後備不同");
    if (nativeRows != 2 || nativeCols != 3 || nativeRowPitch != 20 || nativeColPitch != 20)
        throw new InvalidOperationException("2x3 格子的列行和 Python 不同");
    if (nativeRow[0] != 1 || nativeRow[3] != 2 || nativeRow[4] != 2)
        throw new InvalidOperationException("列號和 Python 不同");
    if (nativeCol[0] != 1 || nativeCol[1] != 2 || nativeCol[2] != 3 || nativeCol[3] != 1 || nativeCol[4] != 3)
        throw new InvalidOperationException("行號和 Python 不同");
    var sortCenter = Operators.AreaCenterOf(nativeSort);
    if (Math.Abs(sortCenter[0].Column - 11.5) > 1e-9 || Math.Abs(sortCenter[2].Column - 51.5) > 1e-9 || Math.Abs(sortCenter[3].Column - 11.5) > 1e-9 || Math.Abs(sortCenter[4].Row - 31.5) > 1e-9)
        throw new InvalidOperationException("格子排序和 Python 不同");
    if (nativeMiss.Length != 1 || nativeMiss[0].Area != 16)
        throw new InvalidOperationException("缺格個數或面積和 Python 不同");
    var missCenter = Operators.AreaCenterOf(nativeMiss);
    if (Math.Abs(missCenter[0].Row - 31.5) > 1e-9 || Math.Abs(missCenter[0].Column - 31.5) > 1e-9)
        throw new InvalidOperationException("缺格中心和 Python 不同");
    var cellCenter = Operators.AreaCenterOf(nativeCell);
    if (nativeCell.Length != 1 || nativeCell[0].Area != 16 || Math.Abs(cellCenter[0].Row - 31.5) > 1e-9 || Math.Abs(cellCenter[0].Column - 51.5) > 1e-9)
        throw new InvalidOperationException("取出的格子和 Python 不同");
    if (Math.Abs(nativeHoleR - 31.5) > 1e-9 || Math.Abs(nativeHoleC - 31.5) > 1e-9)
        throw new InvalidOperationException("空格中心和 Python 不同");
    if (nativeLabel.Pixels[11 * 80 + 11] != 1 || nativeLabel.Pixels[11 * 80 + 31] != 2 || nativeLabel.Pixels[31 * 80 + 51] != 3 || nativeLabel.Pixels[31 * 80 + 31] != 0)
        throw new InvalidOperationException("行號圖和 Python 不同");
    Operators.GridIndex(new[] { pixel }, 0, out double[] pixelRow, out double[] pixelCol);
    Operators.GridPitch(new[] { pixel }, 0, out double pixelRowPitch, out double pixelColPitch);
    if (pixelRow[0] != 1 || pixelCol[0] != 1 || pixelRowPitch != 0 || pixelColPitch != 0)
        throw new InvalidOperationException("單點應是 1 列 1 行，間距 0");
    Operators.GridIndex(new[] { line }, 0, out _, out _);
    var lineCenter = Operators.AreaCenterOf(line);
    if (Math.Abs(lineCenter[0].Row - 5) > 1e-9 || Math.Abs(lineCenter[0].Column - 5.5) > 1e-9)
        throw new InvalidOperationException("細線重心和 OpenCV 5 不同");
    Operators.GridSize(new[] { shortBox, tallBox }, 0, out double evenRows, out _);
    if (evenRows != 2)
        throw new InvalidOperationException("高度 3 與 4 的中位數 3.5 應分成兩列");
    Operators.GridIndex(new[] { stayA, stayB }, 0, out double[] stayRow, out _);
    if (stayRow[0] != 1 || stayRow[1] != 1)
        throw new InvalidOperationException("列差剛好等於高度應留在同一列");
    Operators.GridIndex(new[] { bank0, bank1, bank2 }, 0, out _, out double[] bankCol);
    if (bankCol[0] != 1 || bankCol[1] != 2 || bankCol[2] != 3)
        throw new InvalidOperationException("2.5 應依 Python round 取偶數成行號 3");
    Region[] twins = Operators.SelectGrid(new[] { a, twin }, 1, 1, 0);
    if (twins.Length != 2)
        throw new InvalidOperationException("同一格的兩個物件應全部留下");
    Operators.SelectGrid(parts, 1.5, 3, 0);
    var clipped = MatchRuns(80, 60, new[] { -1, 10, 11, 12, 13, 60 }, new[] { 0, 10, 10, 10, 10, 0 }, new[] { 4, 4, 4, 4, 4, 4 });
    Operators.GridIndex(new[] { clipped }, 0, out double[] clipRow, out double[] clipCol);
    Operators.CellCenter(new[] { clipped }, 1, 1, 0, out double clipCenterRow, out double clipCenterCol);
    if (clipRow[0] != 1 || clipCol[0] != 1)
        throw new InvalidOperationException("越界行程裁切後仍應能編號");
    if (Math.Abs(clipCenterRow - 11.5) > 1e-9 || Math.Abs(clipCenterCol - 11.5) > 1e-9)
        throw new InvalidOperationException("越界裁切後的重心和 OpenCV 5 不同");
    if (Operators.MissingCell(new[] { a, b, SplitRect(80, 60, 30, 10, 33, 13), SplitRect(80, 60, 30, 30, 33, 33) }, 0).Length != 0)
        throw new InvalidOperationException("沒有缺格時應得到空集合");
    try
    {
        Operators.GridIndex(Array.Empty<Region>(), 0, out _, out _);
        throw new InvalidOperationException("空清單應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GridIndex(new[] { empty }, 0, out _, out _);
        throw new InvalidOperationException("空物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GridIndex(parts, -1, out _, out _);
        throw new InvalidOperationException("負的 Gap 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GridIndex(parts, double.NaN, out _, out _);
        throw new InvalidOperationException("NaN 的 Gap 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectGrid(parts, 2, 2, 0);
        throw new InvalidOperationException("空格應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectGrid(parts, 3, 1, 0);
        throw new InvalidOperationException("超出格子範圍應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.CellCenter(parts, 0, 1, 0, out _, out _);
        throw new InvalidOperationException("列號 0 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GridSize(new[] { a, SplitRect(40, 20, 0, 0, 3, 3) }, 0, out _, out _);
        throw new InvalidOperationException("尺寸不同應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionStripe()
{
    var bars = Operators.Union(new[]
    {
        SplitRect(80, 60, 10, 10, 12, 29),
        SplitRect(80, 60, 17, 10, 19, 29),
        SplitRect(80, 60, 24, 10, 29, 29),
    });
    var verts = Operators.Union(new[]
    {
        SplitRect(80, 60, 40, 10, 54, 13),
        SplitRect(80, 60, 40, 17, 54, 20),
        SplitRect(80, 60, 40, 24, 54, 29),
    });
    var solid = SplitRect(80, 60, 10, 40, 19, 49);
    Region[] parts = { bars, verts, solid };
    var pixel = new Region(8, 8, new[] { 3 }, new[] { 3 }, new[] { 1 });
    var line = new Region(10, 10, new[] { 4 }, new[] { 2 }, new[] { 6 });
    var split = new Region(12, 8, new[] { 3, 3 }, new[] { 1, 8 }, new[] { 2, 3 });
    var tieTop = SplitRect(12, 12, 1, 1, 2, 3);
    var tieBottom = SplitRect(12, 12, 6, 1, 7, 3);
    var tie = Operators.Union(new[] { tieTop, tieBottom });
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedRow = Operators.RowRuns(parts);
    double[] managedCol = Operators.ColRuns(parts);
    double[] managedLongRow = Operators.LongestRows(parts);
    double[] managedLongCol = Operators.LongestCols(parts);
    double[] managedRowGap = Operators.RowGaps(parts);
    double[] managedColGap = Operators.ColGaps(parts);
    Region[] managedRow3 = Operators.SelectStripes(parts, "row", 3);
    Region[] managedCol3 = Operators.SelectStripes(parts, "column", 3);
    Region[] managedRowStripe = Operators.StripeRegion(parts, "row");
    Region[] managedColStripe = Operators.StripeRegion(parts, "column");
    NativeCore.UseNative = true;
    double[] nativeRow = Operators.RowRuns(parts);
    double[] nativeCol = Operators.ColRuns(parts);
    double[] nativeLongRow = Operators.LongestRows(parts);
    double[] nativeLongCol = Operators.LongestCols(parts);
    double[] nativeRowGap = Operators.RowGaps(parts);
    double[] nativeColGap = Operators.ColGaps(parts);
    Region[] nativeRow3 = Operators.SelectStripes(parts, "row", 3);
    Region[] nativeCol3 = Operators.SelectStripes(parts, "column", 3);
    Region[] nativeRowStripe = Operators.StripeRegion(parts, "row");
    Region[] nativeColStripe = Operators.StripeRegion(parts, "column");
    NativeCore.UseNative = previous;
    if (!managedRow.SequenceEqual(nativeRow) || !managedCol.SequenceEqual(nativeCol) || !managedLongRow.SequenceEqual(nativeLongRow) || !managedLongCol.SequenceEqual(nativeLongCol) || !managedRowGap.SequenceEqual(nativeRowGap) || !managedColGap.SequenceEqual(nativeColGap))
        throw new InvalidOperationException("條帶數字和後備不同");
    SameObjects(managedRow3, nativeRow3, "橫條篩選後備");
    SameObjects(managedCol3, nativeCol3, "直條篩選後備");
    SameObjects(managedRowStripe, nativeRowStripe, "最長橫條後備");
    SameObjects(managedColStripe, nativeColStripe, "最長直條後備");
    if (nativeRow[0] != 3 || nativeRow[1] != 1 || nativeRow[2] != 1)
        throw new InvalidOperationException("橫條數和 Python 不同");
    if (nativeCol[0] != 1 || nativeCol[1] != 3 || nativeCol[2] != 1)
        throw new InvalidOperationException("直條數和 Python 不同");
    if (nativeLongRow[0] != 6 || nativeLongRow[1] != 15 || nativeLongRow[2] != 10)
        throw new InvalidOperationException("最長橫條和 Python 不同");
    if (nativeLongCol[0] != 20 || nativeLongCol[1] != 6 || nativeLongCol[2] != 10)
        throw new InvalidOperationException("最長直條和 Python 不同");
    if (nativeRowGap[0] != 2 || nativeRowGap[1] != 0 || nativeColGap[1] != 2 || nativeColGap[2] != 0)
        throw new InvalidOperationException("空隙次數和 Python 不同");
    if (nativeRow3.Length != 1 || nativeRow3[0].Area != 240)
        throw new InvalidOperationException("正好 3 條橫的和 Python 不同");
    var row3Center = Operators.AreaCenterOf(nativeRow3);
    if (Math.Abs(row3Center[0].Row - 20.5) > 1e-9 || Math.Abs(row3Center[0].Column - 19.5) > 1e-9)
        throw new InvalidOperationException("留下的橫條物件和 Python 不同");
    if (nativeCol3.Length != 1 || nativeCol3[0].Area != 210)
        throw new InvalidOperationException("正好 3 條直的和 Python 不同");
    var thick = Operators.AreaCenterOf(nativeRowStripe[0]);
    if (nativeRowStripe[0].Area != 120 || Math.Abs(thick[0].Row - 26.5) > 1e-9 || Math.Abs(thick[0].Column - 19.5) > 1e-9)
        throw new InvalidOperationException("最長橫條和 Python 不同");
    var wide = Operators.AreaCenterOf(nativeColStripe[1]);
    if (nativeColStripe[1].Area != 90 || Math.Abs(wide[0].Row - 47) > 1e-9 || Math.Abs(wide[0].Column - 26.5) > 1e-9)
        throw new InvalidOperationException("最長直條和 Python 不同");
    if (Operators.RowRuns(pixel)[0] != 1 || Operators.ColRuns(pixel)[0] != 1 || Operators.RowGaps(pixel)[0] != 0)
        throw new InvalidOperationException("單點應是 1 條、0 個空隙");
    if (Operators.LongestRows(line)[0] != 1 || Operators.LongestCols(line)[0] != 6)
        throw new InvalidOperationException("細線的最長條和預期不同");
    if (Operators.RowRuns(split)[0] != 1 || Operators.ColRuns(split)[0] != 2 || Operators.LongestCols(split)[0] != 3)
        throw new InvalidOperationException("同一列左右分開仍應是一條橫的");
    Region[] tieStripe = Operators.StripeRegion(new[] { tie }, "row");
    if (tieStripe.Length != 1 || tieStripe[0].Rows[0] != 1)
        throw new InvalidOperationException("一樣高時應留上面那一條");
    if (Operators.SelectStripes(parts, "ROW", 1.5).Length != 0)
        throw new InvalidOperationException("1.5 應依 Python round 取偶數成 2");
    var clipped = MatchRuns(80, 60, new[] { -1, 10, 11, 12, 60 }, new[] { 0, 10, 10, 10, 0 }, new[] { 4, 20, 20, 20, 4 });
    if (Operators.RowRuns(clipped)[0] != 1 || Operators.LongestRows(clipped)[0] != 3 || Operators.LongestCols(clipped)[0] != 20)
        throw new InvalidOperationException("越界行程裁切後仍應能量條帶");
    try
    {
        Operators.RowRuns(Array.Empty<Region>());
        throw new InvalidOperationException("空清單應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.RowRuns(empty);
        throw new InvalidOperationException("空物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectStripes(parts, "row", 0);
        throw new InvalidOperationException("Count 0 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectStripes(parts, "diag", 1);
        throw new InvalidOperationException("無效 Direction 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectStripes(parts, "row", double.NaN);
        throw new InvalidOperationException("NaN 的 Count 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.StripeRegion(parts, "spin");
        throw new InvalidOperationException("無效 Direction 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.RowRuns(new[] { bars, SplitRect(40, 20, 0, 0, 3, 3) });
        throw new InvalidOperationException("尺寸不同應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static Region FlipBox(Region region, int axis)
{
    var mask = new byte[region.Width * region.Height];
    int row1 = region.Height, col1 = region.Width, row2 = -1, col2 = -1;
    for (int i = 0; i < region.Rows.Length; i++)
    {
        int row = region.Rows[i];
        int start = region.Columns[i];
        int length = region.Lengths[i];
        if ((uint)row >= (uint)region.Height || length <= 0)
            continue;
        if (start < 0)
        {
            if (length <= -start)
                continue;
            length += start;
            start = 0;
        }
        if (start >= region.Width)
            continue;
        if (length > region.Width - start)
            length = region.Width - start;
        for (int step = 0; step < length; step++)
        {
            int col = start + step;
            mask[row * region.Width + col] = 255;
            if (row < row1) row1 = row;
            if (col < col1) col1 = col;
            if (row > row2) row2 = row;
            if (col > col2) col2 = col;
        }
    }
    var flipped = new byte[mask.Length];
    for (int row = row1; row <= row2; row++)
    {
        for (int col = col1; col <= col2; col++)
        {
            if (mask[row * region.Width + col] == 0)
                continue;
            int mirrorRow = axis == 1 || axis == 2 ? row1 + (row2 - row) : row;
            int mirrorCol = axis == 0 || axis == 2 ? col1 + (col2 - col) : col;
            flipped[mirrorRow * region.Width + mirrorCol] = 255;
        }
    }
    var rows = new List<int>();
    var columns = new List<int>();
    var lengths = new List<int>();
    for (int row = 0; row < region.Height; row++)
    {
        int column = 0;
        while (column < region.Width)
        {
            while (column < region.Width && flipped[row * region.Width + column] == 0)
                column++;
            int start = column;
            while (column < region.Width && flipped[row * region.Width + column] != 0)
                column++;
            if (column > start)
            {
                rows.Add(row);
                columns.Add(start);
                lengths.Add(column - start);
            }
        }
    }
    return new Region(region.Width, region.Height, rows.ToArray(), columns.ToArray(), lengths.ToArray());
}

static void CompareRegionSymmetry()
{
    var notch = Operators.Difference(SplitRect(80, 60, 10, 10, 29, 29), SplitRect(80, 60, 18, 26, 21, 29));
    var square = SplitRect(80, 60, 10, 50, 19, 59);
    Region[] parts = { notch, square };
    var pixel = new Region(8, 8, new[] { 3 }, new[] { 3 }, new[] { 1 });
    var line = new Region(10, 10, new[] { 4 }, new[] { 2 }, new[] { 6 });
    var edge = SplitRect(8, 8, 0, 0, 2, 3);
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var ell = Operators.Union(new[] { SplitRect(10, 10, 2, 2, 7, 2), SplitRect(10, 10, 7, 2, 7, 7) });
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedCol = Operators.SymmetryScore(parts, "column");
    double[] managedRow = Operators.SymmetryScore(parts, "row");
    double[] managedBoth = Operators.SymmetryScore(parts, "both");
    double[] managedMiss = Operators.SymmetryMiss(parts, "column");
    Operators.SymmetryCenter(parts, out double[] managedCenterRow, out double[] managedCenterCol);
    Region[] managedAsym = Operators.AsymmetryRegion(parts, "column");
    Region[] managedCore = Operators.SymmetryCore(parts, "column");
    Region[] managedFlip = Operators.ReflectRegion(new[] { notch }, "column");
    Region[] managedKeep = Operators.SelectSymmetric(parts, "column", 0.99);
    Region[] managedOdd = Operators.SelectAsymmetric(parts, "column", 0.96);
    NativeCore.UseNative = true;
    double[] nativeCol = Operators.SymmetryScore(parts, "column");
    double[] nativeRow = Operators.SymmetryScore(parts, "row");
    double[] nativeBoth = Operators.SymmetryScore(parts, "both");
    double[] nativeMiss = Operators.SymmetryMiss(parts, "column");
    Operators.SymmetryCenter(parts, out double[] nativeCenterRow, out double[] nativeCenterCol);
    Region[] nativeAsym = Operators.AsymmetryRegion(parts, "column");
    Region[] nativeCore = Operators.SymmetryCore(parts, "column");
    Region[] nativeFlip = Operators.ReflectRegion(new[] { notch }, "column");
    Region[] nativeKeep = Operators.SelectSymmetric(parts, "column", 0.99);
    Region[] nativeOdd = Operators.SelectAsymmetric(parts, "column", 0.96);
    NativeCore.UseNative = previous;
    if (!managedCol.SequenceEqual(nativeCol) || !managedRow.SequenceEqual(nativeRow) || !managedBoth.SequenceEqual(nativeBoth) || !managedMiss.SequenceEqual(nativeMiss))
        throw new InvalidOperationException("對稱分數和後備不同");
    if (!managedCenterRow.SequenceEqual(nativeCenterRow) || !managedCenterCol.SequenceEqual(nativeCenterCol))
        throw new InvalidOperationException("外框中心和後備不同");
    SameObjects(managedAsym, nativeAsym, "對不上的像素後備");
    SameObjects(managedCore, nativeCore, "對得上的像素後備");
    SameObjects(managedFlip, nativeFlip, "翻面後備");
    SameObjects(managedKeep, nativeKeep, "夠對稱篩選後備");
    SameObjects(managedOdd, nativeOdd, "不夠對稱篩選後備");
    if (Math.Abs(nativeCol[0] - 368.0 / 384.0) > 1e-12 || nativeCol[1] != 1 || nativeRow[0] != 1 || nativeRow[1] != 1)
        throw new InvalidOperationException("缺角方塊的對稱分數和 Python 不同");
    if (Math.Abs(nativeBoth[0] - 368.0 / 384.0) > 1e-12)
        throw new InvalidOperationException("轉 180 度的分數和 Python 不同");
    if (nativeMiss[0] != 16 || nativeMiss[1] != 0 || Operators.SymmetryMiss(parts, "row")[0] != 0)
        throw new InvalidOperationException("對不上的像素數和 Python 不同");
    if (Math.Abs(nativeCenterRow[0] - 19.5) > 1e-12 || Math.Abs(nativeCenterCol[0] - 19.5) > 1e-12)
        throw new InvalidOperationException("缺角方塊的外框中心和 Python 不同");
    if (Math.Abs(nativeCenterRow[1] - 14.5) > 1e-12 || Math.Abs(nativeCenterCol[1] - 54.5) > 1e-12)
        throw new InvalidOperationException("方塊的外框中心和 Python 不同");
    if (nativeAsym.Length != 1 || nativeAsym[0].Area != 16)
        throw new InvalidOperationException("對不上的像素應只留下缺角那 16 個");
    var asymCenter = Operators.AreaCenterOf(nativeAsym);
    if (Math.Abs(asymCenter[0].Row - 19.5) > 1e-9 || Math.Abs(asymCenter[0].Column - 11.5) > 1e-9)
        throw new InvalidOperationException("對不上的像素中心和 Python 不同");
    if (nativeCore.Length != 2 || nativeCore[0].Area != 368 || nativeCore[1].Area != 100)
        throw new InvalidOperationException("對得上的像素和 Python 不同");
    if (nativeKeep.Length != 1 || nativeKeep[0].Area != 100)
        throw new InvalidOperationException("0.99 應只留下方塊");
    if (nativeOdd.Length != 1 || nativeOdd[0].Area != 384)
        throw new InvalidOperationException("0.96 應只留下缺角方塊");
    SameRegion(nativeFlip[0], FlipBox(notch, 0), "缺角左右翻面");
    SameRegion(Operators.ReflectRegion(square, "column")[0], square, "方塊左右翻面");
    SameRegion(Operators.ReflectRegion(square, "row")[0], FlipBox(square, 1), "方塊上下翻面");
    SameRegion(Operators.ReflectRegion(square, "both")[0], FlipBox(square, 2), "方塊轉 180 度");
    if (Operators.SymmetryScore(pixel, "both")[0] != 1 || Operators.SymmetryMiss(pixel, "COLUMN")[0] != 0)
        throw new InvalidOperationException("單點應完全對稱");
    Operators.SymmetryCenter(pixel, out double pixelRow, out double pixelCol);
    if (pixelRow != 3 || pixelCol != 3)
        throw new InvalidOperationException("單點的外框中心應是自己");
    if (Operators.AsymmetryRegion(square, "column").Length != 0)
        throw new InvalidOperationException("完全對稱的物件不該留下對不上的像素");
    if (Operators.SymmetryCore(pixel, "row")[0].Area != 1)
        throw new InvalidOperationException("單點的核心應是自己");
    if (Operators.SymmetryScore(line, "column")[0] != 1 || Operators.SymmetryScore(line, "row")[0] != 1)
        throw new InvalidOperationException("細線應完全對稱");
    Operators.SymmetryCenter(new[] { line }, out double[] lineRow, out double[] lineCol);
    if (lineRow[0] != 4 || Math.Abs(lineCol[0] - 4.5) > 1e-12)
        throw new InvalidOperationException("細線的外框中心和 Python 不同");
    if (Operators.SymmetryScore(edge, "column")[0] != 1)
        throw new InvalidOperationException("貼邊方塊左右仍應對稱");
    Operators.SymmetryCenter(new[] { edge }, out double[] edgeRow, out double[] edgeCol);
    if (edgeRow[0] != 1 || Math.Abs(edgeCol[0] - 1.5) > 1e-12)
        throw new InvalidOperationException("貼邊方塊的外框中心和 Python 不同");
    double[] ellCol = Operators.SymmetryScore(ell, "column");
    double[] ellBoth = Operators.SymmetryScore(ell, "both");
    if (Math.Abs(ellCol[0] - 6.0 / 11.0) > 1e-12 || Math.Abs(ellBoth[0] - 2.0 / 11.0) > 1e-12)
        throw new InvalidOperationException("L 形的對稱分數和 Python 不同");
    if (Operators.SymmetryMiss(ell, "column")[0] != 5 || Operators.SymmetryMiss(ell, "both")[0] != 9)
        throw new InvalidOperationException("L 形對不上的像素和 Python 不同");
    var clipped = MatchRuns(80, 60, new[] { -1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 60 },
        new[] { 0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 0 },
        new[] { 4, 20, 20, 20, 20, 20, 20, 20, 16, 16, 16, 16, 20, 20, 20, 20, 20, 20, 20, 20, 20, 4 });
    if (Math.Abs(Operators.SymmetryScore(clipped, "column")[0] - 368.0 / 384.0) > 1e-12)
        throw new InvalidOperationException("越界行程裁切後仍應能量對稱");
    if (Operators.SelectSymmetric(parts, "column", 368.0 / 384.0).Length != 2)
        throw new InvalidOperationException("分數剛好等於門檻時應留下");
    if (Operators.SelectAsymmetric(parts, "column", 368.0 / 384.0).Length != 1)
        throw new InvalidOperationException("分數剛好等於上限時應留下");
    try
    {
        Operators.SymmetryScore(Array.Empty<Region>(), "column");
        throw new InvalidOperationException("空清單應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SymmetryScore(empty, "column");
        throw new InvalidOperationException("空物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SymmetryScore(parts, "diag");
        throw new InvalidOperationException("無效 Axis 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectSymmetric(parts, "column", -0.1);
        throw new InvalidOperationException("負的 MinScore 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectAsymmetric(parts, "column", -1);
        throw new InvalidOperationException("負的 MaxScore 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SymmetryScore(new[] { notch, SplitRect(40, 20, 0, 0, 3, 3) }, "column");
        throw new InvalidOperationException("尺寸不同應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionEnd()
{
    var bar = SplitRect(80, 60, 10, 10, 19, 29);
    var cut = Operators.Difference(SplitRect(80, 60, 30, 40, 39, 49), SplitRect(80, 60, 30, 40, 30, 40));
    Region[] parts = { bar, cut };
    var pixel = new Region(8, 8, new[] { 3 }, new[] { 3 }, new[] { 1 });
    var line = new Region(10, 10, new[] { 4 }, new[] { 2 }, new[] { 6 });
    var scatter = new Region(8, 8, new[] { 1, 1, 3, 3, 5 }, new[] { 4, 2, 1, 6, 3 }, new[] { 1, 1, 1, 1, 1 });
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var ell = Operators.Union(new[] { SplitRect(10, 10, 2, 2, 7, 2), SplitRect(10, 10, 7, 2, 7, 7) });
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    Operators.TopPoint(parts, out double[] managedTopRow, out double[] managedTopCol);
    Operators.BottomPoint(parts, out double[] managedBottomRow, out double[] managedBottomCol);
    Operators.LeftPoint(parts, out double[] managedLeftRow, out double[] managedLeftCol);
    Operators.RightPoint(parts, out double[] managedRightRow, out double[] managedRightCol);
    Region[] managedTop = Operators.TopEdge(parts);
    Region[] managedBottom = Operators.BottomEdge(parts);
    Region[] managedLeft = Operators.LeftEdge(parts);
    Region[] managedRight = Operators.RightEdge(parts);
    NativeCore.UseNative = true;
    Operators.TopPoint(parts, out double[] nativeTopRow, out double[] nativeTopCol);
    Operators.BottomPoint(parts, out double[] nativeBottomRow, out double[] nativeBottomCol);
    Operators.LeftPoint(parts, out double[] nativeLeftRow, out double[] nativeLeftCol);
    Operators.RightPoint(parts, out double[] nativeRightRow, out double[] nativeRightCol);
    Region[] nativeTop = Operators.TopEdge(parts);
    Region[] nativeBottom = Operators.BottomEdge(parts);
    Region[] nativeLeft = Operators.LeftEdge(parts);
    Region[] nativeRight = Operators.RightEdge(parts);
    NativeCore.UseNative = previous;
    if (!managedTopRow.SequenceEqual(nativeTopRow) || !managedTopCol.SequenceEqual(nativeTopCol) || !managedBottomRow.SequenceEqual(nativeBottomRow) || !managedBottomCol.SequenceEqual(nativeBottomCol) || !managedLeftRow.SequenceEqual(nativeLeftRow) || !managedLeftCol.SequenceEqual(nativeLeftCol) || !managedRightRow.SequenceEqual(nativeRightRow) || !managedRightCol.SequenceEqual(nativeRightCol))
        throw new InvalidOperationException("端點和後備不同");
    SameObjects(managedTop, nativeTop, "上邊後備");
    SameObjects(managedBottom, nativeBottom, "下邊後備");
    SameObjects(managedLeft, nativeLeft, "左邊後備");
    SameObjects(managedRight, nativeRight, "右邊後備");
    if (nativeTopRow[0] != 10 || nativeTopCol[0] != 10 || nativeTopRow[1] != 30 || nativeTopCol[1] != 41)
        throw new InvalidOperationException("最上點和 Python 不同");
    if (nativeBottomRow[0] != 19 || nativeBottomCol[0] != 10)
        throw new InvalidOperationException("最下點和 Python 不同");
    if (nativeLeftRow[0] != 10 || nativeLeftCol[0] != 10 || nativeLeftRow[1] != 31 || nativeLeftCol[1] != 40)
        throw new InvalidOperationException("最左點和 Python 不同");
    if (nativeRightRow[0] != 10 || nativeRightCol[0] != 29 || nativeRightRow[1] != 30 || nativeRightCol[1] != 49)
        throw new InvalidOperationException("最右點和 Python 不同");
    var topCenter = Operators.AreaCenterOf(nativeTop);
    if (nativeTop[0].Area != 20 || topCenter[0].Row != 10 || Math.Abs(topCenter[0].Column - 19.5) > 1e-9)
        throw new InvalidOperationException("長條上邊和 Python 不同");
    if (nativeTop[1].Area != 9 || Math.Abs(topCenter[1].Column - 45) > 1e-9)
        throw new InvalidOperationException("缺角上邊和 Python 不同");
    var leftCenter = Operators.AreaCenterOf(nativeLeft[1]);
    if (nativeLeft[1].Area != 9 || leftCenter[0].Row != 35 || leftCenter[0].Column != 40)
        throw new InvalidOperationException("缺角左邊和 Python 不同");
    var rightCenter = Operators.AreaCenterOf(nativeRight[0]);
    if (nativeRight[0].Area != 10 || Math.Abs(rightCenter[0].Row - 14.5) > 1e-9 || rightCenter[0].Column != 29)
        throw new InvalidOperationException("長條右邊和 Python 不同");
    var barBox = Operators.Bounds(bar)[0];
    Operators.TopPoint(bar, out double barTopRow, out double barTopCol);
    Operators.RightPoint(bar, out double barRightRow, out double barRightCol);
    if (barTopRow != barBox.Row1 || barTopCol != barBox.Column1 || barRightCol != barBox.Column2)
        throw new InvalidOperationException("實心矩形的端點應落在外框角上");
    Operators.TopPoint(cut, out double cutTopRow, out double cutTopCol);
    var cutBox = Operators.Bounds(cut)[0];
    if (cutBox.Row1 != 30 || cutBox.Column1 != 40 || cutTopRow != 30 || cutTopCol != 41)
        throw new InvalidOperationException("缺角後最上點不該停在外框空角");
    Operators.TopPoint(pixel, out double pixelRow, out double pixelCol);
    if (pixelRow != 3 || pixelCol != 3 || Operators.TopEdge(pixel)[0].Area != 1)
        throw new InvalidOperationException("單點的端點應是自己");
    Operators.TopPoint(line, out double lineRow, out double lineCol);
    Operators.RightPoint(line, out double lineRightRow, out double lineRightCol);
    if (lineRow != 4 || lineCol != 2 || lineRightCol != 7 || Operators.TopEdge(line)[0].Area != 6 || Operators.LeftEdge(line)[0].Area != 1)
        throw new InvalidOperationException("細線的端點和邊和預期不同");
    Operators.TopPoint(scatter, out double scatterRow, out double scatterCol);
    Operators.LeftPoint(scatter, out double scatterLeftRow, out double scatterLeftCol);
    if (scatterRow != 1 || scatterCol != 2 || scatterLeftRow != 3 || scatterLeftCol != 1)
        throw new InvalidOperationException("平手時應留左邊或上面");
    Operators.BottomPoint(ell, out double ellBottomRow, out double ellBottomCol);
    Operators.RightPoint(ell, out double ellRightRow, out double ellRightCol);
    if (ellBottomRow != 7 || ellBottomCol != 2 || ellRightRow != 7 || ellRightCol != 7)
        throw new InvalidOperationException("L 形的端點和 Python 不同");
    if (Operators.BottomEdge(ell)[0].Area != 6 || Operators.RightEdge(ell)[0].Area != 1)
        throw new InvalidOperationException("L 形的邊和 Python 不同");
    var clipped = MatchRuns(80, 60, new[] { -1, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 60 },
        new[] { 0, 41, 40, 40, 40, 40, 40, 40, 40, 40, 40, 0 },
        new[] { 4, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 4 });
    Operators.TopPoint(clipped, out double clipRow, out double clipCol);
    Operators.LeftPoint(clipped, out double clipLeftRow, out double clipLeftCol);
    if (clipRow != 30 || clipCol != 41 || clipLeftRow != 31 || clipLeftCol != 40)
        throw new InvalidOperationException("越界行程裁切後仍應能找端點");
    try
    {
        Operators.TopPoint(Array.Empty<Region>(), out _, out _);
        throw new InvalidOperationException("空清單應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.TopEdge(empty);
        throw new InvalidOperationException("空物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.LeftPoint(new[] { bar, SplitRect(40, 20, 0, 0, 3, 3) }, out _, out _);
        throw new InvalidOperationException("尺寸不同應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionHole()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("找不到 vizion_core，無法比對原生洞");
    var frame = Operators.Difference(SplitRect(80, 60, 10, 10, 39, 39), SplitRect(80, 60, 20, 20, 29, 29));
    var solid = SplitRect(80, 60, 42, 10, 51, 19);
    var twin = Operators.Difference(SplitRect(80, 60, 10, 50, 49, 79), Operators.Union(new[] { SplitRect(80, 60, 15, 55, 24, 64), SplitRect(80, 60, 30, 60, 34, 64) }));
    var open = Operators.Difference(SplitRect(80, 60, 42, 40, 56, 59), SplitRect(80, 60, 46, 50, 52, 59));
    Region[] parts = { frame, solid, twin };
    var pixel = new Region(8, 8, new[] { 3 }, new[] { 3 }, new[] { 1 });
    var line = new Region(10, 10, new[] { 4 }, new[] { 2 }, new[] { 6 });
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var diagRows = new List<int>();
    var diagCols = new List<int>();
    var diagLens = new List<int>();
    for (int row = 1; row <= 9; row++)
    {
        if (row == 3)
        {
            diagRows.Add(row); diagCols.Add(1); diagLens.Add(2);
            diagRows.Add(row); diagCols.Add(4); diagLens.Add(6);
        }
        else if (row == 4)
        {
            diagRows.Add(row); diagCols.Add(1); diagLens.Add(3);
            diagRows.Add(row); diagCols.Add(5); diagLens.Add(5);
        }
        else
        {
            diagRows.Add(row); diagCols.Add(1); diagLens.Add(9);
        }
    }
    var diagonal = new Region(12, 12, diagRows.ToArray(), diagCols.ToArray(), diagLens.ToArray());
    var tie = Operators.Difference(SplitRect(40, 20, 2, 2, 17, 29), Operators.Union(new[] { SplitRect(40, 20, 5, 6, 8, 9), SplitRect(40, 20, 5, 18, 8, 21) }));
    var edgeHole = Operators.Difference(SplitRect(20, 16, 0, 0, 11, 11), SplitRect(20, 16, 3, 3, 6, 6));
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedCount = Operators.HoleCount(parts);
    double[] managedRatio = Operators.HoleRatio(parts);
    Region[] managedHoles = Operators.HoleRegion(parts);
    Region[] managedLargest = Operators.LargestHole(parts);
    Region[] managedFilled = Operators.FillObject(parts);
    Region[] managedHoled = Operators.SelectHoled(parts, 2);
    Region[] managedSolid = Operators.SelectSolid(parts);
    Region[] managedHollow = Operators.SelectHoleRatio(parts, 0.11);
    NativeCore.UseNative = true;
    double[] nativeCount = Operators.HoleCount(parts);
    double[] nativeRatio = Operators.HoleRatio(parts);
    Region[] nativeHoles = Operators.HoleRegion(parts);
    Region[] nativeLargest = Operators.LargestHole(parts);
    Region[] nativeFilled = Operators.FillObject(parts);
    Region[] nativeHoled = Operators.SelectHoled(parts, 2);
    Region[] nativeSolid = Operators.SelectSolid(parts);
    Region[] nativeHollow = Operators.SelectHoleRatio(parts, 0.11);
    NativeCore.UseNative = previous;
    if (!managedCount.SequenceEqual(nativeCount) || managedRatio.Length != nativeRatio.Length)
        throw new InvalidOperationException("洞數和後備不同");
    for (int i = 0; i < nativeRatio.Length; i++)
    {
        if (Math.Abs(managedRatio[i] - nativeRatio[i]) > 1e-12)
            throw new InvalidOperationException("洞比例和後備不同");
    }
    SameObjects(managedHoles, nativeHoles, "拆洞後備");
    SameObjects(managedLargest, nativeLargest, "最大洞後備");
    SameObjects(managedFilled, nativeFilled, "補洞後備");
    SameObjects(managedHoled, nativeHoled, "有洞篩選後備");
    SameObjects(managedSolid, nativeSolid, "實心篩選後備");
    SameObjects(managedHollow, nativeHollow, "洞比例篩選後備");
    if (nativeCount[0] != 1 || nativeCount[1] != 0 || nativeCount[2] != 2)
        throw new InvalidOperationException("洞數和 Python 不同");
    if (Math.Abs(nativeRatio[0] - 100.0 / 900.0) > 1e-12 || nativeRatio[1] != 0 || Math.Abs(nativeRatio[2] - 125.0 / 1200.0) > 1e-12)
        throw new InvalidOperationException("洞比例和 Python 不同");
    if (Operators.HoleCount(open)[0] != 0 || Operators.HoleRatio(open)[0] != 0)
        throw new InvalidOperationException("開口不該算洞");
    if (nativeHoles.Length != 3)
        throw new InvalidOperationException("拆洞個數和 Python 不同");
    var firstHole = Operators.AreaCenterOf(nativeHoles[0])[0];
    var smallHole = Operators.AreaCenterOf(nativeHoles[2])[0];
    if (firstHole.Area != 100 || Math.Abs(firstHole.Row - 24.5) > 1e-9 || Math.Abs(firstHole.Column - 24.5) > 1e-9)
        throw new InvalidOperationException("第一個洞和 Python 不同");
    if (smallHole.Area != 25 || smallHole.Row != 32 || smallHole.Column != 62)
        throw new InvalidOperationException("第三個洞和 Python 不同");
    if (nativeLargest.Length != 2)
        throw new InvalidOperationException("最大洞個數和 Python 不同");
    var twinHole = Operators.AreaCenterOf(nativeLargest[1])[0];
    if (twinHole.Area != 100 || Math.Abs(twinHole.Row - 19.5) > 1e-9 || Math.Abs(twinHole.Column - 59.5) > 1e-9)
        throw new InvalidOperationException("雙洞的最大洞和 Python 不同");
    if (nativeHoled.Length != 1 || nativeHoled[0].Area != 1075)
        throw new InvalidOperationException("select_holed 和 Python 不同");
    var holedCenter = Operators.AreaCenterOf(nativeHoled[0])[0];
    if (Math.Abs(holedCenter.Row - 32650.0 / 1075.0) > 1e-9 || Math.Abs(holedCenter.Column - 69900.0 / 1075.0) > 1e-9)
        throw new InvalidOperationException("有洞物件中心和 Python 不同");
    if (nativeSolid.Length != 1 || nativeSolid[0].Area != 100)
        throw new InvalidOperationException("select_solid 和 Python 不同");
    var solidCenter = Operators.AreaCenterOf(nativeSolid[0])[0];
    if (Math.Abs(solidCenter.Row - 46.5) > 1e-9 || Math.Abs(solidCenter.Column - 14.5) > 1e-9)
        throw new InvalidOperationException("實心物件中心和 Python 不同");
    if (nativeHollow.Length != 1 || nativeHollow[0].Area != 800)
        throw new InvalidOperationException("select_hole_ratio 和 Python 不同");
    if (Math.Abs(Operators.AreaCenterOf(nativeHollow[0])[0].Row - 24.5) > 1e-9)
        throw new InvalidOperationException("夠空物件中心和 Python 不同");
    var filledFrame = Operators.FillObject(frame);
    if (filledFrame.Length != 1 || filledFrame[0].Area != 900 || Math.Abs(Operators.AreaCenterOf(filledFrame[0])[0].Row - 24.5) > 1e-9)
        throw new InvalidOperationException("fill_object 和 Python 不同");
    if (Operators.FillObject(open)[0].Area != 230 || open.Area != 230)
        throw new InvalidOperationException("開口不該被補上");
    if (Operators.HoleCount(pixel)[0] != 0 || Operators.HoleCount(line)[0] != 0)
        throw new InvalidOperationException("單點或細線不該有洞");
    if (Operators.HoleCount(diagonal)[0] != 1)
        throw new InvalidOperationException("斜角相連的空白應算同一個洞");
    Region[] tieHoles = Operators.HoleRegion(tie);
    if (tieHoles.Length != 2)
        throw new InvalidOperationException("一樣大的兩個洞應拆成兩個");
    var tieFirst = Operators.AreaCenterOf(tieHoles[0])[0];
    var tieSecond = Operators.AreaCenterOf(tieHoles[1])[0];
    if (tieFirst.Area != 16 || tieSecond.Area != 16 || tieFirst.Column >= tieSecond.Column)
        throw new InvalidOperationException("一樣大時應先出較左邊的洞");
    var tieLargest = Operators.LargestHole(tie);
    if (tieLargest.Length != 1 || Math.Abs(Operators.AreaCenterOf(tieLargest[0])[0].Column - tieFirst.Column) > 1e-9)
        throw new InvalidOperationException("一樣大時最大洞應留較左邊");
    if (Operators.HoleCount(edgeHole)[0] != 1 || Operators.FillObject(edgeHole)[0].Area != 144)
        throw new InvalidOperationException("貼邊物件裡被包住的洞仍應算洞");
    var full = Operators.Difference(SplitRect(8, 8, 0, 0, 7, 7), SplitRect(8, 8, 2, 2, 4, 4));
    if (Operators.HoleCount(full)[0] != 1 || Operators.HoleRegion(full)[0].Area != 9 || Operators.FillObject(full)[0].Area != 64)
        throw new InvalidOperationException("鋪滿畫布的物件仍應留下裡面的洞");
    var onePixel = new Region(1, 1, new[] { 0 }, new[] { 0 }, new[] { 1 });
    if (Operators.HoleCount(onePixel)[0] != 0 || Operators.FillObject(onePixel)[0].Area != 1)
        throw new InvalidOperationException("1x1 單點不該有洞");
    if (Operators.SelectHoled(parts, 1.5).Length != 1 || Operators.SelectHoled(parts, 2.5).Length != 1)
        throw new InvalidOperationException("MinCount 應依 Python round 取偶數");
    if (Operators.SelectHoled(parts, 0).Length != 3)
        throw new InvalidOperationException("MinCount 0 應留下全部");
    var clipRows = new List<int> { -1 };
    var clipCols = new List<int> { 0 };
    var clipLens = new List<int> { 4 };
    for (int row = 10; row <= 39; row++)
    {
        if (row < 20 || row > 29)
        {
            clipRows.Add(row);
            clipCols.Add(10);
            clipLens.Add(30);
        }
        else
        {
            clipRows.Add(row);
            clipCols.Add(10);
            clipLens.Add(10);
            clipRows.Add(row);
            clipCols.Add(30);
            clipLens.Add(10);
        }
    }
    clipRows.Add(60);
    clipCols.Add(0);
    clipLens.Add(4);
    var clipped = MatchRuns(80, 60, clipRows.ToArray(), clipCols.ToArray(), clipLens.ToArray());
    if (Operators.HoleCount(clipped)[0] != 1 || Math.Abs(Operators.HoleRatio(clipped)[0] - 100.0 / 900.0) > 1e-12)
        throw new InvalidOperationException("越界行程裁切後仍應能數洞");
    try
    {
        Operators.HoleCount(Array.Empty<Region>());
        throw new InvalidOperationException("空清單應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.HoleRegion(empty);
        throw new InvalidOperationException("空物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.FillObject(new[] { frame, SplitRect(40, 20, 0, 0, 3, 3) });
        throw new InvalidOperationException("尺寸不同應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectHoled(parts, -1);
        throw new InvalidOperationException("負的 MinCount 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectHoleRatio(parts, -0.1);
        throw new InvalidOperationException("負的 MinRatio 應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionWindow()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("找不到 vizion_core，無法比對原生方框");
    var inbox = SplitRect(80, 60, 22, 22, 31, 31);
    var cross = SplitRect(80, 60, 10, 30, 29, 39);
    var far = SplitRect(80, 60, 45, 45, 54, 54);
    Region[] parts = { inbox, cross, far };
    var pixel = new Region(8, 8, new[] { 3 }, new[] { 3 }, new[] { 1 });
    var line = new Region(10, 10, new[] { 4 }, new[] { 2 }, new[] { 6 });
    var diag = new Region(80, 60, new[] { 10 }, new[] { 10 }, new[] { 1 });
    var edge = new Region(80, 60, new[] { 20 }, new[] { 20 }, new[] { 1 });
    var empty = new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedIn = Operators.WindowInside(parts, 20, 20, 39, 39);
    double[] managedOut = Operators.WindowOutside(parts, 20, 20, 39, 39);
    double[] managedRatio = Operators.WindowRatio(parts, 20, 20, 39, 39);
    double[] managedDepth = Operators.WindowDepth(parts, 20, 20, 39, 39);
    double[] managedCity = Operators.WindowDepth(parts, 20, 20, 39, 39, "city-block");
    Region[] managedOverflow = Operators.OverflowRegion(parts, 20, 20, 39, 39);
    Region[] managedInside = Operators.SelectInside(parts, 20, 20, 39, 39);
    Region[] managedOutside = Operators.SelectOutside(parts, 20, 20, 39, 39);
    Region[] managedCross = Operators.SelectCrossing(parts, 20, 20, 39, 39);
    NativeCore.UseNative = true;
    double[] nativeIn = Operators.WindowInside(parts, 20, 20, 39, 39);
    double[] nativeOut = Operators.WindowOutside(parts, 20, 20, 39, 39);
    double[] nativeRatio = Operators.WindowRatio(parts, 20, 20, 39, 39);
    double[] nativeDepth = Operators.WindowDepth(parts, 20, 20, 39, 39);
    double[] nativeCity = Operators.WindowDepth(parts, 20, 20, 39, 39, "'city-block'");
    Region[] nativeOverflow = Operators.OverflowRegion(parts, 20, 20, 39, 39);
    Region[] nativeInside = Operators.SelectInside(parts, 20, 20, 39, 39);
    Region[] nativeOutside = Operators.SelectOutside(parts, 20, 20, 39, 39);
    Region[] nativeCross = Operators.SelectCrossing(parts, 20, 20, 39, 39);
    NativeCore.UseNative = previous;
    if (!managedIn.SequenceEqual(nativeIn) || !managedOut.SequenceEqual(nativeOut) || !managedDepth.SequenceEqual(nativeDepth) || !managedCity.SequenceEqual(nativeCity))
        throw new InvalidOperationException("方框數字和後備不同");
    for (int i = 0; i < nativeRatio.Length; i++)
    {
        if (Math.Abs(managedRatio[i] - nativeRatio[i]) > 1e-12)
            throw new InvalidOperationException("方框比例和後備不同");
    }
    SameObjects(managedOverflow, nativeOverflow, "跑出方框後備");
    SameObjects(managedInside, nativeInside, "整個在裡面後備");
    SameObjects(managedOutside, nativeOutside, "整個在外面後備");
    SameObjects(managedCross, nativeCross, "跨邊後備");
    if (nativeIn[0] != 100 || nativeIn[1] != 100 || nativeIn[2] != 0)
        throw new InvalidOperationException("window_inside 和 Python 不同");
    if (nativeOut[0] != 0 || nativeOut[1] != 100 || nativeOut[2] != 100)
        throw new InvalidOperationException("window_outside 和 Python 不同");
    if (nativeRatio[0] != 1 || Math.Abs(nativeRatio[1] - 0.5) > 1e-12 || nativeRatio[2] != 0)
        throw new InvalidOperationException("window_ratio 和 Python 不同");
    if (nativeDepth[0] != 0 || nativeDepth[1] != 10 || nativeDepth[2] != 15)
        throw new InvalidOperationException("chessboard 深度和 Python 不同");
    if (nativeCity[1] != 10 || nativeCity[2] != 30)
        throw new InvalidOperationException("city-block 深度和 Python 不同");
    if (nativeOverflow.Length != 2 || nativeOverflow[0].Area != 100 || nativeOverflow[1].Area != 100)
        throw new InvalidOperationException("overflow_region 個數和 Python 不同");
    var overFirst = Operators.AreaCenterOf(nativeOverflow[0])[0];
    var overSecond = Operators.AreaCenterOf(nativeOverflow[1])[0];
    if (Math.Abs(overFirst.Row - 14.5) > 1e-9 || Math.Abs(overFirst.Column - 34.5) > 1e-9)
        throw new InvalidOperationException("第一塊跑出去的中心和 Python 不同");
    if (Math.Abs(overSecond.Row - 49.5) > 1e-9)
        throw new InvalidOperationException("第二塊跑出去的中心和 Python 不同");
    if (nativeInside.Length != 1 || nativeInside[0].Area != 100)
        throw new InvalidOperationException("select_inside 和 Python 不同");
    var insideCenter = Operators.AreaCenterOf(nativeInside[0])[0];
    if (Math.Abs(insideCenter.Row - 26.5) > 1e-9 || Math.Abs(insideCenter.Column - 26.5) > 1e-9)
        throw new InvalidOperationException("裡面物件中心和 Python 不同");
    if (nativeOutside.Length != 1 || nativeOutside[0].Area != 100 || Math.Abs(Operators.AreaCenterOf(nativeOutside[0])[0].Row - 49.5) > 1e-9)
        throw new InvalidOperationException("select_outside 和 Python 不同");
    if (nativeCross.Length != 1 || nativeCross[0].Area != 200)
        throw new InvalidOperationException("select_crossing 和 Python 不同");
    var crossCenter = Operators.AreaCenterOf(nativeCross[0])[0];
    if (Math.Abs(crossCenter.Row - 19.5) > 1e-9 || Math.Abs(crossCenter.Column - 34.5) > 1e-9)
        throw new InvalidOperationException("跨邊物件中心和 Python 不同");
    if (Operators.WindowInside(pixel, 3, 3, 3, 3)[0] != 1 || Operators.WindowDepth(pixel, 0, 0, 2, 2)[0] != 1)
        throw new InvalidOperationException("單點的方框結果和預期不同");
    if (Operators.WindowInside(line, 4, 4, 4, 6)[0] != 3 || Operators.WindowOutside(line, 4, 4, 4, 6)[0] != 3 || Operators.WindowDepth(line, 4, 4, 4, 6)[0] != 2)
        throw new InvalidOperationException("細線跨邊的結果和預期不同");
    if (Operators.WindowDepth(diag, 20, 20, 39, 39)[0] != 10 || Operators.WindowDepth(diag, 20, 20, 39, 39, "city-block")[0] != 20)
        throw new InvalidOperationException("斜向跑出去的距離和 Python 不同");
    if (Operators.WindowInside(edge, 20, 20, 39, 39)[0] != 1 || Operators.SelectInside(edge, 20, 20, 39, 39).Length != 1)
        throw new InvalidOperationException("方框的邊應算在裡面");
    if (Operators.WindowDepth(pixel, -10, -10, -5, -5)[0] != 8)
        throw new InvalidOperationException("方框在畫布外時仍應能量距離");
    if (Operators.WindowInside(edge, 20.5, 20, 39, 39)[0] != 1 || Operators.WindowInside(edge, 21.5, 20, 39, 39)[0] != 0)
        throw new InvalidOperationException("方框座標應依 Python round 取偶數");
    var clipRows = new List<int> { -1 };
    var clipCols = new List<int> { 0 };
    var clipLens = new List<int> { 4 };
    for (int row = 22; row <= 31; row++)
    {
        clipRows.Add(row);
        clipCols.Add(22);
        clipLens.Add(10);
    }
    clipRows.Add(60);
    clipCols.Add(0);
    clipLens.Add(4);
    var clipped = MatchRuns(80, 60, clipRows.ToArray(), clipCols.ToArray(), clipLens.ToArray());
    if (Operators.WindowInside(clipped, 20, 20, 39, 39)[0] != 100 || Operators.WindowOutside(clipped, 20, 20, 39, 39)[0] != 0)
        throw new InvalidOperationException("越界行程裁切後仍應能量方框");
    try
    {
        Operators.WindowInside(Array.Empty<Region>(), 20, 20, 39, 39);
        throw new InvalidOperationException("空清單應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.OverflowRegion(empty, 20, 20, 39, 39);
        throw new InvalidOperationException("空物件應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.SelectInside(new[] { inbox, SplitRect(40, 20, 0, 0, 3, 3) }, 20, 20, 39, 39);
        throw new InvalidOperationException("尺寸不同應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.WindowInside(parts, 39, 20, 20, 39);
        throw new InvalidOperationException("上下顛倒的方框應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.WindowDepth(parts, 20, 20, 39, 39, "euclidean");
        throw new InvalidOperationException("無效 Metric 應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionFill()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("找不到 vizion_core，無法比對原生填色");
    var block = SplitRect(8, 8, 0, 0, 2, 2);
    var other = SplitRect(8, 8, 4, 4, 5, 5);
    Region[] parts = { block, other };
    var empty = new Region(8, 8, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var noisy = new Region(6, 6, new[] { 0, 3, 3, 4, 4 }, new[] { 0, 3, 4, 3, 4 }, new[] { 1, 1, 1, 1, 1 });
    var diag = new Region(5, 5, new[] { 1, 2 }, new[] { 1, 2 }, new[] { 1, 1 });
    var pixel = new Region(4, 4, new[] { 1 }, new[] { 1 }, new[] { 1 });
    var line = new Region(6, 4, new[] { 2 }, new[] { 1 }, new[] { 4 });
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedHit = Operators.TestRegionPoints(parts, new[] { 1.0, 5.0, 4.4, -0.4 }, new[] { 1.0, 5.0, 4.4, 7.0 });
    Region managedPoly = Operators.GenRegionPolygonFilled(new[] { 1.0, 1.0, 4.0, 4.0 }, new[] { 1.0, 5.0, 5.0, 1.0 });
    Region managedHalf = Operators.GenRegionPolygonFilled(new[] { 1.5, 1.5, 4.5, 4.5 }, new[] { 1.5, 4.5, 4.5, 1.5 });
    Region[] managedBox = Operators.GenRegionPolygonXld(new[]
    {
        new[] { new EdgePoint(0, 0), new EdgePoint(0, 4), new EdgePoint(4, 4), new EdgePoint(4, 0), new EdgePoint(0, 0) },
    }, 5, 5);
    Region[] managedClean = Operators.RemoveNoiseRegion(noisy, "n_4");
    Region[] managedDiag4 = Operators.RemoveNoiseRegion(diag, "'n_4'");
    Region[] managedDiag8 = Operators.RemoveNoiseRegion(diag, "n_8");
    Region managedLine = Operators.GenRegionHline(Math.PI / 2, 2, 4, 5);
    Region managedVert = Operators.GenRegionHline(0, 1, 4, 5);
    NativeCore.UseNative = true;
    double[] nativeHit = Operators.TestRegionPoints(parts, new[] { 1.0, 5.0, 4.4, -0.4 }, new[] { 1.0, 5.0, 4.4, 7.0 });
    Region nativePoly = Operators.GenRegionPolygonFilled(new[] { 1.0, 1.0, 4.0, 4.0 }, new[] { 1.0, 5.0, 5.0, 1.0 });
    Region nativeHalf = Operators.GenRegionPolygonFilled(new[] { 1.5, 1.5, 4.5, 4.5 }, new[] { 1.5, 4.5, 4.5, 1.5 });
    Region[] nativeBox = Operators.GenRegionPolygonXld(new[]
    {
        new[] { new EdgePoint(0, 0), new EdgePoint(0, 4), new EdgePoint(4, 4), new EdgePoint(4, 0), new EdgePoint(0, 0) },
    }, 5, 5);
    Region[] nativeClean = Operators.RemoveNoiseRegion(noisy, "n_4");
    Region[] nativeDiag4 = Operators.RemoveNoiseRegion(diag, "n_4");
    Region[] nativeDiag8 = Operators.RemoveNoiseRegion(diag, "n_8");
    Region nativeLine = Operators.GenRegionHline(Math.PI / 2, 2, 4, 5);
    Region nativeVert = Operators.GenRegionHline(0, 1, 4, 5);
    NativeCore.UseNative = previous;
    if (!managedHit.SequenceEqual(nativeHit))
        throw new InvalidOperationException("點測試和後備不同");
    SameRegion(managedPoly, nativePoly, "多邊形後備");
    SameRegion(managedHalf, nativeHalf, "半格多邊形後備");
    SameObjects(managedBox, nativeBox, "輪廓填滿後備");
    SameObjects(managedClean, nativeClean, "去雜點後備");
    SameObjects(managedDiag4, nativeDiag4, "斜角 n_4 後備");
    SameObjects(managedDiag8, nativeDiag8, "斜角 n_8 後備");
    SameRegion(managedLine, nativeLine, "水平線後備");
    SameRegion(managedVert, nativeVert, "垂直線後備");
    if (nativeHit.Length != 4 || nativeHit[0] != 1 || nativeHit[1] != 1 || nativeHit[2] != 1 || nativeHit[3] != 0)
        throw new InvalidOperationException("test_region_points 和 Python 不同");
    if (nativePoly.Area != 20 || nativePoly.Width != 640 || nativePoly.Height != 480)
        throw new InvalidOperationException("gen_region_polygon_filled 面積和 Python 不同");
    if (Operators.Contains(nativePoly, 1, 1) != 1 || Operators.Contains(nativePoly, 4, 5) != 1 || Operators.Contains(nativePoly, 0, 0) != 0 || Operators.Contains(nativePoly, 5, 5) != 0)
        throw new InvalidOperationException("填滿矩形的像素和 OpenCV 不同");
    if (nativeHalf.Area != 9 || Operators.Contains(nativeHalf, 2, 2) != 1 || Operators.Contains(nativeHalf, 4, 4) != 1)
        throw new InvalidOperationException("一半座標應依 Python round 取偶數");
    if (nativeBox.Length != 1 || nativeBox[0].Area != 25)
        throw new InvalidOperationException("gen_region_polygon_xld 面積和 Python 不同");
    if (nativeClean.Length != 1 || nativeClean[0].Area != 4)
        throw new InvalidOperationException("remove_noise_region 面積和 Python 不同");
    if (nativeDiag4.Length != 0 || nativeDiag8.Length != 1 || nativeDiag8[0].Area != 2)
        throw new InvalidOperationException("斜角鄰居的去雜點和 Python 不同");
    if (nativeLine.Area != 4 || nativeLine.Rows.Length != 1 || nativeLine.Rows[0] != 2 || nativeLine.Lengths[0] != 4)
        throw new InvalidOperationException("gen_region_hline 和 Python 不同");
    if (nativeVert.Area != 5)
        throw new InvalidOperationException("垂直線面積和 Python 不同");
    if (Operators.TestRegionPoints(empty, new[] { 0.0 }, new[] { 0.0 })[0] != 0)
        throw new InvalidOperationException("空區域的點應是 0");
    if (Operators.RemoveNoiseRegion(pixel, "n_4").Length != 0 || Operators.RemoveNoiseRegion(pixel, "n_8").Length != 0)
        throw new InvalidOperationException("單點應被當成雜點刪掉");
    if (Operators.RemoveNoiseRegion(line, "n_4")[0].Area != 4)
        throw new InvalidOperationException("細線的端點有鄰居，應留下");
    Region grown = Operators.GenRegionPolygonFilled(new[] { 1.0, 1.0, 500.0 }, new[] { 1.0, 700.0, 10.0 });
    if (grown.Width < 701 || grown.Height < 501)
        throw new InvalidOperationException("多邊形超出預設畫布時應加大");
    Region[] skipped = Operators.GenRegionPolygonXld(new[]
    {
        new[] { new EdgePoint(0, 0), new EdgePoint(1, 1) },
        new[] { new EdgePoint(0, 0), new EdgePoint(0, 2), new EdgePoint(2, 2), new EdgePoint(2, 0) },
    }, 4, 4);
    if (skipped.Length != 1 || skipped[0].Area != 9)
        throw new InvalidOperationException("少於三點的輪廓應略過");
    Region far = Operators.GenRegionHline(Math.PI / 2, 20, 4, 5);
    if (far.Area != 0)
        throw new InvalidOperationException("直線完全在畫布外應是空區域");
    try
    {
        Operators.TestRegionPoints(block, Array.Empty<double>(), Array.Empty<double>());
        throw new InvalidOperationException("空點列應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.TestRegionPoints(block, new[] { 1.0 }, new[] { 1.0, 2.0 });
        throw new InvalidOperationException("列和行長度不同應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GenRegionPolygonFilled(new[] { 1.0, 2.0 }, new[] { 1.0, 2.0 });
        throw new InvalidOperationException("少於三點應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GenRegionPolygonFilled(new[] { -1.0, 1.0, 2.0 }, new[] { 0.0, 1.0, 0.0 });
        throw new InvalidOperationException("負座標應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GenRegionPolygonXld(Array.Empty<EdgePoint[]>(), 5, 5);
        throw new InvalidOperationException("空輪廓應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.RemoveNoiseRegion(noisy, "n_6");
        throw new InvalidOperationException("無效 Type 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GenRegionHline(0, 1, 0, 5);
        throw new InvalidOperationException("寬度 0 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.TestRegionPoints(block, new[] { double.NaN }, new[] { 1.0 });
        throw new InvalidOperationException("非數字座標應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareRegionGeom(Region block)
{
    bool previous = NativeCore.UseNative;
    double[] identity = { 1, 0, 0, 0, 1, 0 };
    NativeCore.UseNative = false;
    Region[] managedAffine = Operators.AffineTransRegion(new[] { block }, identity, "nearest_neighbor");
    Region[] managedClip = Operators.ClipRegion(new[] { block }, 2, 2, 4, 6);
    Region managedPoints = Operators.GenRegionPoints(new[] { 3, 3 }, new[] { 4, 5 });
    NativeCore.UseNative = true;
    Region[] nativeAffine = Operators.AffineTransRegion(new[] { block }, identity, "nearest_neighbor");
    Region[] nativeClip = Operators.ClipRegion(new[] { block }, 2, 2, 4, 6);
    Region nativePoints = Operators.GenRegionPoints(new[] { 3, 3 }, new[] { 4, 5 });
    NativeCore.UseNative = previous;
    SameRegion(managedAffine[0], nativeAffine[0], "仿射後備");
    SameRegion(managedClip[0], nativeClip[0], "裁切後備");
    SameRegion(managedPoints, nativePoints, "點區域後備");
    double[] shift = { 1, 0, 1, 0, 1, 0 };
    NativeCore.UseNative = false;
    Region[] managedShift = Operators.AffineTransRegion(new[] { block }, shift, "nearest_neighbor");
    Region managedRect2 = Operators.GenRectangle2(3, 3, 0, 2, 1);
    Region managedLine = Operators.GenRegionLine(0, 0, 0, 4);
    Region[] managedTranspose = Operators.TransposeRegion(block, 0, 0);
    Region[] managedGrid = Operators.GenGridRegion(2, 2, "lines", 5, 5);
    Region managedRuns = Operators.GenRegionRuns(new[] { 1 }, new[] { 1 }, new[] { 3 });
    int[] managedInside = Operators.TestRegionPoint(block, new[] { 3.0, 0.0 }, new[] { 3.0, 0.0 });
    Operators.InnerCircle(block, out int managedRow, out int managedCol, out double managedRadius);
    NativeCore.UseNative = true;
    Region[] nativeShift = Operators.AffineTransRegion(new[] { block }, shift, "nearest_neighbor");
    Region nativeRect2 = Operators.GenRectangle2(3, 3, 0, 2, 1);
    Region nativeLine = Operators.GenRegionLine(0, 0, 0, 4);
    Region[] nativeTranspose = Operators.TransposeRegion(block, 0, 0);
    Region[] nativeGrid = Operators.GenGridRegion(2, 2, "lines", 5, 5);
    Region nativeRuns = Operators.GenRegionRuns(new[] { 1 }, new[] { 1 }, new[] { 3 });
    int[] nativeInside = Operators.TestRegionPoint(block, new[] { 3.0, 0.0 }, new[] { 3.0, 0.0 });
    Operators.InnerCircle(block, out int nativeRow, out int nativeCol, out double nativeRadius);
    NativeCore.UseNative = previous;
    SameRegion(managedShift[0], nativeShift[0], "仿射平移後備");
    if (nativeShift[0].Rows[0] != block.Rows[0] + 1)
        throw new InvalidOperationException("仿射平移方向不對");
    SameRegion(managedRect2, nativeRect2, "旋轉矩形後備");
    if (nativeRect2.Rows.Length != 3 || nativeRect2.Columns[0] != 1 || nativeRect2.Lengths[0] != 5)
        throw new InvalidOperationException("旋轉矩形和預期不同");
    SameRegion(managedLine, nativeLine, "線段後備");
    if (nativeLine.Rows.Length != 1 || nativeLine.Lengths[0] != 5)
        throw new InvalidOperationException("線段和預期不同");
    SameRegion(managedTranspose[0], nativeTranspose[0], "轉置後備");
    SameRegion(managedGrid[0], nativeGrid[0], "格線後備");
    SameRegion(managedRuns, nativeRuns, "行程產生後備");
    if (managedInside[0] != nativeInside[0] || nativeInside[0] != 1 || nativeInside[1] != 0)
        throw new InvalidOperationException("test_region_point 和預期不同");
    if (managedRow != nativeRow || managedCol != nativeCol)
        throw new InvalidOperationException("inner_circle 圓心和後備不同");
    Region[] relative = Operators.ClipRegionRel(block, 1, 1, 1, 1);
    if (relative.Length != 1 || relative[0].Rows.Length == 0)
        throw new InvalidOperationException("clip_region_rel 和預期不同");
    Operators.GetRegionRuns(block, out int[] runRows, out int[] runBegin, out int[] runEnd);
    if (runRows.Length != block.Rows.Length || runEnd[0] != block.Columns[0] + block.Lengths[0] - 1)
        throw new InvalidOperationException("get_region_runs 和預期不同");
}

static void CompareRegionGenCircle(ImageBuffer canvas)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managed = Operators.Circle(canvas, 4, 4, 2);
    NativeCore.UseNative = true;
    var native = Operators.Circle(canvas, 4, 4, 2);
    NativeCore.UseNative = previous;
    SameRegion(native, managed, "產生圓後備");
}

static void CompareRegionCombine(Region left, Region right, string label)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managed = Operators.Intersection(left, right);
    var managedUnion = Operators.Union(left, right);
    var managedComp = Operators.Complement(right);
    NativeCore.UseNative = true;
    var native = Operators.Intersection(left, right);
    var nativeUnion = Operators.Union(left, right);
    var nativeComp = Operators.Complement(right);
    NativeCore.UseNative = previous;
    SameRegion(native, managed, label + " 後備");
    SameRegion(nativeUnion, managedUnion, label + " 聯集後備");
    SameRegion(nativeComp, managedComp, label + " 補集後備");
}

static void CompareGray(byte[] pixels, int width, int height, int maskHeight, int maskWidth, int radius)
{
    bool previous = NativeCore.UseNative;
    var image = ImageBuffer.Gray(width, height, pixels);
    NativeCore.UseNative = false;
    var managed = Operators.GrayErosion(image, maskHeight, maskWidth);
    var managedCircle = Operators.GrayDilationCircle(image, radius);
    NativeCore.UseNative = true;
    var native = Operators.GrayErosion(image, maskHeight, maskWidth);
    var nativeCircle = Operators.GrayDilationCircle(image, radius);
    NativeCore.UseNative = previous;
    if (!managed.Pixels.AsSpan().SequenceEqual(native.Pixels) || !managedCircle.Pixels.AsSpan().SequenceEqual(nativeCircle.Pixels))
        throw new InvalidOperationException("灰階型態學和 C# 後備不同");
}

static void CompareRegion(Region region, int width, int height, double radius)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managed = Operators.ErodeRectangle(region, width, height);
    var managedDisk = Operators.DilateCircle(region, radius);
    var managedOpen = Operators.OpenRectangle(region, width, height);
    NativeCore.UseNative = true;
    var native = Operators.ErodeRectangle(region, width, height);
    var nativeDisk = Operators.DilateCircle(region, radius);
    var nativeOpen = Operators.OpenRectangle(region, width, height);
    NativeCore.UseNative = previous;
    SameRegion(native, managed, "矩形侵蝕後備");
    SameRegion(nativeDisk, managedDisk, "圓形膨脹後備");
    SameRegion(nativeOpen, managedOpen, "開運算後備");
}

static void CompareRank(Region region)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managed = Operators.RankRegion(region, 4, 3, 5);
    var managedBorder = Operators.Boundary(region, "inner");
    NativeCore.UseNative = true;
    var native = Operators.RankRegion(region, 4, 3, 5);
    var nativeBorder = Operators.Boundary(region, "inner");
    NativeCore.UseNative = previous;
    SameRegion(native, managed, "排序濾波後備");
    SameRegion(nativeBorder, managedBorder, "邊界後備");
}

static void ConnectionNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    CompareConnection(new Region(8, 8, new[] { 0, 1 }, new[] { 0, 1 }, new[] { 1, 1 }), 1, "斜角");
    CompareConnection(new Region(8, 8, new[] { 0, 1 }, new[] { 0, 2 }, new[] { 1, 1 }), 1, "隔開");
    CompareConnection(new Region(10, 8, new[] { 1, 2, 3 }, new[] { 2, 2, 2 }, new[] { 4, 4, 4 }), 1, "方塊");
    CompareConnection(new Region(6, 6, new[] { 1, 0 }, new[] { 0, 0 }, new[] { 1, 1 }), 1, "未排序");
    var apart = new Region(4, 30, new[] { 0, 0 }, new[] { 0, 8 }, new[] { 1, 1 });
    CompareConnection(apart, 1, "同一列");
    CompareConnection(apart, 20, "距離合併");
    var block = new Region(10, 8, new[] { 1, 2, 3 }, new[] { 2, 2, 2 }, new[] { 4, 4, 4 });
    CompareFeatures(block, "方塊");
    var center = Operators.AreaCenterOf(block)[0];
    var box = Operators.Bounds(block)[0];
    if (center.Area != 12 || Math.Abs(center.Row - 2) > 1e-9 || Math.Abs(center.Column - 3.5) > 1e-9)
        throw new InvalidOperationException($"方塊中心不對 {center.Area} {center.Row} {center.Column}");
    if (box.Row1 != 1 || box.Column1 != 2 || box.Row2 != 3 || box.Column2 != 5)
        throw new InvalidOperationException("方塊外接框不對");

    var rows = new List<int>();
    var columns = new List<int>();
    var lengths = new List<int>();
    for (int row = 0; row < 400; row++)
    {
        for (int column = 0; column < 400; column++)
        {
            if (((row * 3 + column) & 3) != 0)
                continue;
            rows.Add(row);
            columns.Add(column);
            lengths.Add(1);
        }
    }
    var scattered = new Region(400, 400, rows.ToArray(), columns.ToArray(), lengths.ToArray());
    CompareConnection(scattered, 1, "散點");
    CompareFeatures(scattered, "散點");
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = true;
    Operators.Connection(scattered);
    Operators.AreaCenterOf(scattered);
    Operators.Bounds(scattered);
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 8; i++)
        Operators.Connection(scattered);
    watch.Stop();
    double nativeConnection = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = false;
    Operators.Connection(scattered);
    watch.Restart();
    for (int i = 0; i < 8; i++)
        Operators.Connection(scattered);
    watch.Stop();
    double managedConnection = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = true;
    watch.Restart();
    for (int i = 0; i < 20; i++)
    {
        Operators.AreaCenterOf(scattered);
        Operators.Bounds(scattered);
    }
    watch.Stop();
    double nativeFeatures = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = false;
    watch.Restart();
    for (int i = 0; i < 20; i++)
    {
        Operators.AreaCenterOf(scattered);
        Operators.Bounds(scattered);
    }
    watch.Stop();
    double managedFeatures = watch.Elapsed.TotalMilliseconds;
    NativeCore.UseNative = previous;
    Console.WriteLine("連通與區域特徵檢查通過");
    Console.WriteLine($"散點 {rows.Count} 段共 8 次：原生 {nativeConnection:0.0} ms，C# {managedConnection:0.0} ms，加速 {managedConnection / nativeConnection:0.0} 倍");
    Console.WriteLine($"面積與外接框 20 次：原生 {nativeFeatures:0.0} ms，C# {managedFeatures:0.0} ms，加速 {managedFeatures / nativeFeatures:0.0} 倍");
}

static void CompareConnection(Region region, double distance, string label)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managed = Operators.Connection(region, distance);
    NativeCore.UseNative = true;
    var native = Operators.Connection(region, distance);
    NativeCore.UseNative = previous;
    if (native.Length != managed.Length)
        throw new InvalidOperationException($"{label} 連通 {native.Length} 個，C# {managed.Length} 個");
    for (int i = 0; i < managed.Length; i++)
        SameRegion(native[i], managed[i], label + " " + i);
}

static void CompareFeatures(Region region, string label)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managedCenter = Operators.AreaCenterOf(region);
    var managedBounds = Operators.Bounds(region);
    NativeCore.UseNative = true;
    var nativeCenter = Operators.AreaCenterOf(region);
    var nativeBounds = Operators.Bounds(region);
    NativeCore.UseNative = previous;
    if (nativeCenter.Length != managedCenter.Length || nativeBounds.Length != managedBounds.Length)
        throw new InvalidOperationException(label + " 特徵個數不同");
    for (int i = 0; i < managedCenter.Length; i++)
    {
        if (nativeCenter[i].Area != managedCenter[i].Area
            || Math.Abs(nativeCenter[i].Row - managedCenter[i].Row) > 1e-9
            || Math.Abs(nativeCenter[i].Column - managedCenter[i].Column) > 1e-9)
            throw new InvalidOperationException(label + " 面積或中心不同");
    }
    for (int i = 0; i < managedBounds.Length; i++)
    {
        if (nativeBounds[i].Row1 != managedBounds[i].Row1 || nativeBounds[i].Column1 != managedBounds[i].Column1
            || nativeBounds[i].Row2 != managedBounds[i].Row2 || nativeBounds[i].Column2 != managedBounds[i].Column2)
            throw new InvalidOperationException(label + " 外接框不同");
    }
}

static void ThresholdNativeCheck()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var pixels = new byte[48 * 6];
    for (int i = 0; i < pixels.Length; i++)
        pixels[i] = (byte)(i % 5 == 0 ? 0 : (i % 17 == 0 ? 128 : 255));
    pixels[31] = 180;
    pixels[32] = 180;
    pixels[33] = 10;
    SameRegion(Operators.Threshold(ImageBuffer.Gray(48, 6, pixels), 100, 255), ReferenceThreshold(pixels, 48, 6, 100, 255), "48x6");
    SameRegion(Operators.Threshold(ImageBuffer.Gray(48, 6, pixels), -3, 400), ReferenceThreshold(pixels, 48, 6, -3, 400), "超出範圍");
    SameRegion(Operators.Threshold(ImageBuffer.Gray(48, 6, pixels), 9, 4), ReferenceThreshold(pixels, 48, 6, 9, 4), "空門檻");
    var wide = new byte[33];
    for (int i = 0; i < wide.Length; i++)
        wide[i] = (byte)(i >= 30 ? 200 : 0);
    SameRegion(Operators.Threshold(ImageBuffer.Gray(33, 1, wide), 128, 255), ReferenceThreshold(wide, 33, 1, 128, 255), "跨 32");
    var image = ImageBuffer.Gray(48, 6, pixels);
    var domain = Operators.Rectangle(image, 1, 2, 4, 40);
    var reduced = Operators.ReduceDomain(image, domain);
    SameRegion(Operators.Threshold(reduced, 100, 255), Operators.Intersection(ReferenceThreshold(pixels, 48, 6, 100, 255), domain), "定義域");

    const int benchWidth = 1920;
    const int benchHeight = 1080;
    var bench = new byte[benchWidth * benchHeight];
    for (int i = 0; i < bench.Length; i++)
        bench[i] = 30;
    for (int row = 120; row < 460; row++)
    {
        int offset = row * benchWidth;
        for (int column = 240; column < 1100; column++)
            bench[offset + column] = 180;
    }
    var benchImage = ImageBuffer.Gray(benchWidth, benchHeight, bench);
    SameRegion(Operators.Threshold(benchImage, 40, 200), ReferenceThreshold(bench, benchWidth, benchHeight, 40, 200), "1080p");
    Operators.Threshold(benchImage, 40, 200);
    ReferenceThreshold(bench, benchWidth, benchHeight, 40, 200);
    var watch = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < 20; i++)
        Operators.Threshold(benchImage, 40, 200);
    watch.Stop();
    double nativeMs = watch.Elapsed.TotalMilliseconds;
    watch.Restart();
    for (int i = 0; i < 20; i++)
        ReferenceThreshold(bench, benchWidth, benchHeight, 40, 200);
    watch.Stop();
    double managedMs = watch.Elapsed.TotalMilliseconds;
    string kind = (NativeCore.CpuFlags & 4) != 0 ? "AVX2" : (NativeCore.CpuFlags & 8) != 0 ? "SSE2" : "純 C";
    double ratio = managedMs / nativeMs;
    Console.WriteLine("閾值原生檢查通過");
    Console.WriteLine($"1920x1080 共 20 次：原生 {kind} {nativeMs:0.0} ms，C# {managedMs:0.0} ms，加速 {ratio:0.0} 倍");
}

static Region ReferenceThreshold(byte[] gray, int width, int height, int minGray, int maxGray)
{
    if (minGray > maxGray)
        return new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var rows = new List<int>();
    var columns = new List<int>();
    var lengths = new List<int>();
    for (int row = 0; row < height; row++)
    {
        int offset = row * width;
        int column = 0;
        while (column < width)
        {
            if (gray[offset + column] < minGray || gray[offset + column] > maxGray)
            {
                column++;
                continue;
            }
            int start = column;
            column++;
            while (column < width && gray[offset + column] >= minGray && gray[offset + column] <= maxGray)
                column++;
            rows.Add(row);
            columns.Add(start);
            lengths.Add(column - start);
        }
    }
    return new Region(width, height, rows.ToArray(), columns.ToArray(), lengths.ToArray());
}

static void CompareRegionLast()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("找不到 vizion_core，無法比對原生區域收尾算子");
    var wide = SplitRect(5, 3, 0, 0, 2, 4);
    var tall = SplitRect(3, 5, 0, 0, 4, 2);
    var empty = new Region(4, 4, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var pixel = new Region(3, 3, new[] { 1 }, new[] { 1 }, new[] { 1 });
    var block = SplitRect(4, 4, 0, 0, 3, 3);
    var tiny = SplitRect(4, 4, 0, 0, 1, 1);
    var left = SplitRect(12, 8, 1, 1, 2, 2);
    var right = SplitRect(12, 8, 1, 7, 4, 10);
    Region joined = Operators.Union(left, right);
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    Region managedRandom = Operators.GenRandomRegion(10, 10, 25);
    Region managedZero = Operators.GenRandomRegion(4, 3, 0);
    double[] managedThick = Operators.GetRegionThickness(new[] { wide, tall, empty, pixel });
    Region managedHisto = Operators.GenRegionHisto(new[] { 0.0, 0.0, 4.0 }, 0, 0, 1);
    Region managedHalf = Operators.GenRegionHisto(new[] { 1.0, 2.0, 3.0 }, 0, 0, 1.5);
    Region[] managedRects = Operators.GenRandomRegions("rectangle", 2, 2, 2, 2, 0, 2);
    Region managedHam = Operators.HammingChangeRegion(block, 3);
    Operators.GetRegionChain(tiny, out int managedRow, out int managedCol, out int[] managedChain);
    Operators.GetRegionChain(pixel, out int managedPixRow, out int managedPixCol, out int[] managedPixChain);
    Operators.GetRegionChain(joined, out int managedJoinRow, out int managedJoinCol, out int[] managedJoinChain);
    NativeCore.UseNative = true;
    Region nativeRandom = Operators.GenRandomRegion(10, 10, 25);
    Region nativeZero = Operators.GenRandomRegion(4, 3, 0);
    double[] nativeThick = Operators.GetRegionThickness(new[] { wide, tall, empty, pixel });
    Region nativeHisto = Operators.GenRegionHisto(new[] { 0.0, 0.0, 4.0 }, 0, 0, 1);
    Region nativeHalf = Operators.GenRegionHisto(new[] { 1.0, 2.0, 3.0 }, 0, 0, 1.5);
    Region[] nativeRects = Operators.GenRandomRegions("'rectangle'", 2, 2, 2, 2, 0, 2);
    Region nativeHam = Operators.HammingChangeRegion(block, 3);
    Operators.GetRegionChain(tiny, out int nativeRow, out int nativeCol, out int[] nativeChain);
    Operators.GetRegionChain(pixel, out int nativePixRow, out int nativePixCol, out int[] nativePixChain);
    Operators.GetRegionChain(joined, out int nativeJoinRow, out int nativeJoinCol, out int[] nativeJoinChain);
    NativeCore.UseNative = previous;
    SameRegion(managedRandom, nativeRandom, "隨機區域後備");
    SameRegion(managedZero, nativeZero, "零百分比後備");
    if (!managedThick.SequenceEqual(nativeThick))
        throw new InvalidOperationException("厚度和後備不同");
    SameRegion(managedHisto, nativeHisto, "直方圖柱後備");
    SameRegion(managedHalf, nativeHalf, "半格直方圖後備");
    SameObjects(managedRects, nativeRects, "矩形列後備");
    SameRegion(managedHam, nativeHam, "漢明刪點後備");
    if (managedRow != nativeRow || managedCol != nativeCol || !managedChain.SequenceEqual(nativeChain))
        throw new InvalidOperationException("鏈碼和後備不同");
    if (managedPixRow != nativePixRow || managedPixCol != nativePixCol || !managedPixChain.SequenceEqual(nativePixChain))
        throw new InvalidOperationException("單點鏈碼和後備不同");
    if (managedJoinRow != nativeJoinRow || managedJoinCol != nativeJoinCol || !managedJoinChain.SequenceEqual(nativeJoinChain))
        throw new InvalidOperationException("多塊鏈碼和後備不同");
    int[] chosen = { 71, 8, 31, 81, 65, 15, 96, 41, 20, 46, 29, 23, 82, 84, 38, 16, 90, 73, 88, 99, 86, 91, 4, 10, 76 };
    if (nativeRandom.Area != 25 || nativeRandom.Width != 10 || nativeRandom.Height != 10)
        throw new InvalidOperationException("gen_random_region 面積和 Python 不同");
    foreach (int at in chosen)
    {
        if (Operators.Contains(nativeRandom, at / 10, at % 10) != 1)
            throw new InvalidOperationException("隨機區域的像素和 numpy 排列不同");
    }
    if (nativeZero.Area != 0)
        throw new InvalidOperationException("百分比 0 應是空區域");
    if (nativeThick.Length != 4 || nativeThick[0] != 3 || nativeThick[1] != 3 || nativeThick[2] != 0 || nativeThick[3] != 1)
        throw new InvalidOperationException("get_region_thickness 和 Python 不同");
    if (nativeHisto.Area != 4 || nativeHisto.Width != 3 || nativeHisto.Height != 4 || Operators.Contains(nativeHisto, 0, 2) != 1 || Operators.Contains(nativeHisto, 3, 2) != 1 || Operators.Contains(nativeHisto, 0, 0) != 0)
        throw new InvalidOperationException("gen_region_histo 和 Python 不同");
    if (nativeHalf.Area != 9 || Operators.Contains(nativeHalf, 1, 0) != 1 || Operators.Contains(nativeHalf, 2, 0) != 0)
        throw new InvalidOperationException("直方圖高度應依 Python round 取偶數");
    if (nativeRects.Length != 2 || nativeRects[0].Area != 4 || nativeRects[1].Area != 4 || nativeRects[0].Width != 5 || Operators.Contains(nativeRects[1], 0, 3) != 1 || Operators.Contains(nativeRects[0], 0, 2) != 0)
        throw new InvalidOperationException("gen_random_regions 和 Python 不同");
    if (nativeHam.Area != 13 || Operators.Contains(nativeHam, 0, 0) != 0 || Operators.Contains(nativeHam, 0, 2) != 0 || Operators.Contains(nativeHam, 0, 3) != 1)
        throw new InvalidOperationException("hamming_change_region 和 Python 不同");
    if (nativeRow != 0 || nativeCol != 0 || nativeChain.Length != 4 || nativeChain[0] != 2 || nativeChain[1] != 0 || nativeChain[2] != 6 || nativeChain[3] != 4)
        throw new InvalidOperationException("get_region_chain 和 Python 不同");
    if (nativePixRow != 1 || nativePixCol != 1 || nativePixChain.Length != 0)
        throw new InvalidOperationException("單點應沒有鏈碼");
    if (nativeJoinRow != 1 || nativeJoinCol != 7)
        throw new InvalidOperationException("多塊區域應取 OpenCV 清單的第一條外框");
    try
    {
        Operators.GenRandomRegion(0, 4, 10);
        throw new InvalidOperationException("寬度 0 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GenRandomRegion(4, 4, 120);
        throw new InvalidOperationException("百分比超出範圍應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GenRegionHisto(Array.Empty<double>(), 0, 0, 1);
        throw new InvalidOperationException("空直方圖應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GenRegionHisto(new[] { -1.0 }, 0, 0, 1);
        throw new InvalidOperationException("負直方圖應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GenRegionHisto(new[] { 1.0 }, 0, 0, 0);
        throw new InvalidOperationException("Scale 0 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GenRandomRegions("circle", 2, 2, 2, 2, 0, 1);
        throw new InvalidOperationException("非 rectangle 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.HammingChangeRegion(block, 17);
        throw new InvalidOperationException("Distance 大於面積應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.HammingChangeRegion(block, -1);
        throw new InvalidOperationException("負 Distance 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GetRegionChain(empty, out _, out _, out _);
        throw new InvalidOperationException("空區域鏈碼應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.GetRegionChain(new[] { tiny, pixel }, out _, out _, out _);
        throw new InvalidOperationException("兩個物件的鏈碼應失敗");
    }
    catch (ArgumentException)
    {
    }
}

static void CompareGrayRestore()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var gray = ImageBuffer.Gray(2, 2, new byte[] { 10, 20, 30, 40 });
    var extra = ImageBuffer.Gray(2, 2, new byte[] { 1, 2, 3, 4 });
    var appended = Operators.AppendChannel(gray, extra);
    if (appended.Channels != 2 || appended.Pixels[0] != 10 || appended.Pixels[1] != 1 || appended.Pixels[7] != 4)
        throw new InvalidOperationException("灰階加通道的排列不對");
    if (Operators.CountChannels(appended) != 2 || Operators.AccessChannel(appended, 2).Pixels[3] != 4)
        throw new InvalidOperationException("兩通道的 access_channel 不對");
    var color = ImageBuffer.Bgr(1, 1, new byte[] { 3, 2, 1 });
    var four = Operators.AppendChannel(color, ImageBuffer.Gray(1, 1, new byte[] { 9 }));
    if (four.Channels != 4 || four.Pixels[0] != 3 || four.Pixels[2] != 1 || four.Pixels[3] != 9)
        throw new InvalidOperationException("彩色加通道應保持 BGR 再接灰階");
    try
    {
        Operators.AppendChannel(gray, ImageBuffer.Gray(1, 1, new byte[] { 1 }));
        throw new InvalidOperationException("尺寸不同的加通道應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.AppendChannel(gray, color);
        throw new InvalidOperationException("彩色通道不該被接上");
    }
    catch (ArgumentException)
    {
    }

    var hue = ImageBuffer.Gray(1, 1, new byte[] { 0 });
    var sat = ImageBuffer.Gray(1, 1, new byte[] { 255 });
    var val = ImageBuffer.Gray(1, 1, new byte[] { 255 });
    ImageBuffer[] rgb = Operators.TransToRgb(hue, sat, val, "hsv");
    if (rgb[0].Pixels[0] != 255 || rgb[1].Pixels[0] != 0 || rgb[2].Pixels[0] != 0)
        throw new InvalidOperationException("HSV 0,255,255 應轉成紅");
    ImageBuffer[] lab = Operators.TransToRgb(
        ImageBuffer.Gray(1, 1, new byte[] { 100 }),
        ImageBuffer.Gray(1, 1, new byte[] { 140 }),
        ImageBuffer.Gray(1, 1, new byte[] { 160 }),
        "lab");
    if (lab[0].Pixels[0] != 124 || lab[1].Pixels[0] != 84 || lab[2].Pixels[0] != 40)
        throw new InvalidOperationException("LAB 100,140,160 和 OpenCV 不同");
    ImageBuffer[] yuv = Operators.TransToRgb(
        ImageBuffer.Gray(1, 1, new byte[] { 76 }),
        ImageBuffer.Gray(1, 1, new byte[] { 91 }),
        ImageBuffer.Gray(1, 1, new byte[] { 255 }),
        "yuv");
    if (yuv[0].Pixels[0] != 221 || yuv[1].Pixels[0] != 17 || yuv[2].Pixels[0] != 1)
        throw new InvalidOperationException("YUV 76,91,255 和 OpenCV 不同");
    try
    {
        Operators.TransToRgb(hue, sat, val, "xyz");
        throw new InvalidOperationException("未知色彩空間應失敗");
    }
    catch (ArgumentException)
    {
    }

    var bayer = new byte[64];
    for (int i = 0; i < 64; i++)
        bayer[i] = (byte)((i * 13 + 7) & 255);
    var demosaic = Operators.CfaToRgb(ImageBuffer.Gray(8, 8, bayer), "bayer_rg");
    if (demosaic.Channels != 3 || demosaic.Pixels.Length != 64 * 3)
        throw new InvalidOperationException("cfa_to_rgb 應輸出三通道");
    byte[] expectBayer =
    {
        124, 124, 124, 124, 124, 124, 137, 137, 137, 150, 150, 86, 163, 163, 35, 176, 112, 48, 189, 189, 61, 189, 189, 61,
        124, 124, 124, 124, 124, 124, 137, 137, 137, 150, 150, 86, 163, 163, 35, 176, 112, 48, 189, 189, 61, 189, 189, 61,
        100, 228, 228, 100, 228, 228, 113, 177, 241, 126, 254, 126, 139, 139, 11, 152, 24, 24, 165, 101, 37, 165, 101, 37,
        76, 140, 204, 76, 140, 204, 89, 89, 217, 102, 166, 166, 115, 115, 115, 128, 128, 128, 141, 141, 141, 141, 141, 141,
        52, 180, 180, 52, 180, 180, 65, 129, 193, 78, 206, 206, 91, 155, 219, 104, 232, 232, 117, 117, 245, 117, 117, 245,
        28, 92, 156, 28, 92, 156, 41, 41, 169, 54, 118, 182, 67, 67, 195, 80, 144, 208, 93, 93, 221, 93, 93, 221,
        132, 132, 132, 132, 132, 132, 81, 145, 145, 30, 158, 158, 43, 107, 171, 56, 184, 184, 69, 133, 197, 69, 133, 197,
        132, 132, 132, 132, 132, 132, 81, 145, 145, 30, 158, 158, 43, 107, 171, 56, 184, 184, 69, 133, 197, 69, 133, 197
    };
    if (!demosaic.Pixels.AsSpan().SequenceEqual(expectBayer))
        throw new InvalidOperationException("bayer_rg 的結果和 OpenCV 不同");
    var tinyBayer = Operators.CfaToRgb(ImageBuffer.Gray(2, 2, new byte[] { 1, 2, 3, 4 }), "bayer_rg");
    if (tinyBayer.Pixels.Any(value => value != 0))
        throw new InvalidOperationException("寬或高不超過 2 的 Bayer 應輸出 0");
    CheckBayerPixel(bayer, "bayer_gr", 3, 3, 102, 102, 230);
    CheckBayerPixel(bayer, "bayer_bg", 3, 3, 166, 166, 102);
    CheckBayerPixel(bayer, "bayer_gb", 3, 3, 230, 102, 102);
    try
    {
        Operators.CfaToRgb(color, "bayer_rg");
        throw new InvalidOperationException("彩色 CFA 應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.CfaToRgb(ImageBuffer.Gray(8, 8, bayer), "bayer_xx");
        throw new InvalidOperationException("未知 CFA 應失敗");
    }
    catch (ArgumentException)
    {
    }

    var flat = new byte[16];
    Array.Fill(flat, (byte)80);
    var flatImage = ImageBuffer.Gray(4, 4, flat);
    var hole = new Region(4, 4, new[] { 1, 2 }, new[] { 1, 1 }, new[] { 2, 2 });
    var filled = Operators.HarmonicInterpolation(flatImage, hole);
    if (filled.Pixels[0] != 80 || filled.Pixels[5] < 78 || filled.Pixels[5] > 82)
        throw new InvalidOperationException("平坦圖的 Telea 修補偏離太大");
    var empty = Operators.HarmonicInterpolation(flatImage, new Region(4, 4, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()));
    if (!empty.Pixels.AsSpan().SequenceEqual(flat))
        throw new InvalidOperationException("空區域應複製原圖");
    try
    {
        Operators.HarmonicInterpolation(flatImage, new Region(2, 2, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()));
        throw new InvalidOperationException("尺寸不同的修補應失敗");
    }
    catch (ArgumentException)
    {
    }

    var soft = Operators.BilateralFilter(flatImage, 3, 20);
    if (soft.Pixels.Any(value => value != 80))
        throw new InvalidOperationException("平坦 80 的雙邊濾波應維持 80");
    try
    {
        Operators.BilateralFilter(flatImage, 0, 20);
        throw new InvalidOperationException("sigma 0 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.BilateralFilter(flatImage, double.NaN, 20);
        throw new InvalidOperationException("NaN sigma 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.BilateralFilter(flatImage, double.PositiveInfinity, 20);
        throw new InvalidOperationException("Inf sigma 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.BilateralFilter(flatImage, -3, 20);
        throw new InvalidOperationException("負的 sigma 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    var ramp = new byte[12 * 16];
    for (int y = 0; y < 12; y++)
    {
        for (int x = 0; x < 16; x++)
            ramp[y * 16 + x] = (byte)((y * 17 + x * 29 + 11) & 255);
    }
    var rampSoft = Operators.BilateralFilter(ImageBuffer.Gray(16, 12, ramp), 3, 20);
    if (rampSoft.Pixels[0] != 30 || rampSoft.Pixels[5 * 16 + 7] != 44)
        throw new InvalidOperationException("灰階雙邊濾波和 OpenCV 不同");
    var rampColor = new byte[8 * 10 * 3];
    for (int y = 0; y < 8; y++)
    {
        for (int x = 0; x < 10; x++)
        {
            int pixel = (y * 10 + x) * 3;
            rampColor[pixel] = (byte)((y * 17 + x * 29 + 11) & 255);
            rampColor[pixel + 1] = (byte)((y * 13 + x * 7 + 40) & 255);
            rampColor[pixel + 2] = (byte)((y * 5 + x * 19 + 90) & 255);
        }
    }
    var colorSoft = Operators.BilateralFilter(ImageBuffer.Bgr(10, 8, rampColor), 3, 20);
    int colorAt = (3 * 10 + 4) * 3;
    if (colorSoft.Pixels[colorAt] != 178 || colorSoft.Pixels[colorAt + 1] != 107 || colorSoft.Pixels[colorAt + 2] != 181)
        throw new InvalidOperationException("彩色雙邊濾波和 OpenCV 不同");
    var holeMask = new Region(16, 12, new[] { 4, 5, 6, 7 }, new[] { 5, 5, 5, 5 }, new[] { 5, 5, 5, 5 });
    var holeFill = Operators.HarmonicInterpolation(ImageBuffer.Gray(16, 12, ramp), holeMask);
    if (holeFill.Pixels[0] != 11 || holeFill.Pixels[5 * 16 + 5] != 186 || holeFill.Pixels[5 * 16 + 7] != 126)
        throw new InvalidOperationException("灰階 Telea 修補和 OpenCV 不同");
    try
    {
        Operators.BilateralFilter(appended, 3, 20);
        throw new InvalidOperationException("兩通道雙邊濾波應失敗");
    }
    catch (ArgumentException)
    {
    }

    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managedAppend = Operators.AppendChannel(gray, extra);
    var managedRgb = Operators.TransToRgb(hue, sat, val, "hsv");
    var managedLab = Operators.TransToRgb(
        ImageBuffer.Gray(1, 1, new byte[] { 100 }),
        ImageBuffer.Gray(1, 1, new byte[] { 140 }),
        ImageBuffer.Gray(1, 1, new byte[] { 160 }),
        "lab");
    var managedBayer = Operators.CfaToRgb(ImageBuffer.Gray(8, 8, bayer), "bayer_rg");
    var managedFill = Operators.HarmonicInterpolation(flatImage, hole);
    var managedSoft = Operators.BilateralFilter(flatImage, 3, 20);
    var managedRamp = Operators.BilateralFilter(ImageBuffer.Gray(16, 12, ramp), 3, 20);
    var managedHole = Operators.HarmonicInterpolation(ImageBuffer.Gray(16, 12, ramp), holeMask);
    var managedYuv = Operators.TransToRgb(
        ImageBuffer.Gray(1, 1, new byte[] { 76 }),
        ImageBuffer.Gray(1, 1, new byte[] { 91 }),
        ImageBuffer.Gray(1, 1, new byte[] { 255 }),
        "yuv");
    NativeCore.UseNative = true;
    var nativeAppend = Operators.AppendChannel(gray, extra);
    var nativeRgb = Operators.TransToRgb(hue, sat, val, "hsv");
    var nativeLab = Operators.TransToRgb(
        ImageBuffer.Gray(1, 1, new byte[] { 100 }),
        ImageBuffer.Gray(1, 1, new byte[] { 140 }),
        ImageBuffer.Gray(1, 1, new byte[] { 160 }),
        "lab");
    var nativeBayer = Operators.CfaToRgb(ImageBuffer.Gray(8, 8, bayer), "bayer_rg");
    var nativeFill = Operators.HarmonicInterpolation(flatImage, hole);
    var nativeSoft = Operators.BilateralFilter(flatImage, 3, 20);
    var nativeRamp = Operators.BilateralFilter(ImageBuffer.Gray(16, 12, ramp), 3, 20);
    var nativeHole = Operators.HarmonicInterpolation(ImageBuffer.Gray(16, 12, ramp), holeMask);
    var nativeYuv = Operators.TransToRgb(
        ImageBuffer.Gray(1, 1, new byte[] { 76 }),
        ImageBuffer.Gray(1, 1, new byte[] { 91 }),
        ImageBuffer.Gray(1, 1, new byte[] { 255 }),
        "yuv");
    NativeCore.UseNative = previous;
    if (!managedAppend.Pixels.AsSpan().SequenceEqual(nativeAppend.Pixels)
        || managedRgb[0].Pixels[0] != nativeRgb[0].Pixels[0]
        || managedLab[2].Pixels[0] != nativeLab[2].Pixels[0]
        || managedYuv[0].Pixels[0] != nativeYuv[0].Pixels[0]
        || !managedBayer.Pixels.AsSpan().SequenceEqual(nativeBayer.Pixels)
        || !managedFill.Pixels.AsSpan().SequenceEqual(nativeFill.Pixels)
        || !managedSoft.Pixels.AsSpan().SequenceEqual(nativeSoft.Pixels)
        || !managedRamp.Pixels.AsSpan().SequenceEqual(nativeRamp.Pixels)
        || !managedHole.Pixels.AsSpan().SequenceEqual(nativeHole.Pixels))
        throw new InvalidOperationException("灰階還原的原生結果和 C# 後備不同");
}

static void CheckBayerPixel(byte[] bayer, string kind, int row, int column, byte blue, byte green, byte red)
{
    var color = Operators.CfaToRgb(ImageBuffer.Gray(8, 8, bayer), kind);
    int pixel = (row * 8 + column) * 3;
    if (color.Pixels[pixel] != blue || color.Pixels[pixel + 1] != green || color.Pixels[pixel + 2] != red)
        throw new InvalidOperationException($"{kind} 在 ({row},{column}) 和 OpenCV 不同");
}

static void CompareGrayNoise()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var flat = ImageBuffer.Gray(4, 3, Enumerable.Repeat((byte)100, 12).ToArray());
    var quiet = Operators.AddNoiseWhite(flat, 0, "uniform", 1);
    if (quiet.Pixels.Any(value => value != 100))
        throw new InvalidOperationException("Amp 0 的白雜訊應保持原圖");
    byte[] whiteExpect = { 100, 118, 86, 118, 92, 97, 113, 96, 102, 81, 110, 102 };
    var white = Operators.AddNoiseWhite(flat, 20, "uniform", 1);
    if (!white.Pixels.AsSpan().SequenceEqual(whiteExpect))
        throw new InvalidOperationException("uniform 白雜訊和 numpy 不同");
    var whiteAgain = Operators.AddNoiseWhite(flat, 20, "uniform", 1);
    if (!whiteAgain.Pixels.AsSpan().SequenceEqual(white.Pixels))
        throw new InvalidOperationException("同一個種子的白雜訊應重現");
    byte[] gaussExpect = { 107, 116, 107, 74, 118, 109, 89, 112, 107, 106, 101, 111 };
    var gauss = Operators.AddNoiseWhite(flat, 20, "gaussian", 1);
    if (!gauss.Pixels.AsSpan().SequenceEqual(gaussExpect))
        throw new InvalidOperationException("gaussian 白雜訊和 numpy 不同");
    try
    {
        Operators.AddNoiseWhite(flat, -1, "uniform", 1);
        throw new InvalidOperationException("負的 Amp 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.AddNoiseWhite(flat, 20, "uniform", -1);
        throw new InvalidOperationException("負的 Seed 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.AddNoiseWhite(flat, double.NaN, "uniform", 1);
        throw new InvalidOperationException("NaN 的 Amp 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.AddNoiseWhite(flat, 20, "poisson", 1);
        throw new InvalidOperationException("未知的 Type 應失敗");
    }
    catch (ArgumentException)
    {
    }

    var saltBase = ImageBuffer.Gray(6, 5, Enumerable.Repeat((byte)100, 30).ToArray());
    var saltQuiet = Operators.AddNoiseSaltPepper(saltBase, 0, -4);
    if (saltQuiet.Pixels.Any(value => value != 100))
        throw new InvalidOperationException("Percent 0 的椒鹽應保持原圖");
    byte[] saltExpect =
    {
        100, 255, 100, 100, 100, 0, 100, 100, 255, 100, 100, 100, 0, 0, 255,
        100, 100, 0, 0, 255, 255, 100, 100, 100, 100, 100, 255, 100, 0, 100
    };
    var salt = Operators.AddNoiseSaltPepper(saltBase, 40, 7);
    if (!salt.Pixels.AsSpan().SequenceEqual(saltExpect))
        throw new InvalidOperationException("椒鹽位置和 numpy choice 不同");
    var full = Operators.AddNoiseSaltPepper(saltBase, 100, 7);
    int whites = full.Pixels.Count(value => value == 255);
    int blacks = full.Pixels.Count(value => value == 0);
    if (whites != 15 || blacks != 15)
        throw new InvalidOperationException("Percent 100 應一半白一半黑");
    var colorPixels = new byte[30 * 3];
    for (int i = 0; i < 30; i++)
    {
        colorPixels[i * 3] = 10;
        colorPixels[i * 3 + 1] = 20;
        colorPixels[i * 3 + 2] = 30;
    }
    var colorSalt = Operators.AddNoiseSaltPepper(ImageBuffer.Bgr(6, 5, colorPixels), 40, 7);
    for (int i = 0; i < 30; i++)
    {
        byte expect = saltExpect[i];
        if (expect == 100)
            continue;
        if (colorSalt.Pixels[i * 3] != expect || colorSalt.Pixels[i * 3 + 1] != expect || colorSalt.Pixels[i * 3 + 2] != expect)
            throw new InvalidOperationException("彩色椒鹽應三個通道一起改");
    }
    try
    {
        Operators.AddNoiseSaltPepper(saltBase, 120, 1);
        throw new InvalidOperationException("超過 100 的 Percent 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }

    var ramp = new byte[64];
    for (int i = 0; i < ramp.Length; i++)
        ramp[i] = (byte)i;
    byte[] rampExpect =
    {
        7, 7, 8, 9, 10, 11, 12, 12,
        10, 10, 11, 12, 13, 14, 15, 15,
        17, 17, 18, 19, 20, 21, 22, 22,
        25, 25, 26, 27, 28, 29, 30, 30,
        33, 33, 34, 35, 36, 37, 38, 38,
        41, 41, 42, 43, 44, 45, 46, 46,
        48, 48, 49, 50, 51, 52, 53, 53,
        51, 51, 52, 53, 54, 55, 56, 56
    };
    var diffused = Operators.IsotropicDiffusion(ImageBuffer.Gray(8, 8, ramp), 1.2, 1);
    if (!diffused.Pixels.AsSpan().SequenceEqual(rampExpect))
        throw new InvalidOperationException("等向擴散和參考高斯不同");
    var flatIso = Operators.IsotropicDiffusion(ImageBuffer.Gray(6, 6, Enumerable.Repeat((byte)100, 36).ToArray()), 1.2, 1);
    if (flatIso.Pixels.Any(value => value != 100))
        throw new InvalidOperationException("平坦圖擴散後應維持 100");
    var dot = new byte[16 * 16];
    dot[8 * 16 + 8] = 255;
    var isoDot = Operators.IsotropicDiffusion(ImageBuffer.Gray(16, 16, dot), 1, 1);
    if (isoDot.Pixels[8 * 16 + 8] != 40 || isoDot.Pixels[0] != 0)
        throw new InvalidOperationException("脈衝擴散的中心或遠處和參考不同");
    var wide = ImageBuffer.From(5, 4, 2, TwoChannelRamp());
    var wideIso = Operators.IsotropicDiffusion(wide, 1.2, 4);
    byte[] wideExpect =
    {
        30, 54, 30, 54, 30, 56, 30, 58, 30, 59,
        30, 73, 30, 74, 30, 76, 30, 78, 30, 79,
        30, 111, 30, 112, 30, 114, 30, 116, 30, 117,
        30, 131, 30, 132, 30, 134, 30, 136, 30, 136
    };
    if (!wideIso.Pixels.AsSpan().SequenceEqual(wideExpect))
        throw new InvalidOperationException("兩通道擴散和參考不同");
    try
    {
        Operators.IsotropicDiffusion(flat, 0, 1);
        throw new InvalidOperationException("Sigma 0 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.IsotropicDiffusion(flat, 1.2, 0);
        throw new InvalidOperationException("次數 0 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.IsotropicDiffusion(flat, double.PositiveInfinity, 1);
        throw new InvalidOperationException("無限大的 Sigma 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }

    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managedWhite = Operators.AddNoiseWhite(flat, 20, "gaussian", 1);
    var managedSalt = Operators.AddNoiseSaltPepper(saltBase, 40, 7);
    var managedIso = Operators.IsotropicDiffusion(ImageBuffer.Gray(8, 8, ramp), 1.2, 1);
    NativeCore.UseNative = true;
    var nativeWhite = Operators.AddNoiseWhite(flat, 20, "gaussian", 1);
    var nativeSalt = Operators.AddNoiseSaltPepper(saltBase, 40, 7);
    var nativeIso = Operators.IsotropicDiffusion(ImageBuffer.Gray(8, 8, ramp), 1.2, 1);
    NativeCore.UseNative = previous;
    if (!managedWhite.Pixels.AsSpan().SequenceEqual(nativeWhite.Pixels)
        || !managedSalt.Pixels.AsSpan().SequenceEqual(nativeSalt.Pixels)
        || !managedIso.Pixels.AsSpan().SequenceEqual(nativeIso.Pixels))
        throw new InvalidOperationException("雜訊或擴散的原生結果和 C# 後備不同");
}

static byte[] TwoChannelRamp()
{
    var pixels = new byte[5 * 4 * 2];
    for (int i = 0; i < 20; i++)
    {
        pixels[i * 2] = 30;
        pixels[i * 2 + 1] = (byte)(i * 10);
    }
    return pixels;
}

static void SameRegion(Region actual, Region expect, string label)
{
    if (actual.Rows.Length != expect.Rows.Length)
        throw new InvalidOperationException($"{label} 行程 {actual.Rows.Length}，參考 {expect.Rows.Length}");
    for (int i = 0; i < expect.Rows.Length; i++)
    {
        if (actual.Rows[i] != expect.Rows[i] || actual.Columns[i] != expect.Columns[i] || actual.Lengths[i] != expect.Lengths[i])
            throw new InvalidOperationException($"{label} 第 {i} 段");
    }
}

static void ExpectSameRuns(Region region, int[][]? expected, string label)
{
    expected ??= Array.Empty<int[]>();
    if (region.Rows.Length != expected.Length)
        throw new InvalidOperationException($"{label} 行程 {region.Rows.Length}，Python {expected.Length}");
    for (int i = 0; i < expected.Length; i++)
    {
        var run = expected[i];
        if (run.Length != 3 || region.Rows[i] != run[0] || region.Columns[i] != run[1] || region.Lengths[i] != run[2])
            throw new InvalidOperationException($"{label} 第 {i} 段");
    }
}

static void CompareOpticalFlow()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);
    var spot = ImageBuffer.Gray(80, 60, FlowRef(OpticalFlowRefs.Spot));
    var moved = ImageBuffer.Gray(80, 60, FlowRef(OpticalFlowRefs.SpotMoved));
    var warp = ImageBuffer.Gray(80, 60, FlowRef(OpticalFlowRefs.SpotWarp));
    ExpectOpticalFlow("整數平移", spot, moved, 1, OpticalFlowRefs.SpotMoveRow, OpticalFlowRefs.SpotMoveCol);
    ExpectOpticalFlow("範例平移", spot, warp, 1, OpticalFlowRefs.SpotWarpRow, OpticalFlowRefs.SpotWarpCol);
    ExpectOpticalFlow("Scale 2", spot, warp, 2, OpticalFlowRefs.SpotWarpScaleRow, OpticalFlowRefs.SpotWarpScaleCol);
    int flowCol = Operators.OpticalFlowMg(spot, warp, 1).ColFlow.Pixels[30 * 80 + 30];
    int flowRow = Operators.OpticalFlowMg(spot, warp, 1).RowFlow.Pixels[30 * 80 + 30];
    if (flowCol < 130 || flowCol > 140 || flowRow < 120 || flowRow > 136)
        throw new InvalidOperationException($"範例光流中心應落在 Python 範圍，得到列 {flowRow} 行 {flowCol}");

    var pyramid = ImageBuffer.Gray(128, 96, FlowRef(OpticalFlowRefs.Pyramid));
    var pyrH = ImageBuffer.Gray(128, 96, FlowRoll(pyramid.Pixels, 128, 96, 0, 3));
    var pyrV = ImageBuffer.Gray(128, 96, FlowRoll(pyramid.Pixels, 128, 96, 2, 0));
    var rotated = ImageBuffer.Gray(128, 96, FlowRef(OpticalFlowRefs.PyramidRot));
    ExpectOpticalFlow("金字塔水平", pyramid, pyrH, 1, OpticalFlowRefs.PyrHRow, OpticalFlowRefs.PyrHCol);
    ExpectOpticalFlow("金字塔垂直", pyramid, pyrV, 1, OpticalFlowRefs.PyrVRow, OpticalFlowRefs.PyrVCol);
    ExpectOpticalFlow("旋轉縮放", pyramid, rotated, 1, OpticalFlowRefs.RotRow, OpticalFlowRefs.RotCol);

    var tiny = ImageBuffer.Gray(8, 8, FlowRef(OpticalFlowRefs.Tiny));
    var tinyMoved = ImageBuffer.Gray(8, 8, FlowRoll(tiny.Pixels, 8, 8, 1, 0));
    ExpectOpticalFlow("極小圖", tiny, tinyMoved, 1, OpticalFlowRefs.TinyRow, OpticalFlowRefs.TinyCol);

    var sameSpot = new byte[64 * 64];
    for (int y = 0; y < 64; y++)
    {
        for (int x = 0; x < 64; x++)
        {
            int dx = x - 32;
            int dy = y - 32;
            sameSpot[y * 64 + x] = (dx * dx + dy * dy <= 16 * 16) ? (byte)220 : (byte)20;
        }
    }
    var same = ImageBuffer.Gray(64, 64, sameSpot);
    var zero = Operators.OpticalFlowMg(same, same, 1);
    if (zero.RowFlow.Pixels.Any(value => value != 128) || zero.ColFlow.Pixels.Any(value => value != 128))
        throw new InvalidOperationException("相同圓點圖的光流應全是 128");
    ExpectOpticalFlowNative("相同圓點", same, same, 1);

    var flat = ImageBuffer.Gray(40, 40, Enumerable.Repeat((byte)90, 1600).ToArray());
    var black = ImageBuffer.Gray(40, 40, new byte[1600]);
    var flatFlow = Operators.OpticalFlowMg(flat, flat, 1);
    var blackFlow = Operators.OpticalFlowMg(black, black, 1);
    if (flatFlow.RowFlow.Pixels.Any(value => value != 128) || flatFlow.ColFlow.Pixels.Any(value => value != 128))
        throw new InvalidOperationException("平亮圖的光流應全是 128");
    if (blackFlow.RowFlow.Pixels.Any(value => value != 128) || blackFlow.ColFlow.Pixels.Any(value => value != 128))
        throw new InvalidOperationException("全黑圖的光流應全是 128");
    ExpectOpticalFlowNative("平亮", flat, flat, 1);
    ExpectOpticalFlowNative("全黑", black, black, 1);

    var one = ImageBuffer.Gray(1, 1, new byte[] { 40 });
    var oneFlow = Operators.OpticalFlowMg(one, one, 1);
    if (oneFlow.RowFlow.Pixels[0] != 128 || oneFlow.ColFlow.Pixels[0] != 128)
        throw new InvalidOperationException("1x1 相同圖的光流應是 128");
    ExpectOpticalFlowNative("1x1", one, one, 1);

    var colorPixels = new byte[80 * 60 * 3];
    for (int i = 0; i < spot.Pixels.Length; i++)
    {
        colorPixels[i * 3] = spot.Pixels[i];
        colorPixels[i * 3 + 1] = spot.Pixels[i];
        colorPixels[i * 3 + 2] = spot.Pixels[i];
    }
    var colorMoved = new byte[80 * 60 * 3];
    for (int i = 0; i < warp.Pixels.Length; i++)
    {
        colorMoved[i * 3] = warp.Pixels[i];
        colorMoved[i * 3 + 1] = warp.Pixels[i];
        colorMoved[i * 3 + 2] = warp.Pixels[i];
    }
    var colorFlow = Operators.OpticalFlowMg(ImageBuffer.Bgr(80, 60, colorPixels), ImageBuffer.Bgr(80, 60, colorMoved), 1);
    var grayFlow = Operators.OpticalFlowMg(spot, warp, 1);
    if (!colorFlow.RowFlow.Pixels.AsSpan().SequenceEqual(grayFlow.RowFlow.Pixels)
        || !colorFlow.ColFlow.Pixels.AsSpan().SequenceEqual(grayFlow.ColFlow.Pixels))
        throw new InvalidOperationException("彩色光流應先轉成亮度再計算");

    try
    {
        Operators.OpticalFlowMg(spot, ImageBuffer.Gray(8, 8, new byte[64]), 1);
        throw new InvalidOperationException("寬高不同應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.OpticalFlowMg(spot, warp, 0);
        throw new InvalidOperationException("Scale 0 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.OpticalFlowMg(spot, warp, -1);
        throw new InvalidOperationException("負的 Scale 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.OpticalFlowMg(spot, warp, double.NaN);
        throw new InvalidOperationException("NaN 的 Scale 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.OpticalFlowMg(spot, warp, double.PositiveInfinity);
        throw new InvalidOperationException("無限大的 Scale 應失敗");
    }
    catch (ArgumentOutOfRangeException)
    {
    }
    try
    {
        Operators.OpticalFlowMg(null!, warp, 1);
        throw new InvalidOperationException("空的前圖應失敗");
    }
    catch (ArgumentNullException)
    {
    }
}

static void ExpectOpticalFlow(string name, ImageBuffer first, ImageBuffer second, double scale, string rowRef, string colRef)
{
    byte[] rowExpect = FlowRef(rowRef);
    byte[] colExpect = FlowRef(colRef);
    var native = Operators.OpticalFlowMg(first, second, scale);
    if (!native.RowFlow.Pixels.AsSpan().SequenceEqual(rowExpect) || !native.ColFlow.Pixels.AsSpan().SequenceEqual(colExpect))
        throw new InvalidOperationException(name + " 的光流和 OpenCV 5 不同");
    ExpectOpticalFlowNative(name, first, second, scale);
}

static void ExpectOpticalFlowNative(string name, ImageBuffer first, ImageBuffer second, double scale)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = true;
    var native = Operators.OpticalFlowMg(first, second, scale);
    NativeCore.UseNative = false;
    var managed = Operators.OpticalFlowMg(first, second, scale);
    NativeCore.UseNative = previous;
    if (!native.RowFlow.Pixels.AsSpan().SequenceEqual(managed.RowFlow.Pixels)
        || !native.ColFlow.Pixels.AsSpan().SequenceEqual(managed.ColFlow.Pixels))
        throw new InvalidOperationException(name + " 的原生光流和 C# 後備不同");
}

static byte[] FlowRef(string text) => Convert.FromBase64String(text);

static byte[] FlowRoll(byte[] source, int width, int height, int rowShift, int colShift)
{
    var dest = new byte[source.Length];
    for (int y = 0; y < height; y++)
    {
        int sy = (y - rowShift) % height;
        if (sy < 0)
            sy += height;
        for (int x = 0; x < width; x++)
        {
            int sx = (x - colShift) % width;
            if (sx < 0)
                sx += width;
            dest[y * width + x] = source[sy * width + sx];
        }
    }
    return dest;
}

static void CompareFft()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);

    var ten = ImageBuffer.Gray(80, 60, Enumerable.Repeat((byte)10, 80 * 60).ToArray());
    var spec = Operators.FftImage(ten);
    Operators.GetComplex(spec, 0, 0, out double dcReal, out double dcImag);
    Operators.GetComplex(spec, 0, 1, out double acReal, out double acImag);
    if (Math.Abs(dcReal - 48000) > 1e-6 || Math.Abs(dcImag) > 1e-6)
        throw new InvalidOperationException($"常數圖直流應是 48000，得到 {dcReal}+{dcImag}i");
    if (Math.Abs(acReal) > 1e-6 || Math.Abs(acImag) > 1e-6)
        throw new InvalidOperationException("常數圖非直流應接近 0");
    var back = Operators.FftImageInv(spec);
    if (back.Pixels.Any(value => value != 10))
        throw new InvalidOperationException("常數圖反轉換應回到 10");
    var half = Operators.FftImageInv(Operators.ScaleFft(spec, 0.5));
    if (half.Pixels.Any(value => value != 5))
        throw new InvalidOperationException("頻譜乘 0.5 再反轉換應是 5");

    var ramp = new byte[40];
    for (int i = 0; i < ramp.Length; i++)
        ramp[i] = (byte)i;
    ExpectFftNumpy("8x5 斜坡", ImageBuffer.Gray(8, 5, ramp), FftRefs.RampReal, FftRefs.RampImag, 1e-9);
    var odd = new byte[25];
    for (int i = 0; i < odd.Length; i++)
        odd[i] = (byte)i;
    ExpectFftNumpy("5x5 奇數", ImageBuffer.Gray(5, 5, odd), FftRefs.OddReal, FftRefs.OddImag, 1e-9);
    ExpectFftRoundtrip("1x1", ImageBuffer.Gray(1, 1, new byte[] { 40 }));
    ExpectFftRoundtrip("奇數 5x5", ImageBuffer.Gray(5, 5, odd));
    ExpectFftRoundtrip("非 2 次方 80x60", ten);
    ExpectFftNative("8x5 斜坡", ImageBuffer.Gray(8, 5, ramp));
    ExpectFftNative("5x5 奇數", ImageBuffer.Gray(5, 5, odd));
    ExpectFftNative("80x60 常數", ten);

    var one = ImageBuffer.Gray(1, 1, new byte[] { 40 });
    var oneSpec = Operators.FftImage(one);
    Operators.GetComplex(oneSpec, 0, 0, out double oneReal, out double oneImag);
    if (Math.Abs(oneReal - 40) > 1e-12 || Math.Abs(oneImag) > 1e-12)
        throw new InvalidOperationException("1x1 頻譜應是像素本身");

    var color = new byte[80 * 60 * 3];
    for (int i = 0; i < 80 * 60; i++)
    {
        color[i * 3] = 10;
        color[i * 3 + 1] = 10;
        color[i * 3 + 2] = 10;
    }
    var colorSpec = Operators.FftImage(ImageBuffer.Bgr(80, 60, color));
    Operators.GetComplex(colorSpec, 0, 0, out double colorDc, out double colorImag);
    if (Math.Abs(colorDc - 48000) > 1e-4 || Math.Abs(colorImag) > 1e-4)
        throw new InvalidOperationException("彩色傅立葉應先轉成亮度");

    var nanReal = (double[])spec.Real.Clone();
    var nanImag = (double[])spec.Imag.Clone();
    nanReal[3] = double.NaN;
    nanImag[4] = double.PositiveInfinity;
    var nanBack = Operators.FftImageInv(new ComplexBuffer(80, 60, nanReal, nanImag));
    if (nanBack.Width != 80 || nanBack.Height != 60)
        throw new InvalidOperationException("含 NaN 的反轉換尺寸應維持頻譜尺寸");

    var dots = new byte[32 * 32];
    var movedDots = new byte[32 * 32];
    dots[10 * 32 + 12] = 255;
    movedDots[15 * 32 + 14] = 255;
    var peak = Operators.PhaseCorrelation(ImageBuffer.Gray(32, 32, dots), ImageBuffer.Gray(32, 32, movedDots));
    if (peak.Row != 5 || peak.Column != 2 || Math.Abs(peak.Score - 1) > 1e-6)
        throw new InvalidOperationException($"整數點位移應是 5, 2, 1，得到 {peak.Row}, {peak.Column}, {peak.Score}");
    var samePeak = Operators.PhaseCorrelation(ImageBuffer.Gray(32, 32, dots), ImageBuffer.Gray(32, 32, dots));
    if (samePeak.Row != 0 || samePeak.Column != 0 || Math.Abs(samePeak.Score - 1) > 1e-6)
        throw new InvalidOperationException("相同點圖位移應是 0，峰值應是 1");
    ExpectPhaseNative("整數點", ImageBuffer.Gray(32, 32, dots), ImageBuffer.Gray(32, 32, movedDots));

    var black = ImageBuffer.Gray(16, 16, new byte[256]);
    var blackPeak = Operators.PhaseCorrelation(black, black);
    if (blackPeak.Row != 0 || blackPeak.Column != 0 || blackPeak.Score != 0)
        throw new InvalidOperationException("全黑圖相位相關應是 0, 0, 0");
    var flat = ImageBuffer.Gray(16, 16, Enumerable.Repeat((byte)90, 256).ToArray());
    var flatPeak = Operators.PhaseCorrelation(flat, flat);
    if (Math.Abs(flatPeak.Row - 0.5) > 1e-9 || Math.Abs(flatPeak.Column - 0.5) > 1e-9 || Math.Abs(flatPeak.Score - 1.0 / 256) > 1e-9)
        throw new InvalidOperationException($"平坦圖相位相關應是 0.5, 0.5, 1/256，得到 {flatPeak.Row}, {flatPeak.Column}, {flatPeak.Score}");
    ExpectPhaseNative("全黑", black, black);
    ExpectPhaseNative("平坦", flat, flat);

    var sheet = ImageBuffer.Gray(96, 80, Convert.FromBase64String(FftRefs.Sheet));
    var moved = ImageBuffer.Gray(96, 80, Convert.FromBase64String(FftRefs.Moved));
    var side = ImageBuffer.Gray(96, 80, Convert.FromBase64String(FftRefs.Side));
    var far = ImageBuffer.Gray(96, 80, Convert.FromBase64String(FftRefs.Far));
    var downPeak = Operators.PhaseCorrelation(sheet, moved);
    var sidePeak = Operators.PhaseCorrelation(sheet, side);
    var farPeak = Operators.PhaseCorrelation(sheet, far);
    var sameSheet = Operators.PhaseCorrelation(sheet, sheet);
    if (Math.Abs(downPeak.Row - 1.5) > 0.02 || downPeak.Column != 0)
        throw new InvalidOperationException($"往下 1.5 應接近 1.5, 0，得到 {downPeak.Row}, {downPeak.Column}");
    if (Math.Abs(downPeak.Row - 1.499360132372401) > 1e-3 || Math.Abs(downPeak.Score - 0.6292929739398536) > 1e-3)
        throw new InvalidOperationException($"往下 1.5 和 Python 差太多：{downPeak.Row}, {downPeak.Score}");
    if (sidePeak.Row != 0 || Math.Abs(sidePeak.Column - 1.5) > 0.02)
        throw new InvalidOperationException($"往右 1.5 應接近 0, 1.5，得到 {sidePeak.Row}, {sidePeak.Column}");
    if (farPeak.Row != 3 || farPeak.Column != 4)
        throw new InvalidOperationException($"整數平移應是 3, 4，得到 {farPeak.Row}, {farPeak.Column}");
    if (sameSheet.Row != 0 || sameSheet.Column != 0 || sameSheet.Score <= 0.9)
        throw new InvalidOperationException("相同範例圖位移應是 0，峰值應大於 0.9");
    ExpectPhaseNative("範例往下", sheet, moved);
    ExpectPhaseNative("範例往右", sheet, side);
    Console.WriteLine($"相位次像素對 Python：列誤差 {Math.Abs(downPeak.Row - 1.499360132372401):0.00e+00}，峰值誤差 {Math.Abs(downPeak.Score - 0.6292929739398536):0.00e+00}");

    var aligned = Operators.AlignTranslation(moved, sheet);
    if (Math.Abs(aligned.Row - downPeak.Row) > 1e-12 || Math.Abs(aligned.Column - downPeak.Column) > 1e-12)
        throw new InvalidOperationException("align_translation 的位移應和相位相關相同");
    if (aligned.Aligned.Pixels[25 * 96 + 30] != 200)
        throw new InvalidOperationException($"拉回後中心應是 200，得到 {aligned.Aligned.Pixels[25 * 96 + 30]}");
    byte[] pythonAligned = Convert.FromBase64String(FftRefs.Aligned);
    int alignMax = 0;
    for (int i = 0; i < pythonAligned.Length; i++)
        alignMax = Math.Max(alignMax, Math.Abs(aligned.Aligned.Pixels[i] - pythonAligned[i]));
    if (alignMax > 1)
        throw new InvalidOperationException($"拉回圖和 Python 最大灰階差 {alignMax}");
    ExpectAlignNative(moved, sheet);
    Console.WriteLine($"align_translation 對 Python 最大灰階差 {alignMax}");

    var spot = new byte[64];
    spot[3 * 8 + 3] = 200;
    var halfPix = new byte[64];
    if (!NativeCore.TryTranslateCubic(spot, halfPix, 8, 8, 1, 0.5, 0) || halfPix[3 * 8 + 3] != 112)
        throw new InvalidOperationException($"半個像素應是 112，得到 {halfPix[3 * 8 + 3]}");

    var domainImage = Operators.ReduceDomain(moved, SplitRect(96, 80, 18, 20, 33, 43));
    var domainAligned = Operators.AlignTranslation(domainImage, sheet);
    if (domainAligned.Aligned.Domain == null)
        throw new InvalidOperationException("有定義域的影像拉回後應保留定義域");
    if (domainAligned.Aligned.Pixels[0] != 0)
        throw new InvalidOperationException("定義域外的像素應清成 0");

    var templ = new byte[16];
    templ[2 * 4 + 3] = 255;
    var found = Operators.LocateTemplate(ImageBuffer.Gray(32, 32, dots), ImageBuffer.Gray(4, 4, templ));
    if (found.Row != 8 || found.Column != 9 || Math.Abs(found.Score - 65025) > 1e-9)
        throw new InvalidOperationException($"樣板應在 8, 9，分數 65025，得到 {found.Row}, {found.Column}, {found.Score}");
    ExpectLocateNative(ImageBuffer.Gray(32, 32, dots), ImageBuffer.Gray(4, 4, templ));
    var tieImage = ImageBuffer.Gray(8, 8, new byte[64]);
    var tieTempl = ImageBuffer.Gray(2, 2, new byte[4]);
    var tie = Operators.LocateTemplate(tieImage, tieTempl);
    if (tie.Row != 0 || tie.Column != 0 || tie.Score != 0)
        throw new InvalidOperationException("全部分數相同時應取先掃到的 0, 0");

    try
    {
        Operators.PhaseCorrelation(sheet, ImageBuffer.Gray(8, 8, new byte[64]));
        throw new InvalidOperationException("尺寸不同的相位相關應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.AlignTranslation(sheet, ImageBuffer.Gray(8, 8, new byte[64]));
        throw new InvalidOperationException("尺寸不同的對齊應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.LocateTemplate(ImageBuffer.Gray(4, 4, templ), ImageBuffer.Gray(32, 32, dots));
        throw new InvalidOperationException("樣板比較大應失敗");
    }
    catch (ArgumentException)
    {
    }
    try
    {
        Operators.FftImage(null!);
        throw new InvalidOperationException("空影像應失敗");
    }
    catch (ArgumentNullException)
    {
    }
    try
    {
        Operators.FftImageInv(null!);
        throw new InvalidOperationException("空頻譜應失敗");
    }
    catch (ArgumentNullException)
    {
    }
    try
    {
        Operators.PhaseCorrelation(null!, sheet);
        throw new InvalidOperationException("空的第一張應失敗");
    }
    catch (ArgumentNullException)
    {
    }
    try
    {
        Operators.LocateTemplate(sheet, null!);
        throw new InvalidOperationException("空樣板應失敗");
    }
    catch (ArgumentNullException)
    {
    }
    Console.WriteLine("傅立葉、相位相關、對齊與樣板檢查通過");
}

static void ExpectFftNumpy(string name, ImageBuffer image, double[] real, double[] imag, double limit)
{
    var spec = Operators.FftImage(image);
    double max = 0;
    for (int i = 0; i < real.Length; i++)
    {
        max = Math.Max(max, Math.Abs(spec.Real[i] - real[i]));
        max = Math.Max(max, Math.Abs(spec.Imag[i] - imag[i]));
    }
    if (max > limit)
        throw new InvalidOperationException($"{name} 對 numpy 最大誤差 {max}");
    Console.WriteLine($"{name} 對 numpy 最大誤差 {max:0.00e+00}");
    var back = Operators.FftImageInv(spec);
    if (!back.Pixels.AsSpan().SequenceEqual(image.Pixels))
        throw new InvalidOperationException(name + " 反轉換沒有回到原圖");
}

static void ExpectFftRoundtrip(string name, ImageBuffer image)
{
    var back = Operators.FftImageInv(Operators.FftImage(image));
    if (!back.Pixels.AsSpan().SequenceEqual(image.GrayBytes()))
        throw new InvalidOperationException(name + " 來回轉換沒有回到原灰階");
}

static void ExpectFftNative(string name, ImageBuffer image)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = true;
    var native = Operators.FftImage(image);
    var nativeBack = Operators.FftImageInv(native);
    NativeCore.UseNative = false;
    var managed = Operators.FftImage(image);
    var managedBack = Operators.FftImageInv(managed);
    NativeCore.UseNative = previous;
    double max = 0;
    for (int i = 0; i < native.Real.Length; i++)
    {
        max = Math.Max(max, Math.Abs(native.Real[i] - managed.Real[i]));
        max = Math.Max(max, Math.Abs(native.Imag[i] - managed.Imag[i]));
    }
    if (max > 1e-8)
        throw new InvalidOperationException($"{name} 原生和 C# 頻譜最大誤差 {max}");
    if (!nativeBack.Pixels.AsSpan().SequenceEqual(managedBack.Pixels))
        throw new InvalidOperationException(name + " 原生和 C# 反轉換不同");
    Console.WriteLine($"{name} 原生對 C# 最大誤差 {max:0.00e+00}");
}

static void ExpectPhaseNative(string name, ImageBuffer first, ImageBuffer second)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = true;
    var native = Operators.PhaseCorrelation(first, second);
    NativeCore.UseNative = false;
    var managed = Operators.PhaseCorrelation(first, second);
    NativeCore.UseNative = previous;
    if (Math.Abs(native.Row - managed.Row) > 1e-9 || Math.Abs(native.Column - managed.Column) > 1e-9 || Math.Abs(native.Score - managed.Score) > 1e-9)
        throw new InvalidOperationException($"{name} 原生相位和 C# 不同：{native.Row},{native.Column},{native.Score} 對 {managed.Row},{managed.Column},{managed.Score}");
}

static void ExpectAlignNative(ImageBuffer image, ImageBuffer reference)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = true;
    var native = Operators.AlignTranslation(image, reference);
    NativeCore.UseNative = false;
    var managed = Operators.AlignTranslation(image, reference);
    NativeCore.UseNative = previous;
    if (!native.Aligned.Pixels.AsSpan().SequenceEqual(managed.Aligned.Pixels)
        || Math.Abs(native.Row - managed.Row) > 1e-9
        || Math.Abs(native.Column - managed.Column) > 1e-9)
        throw new InvalidOperationException("原生對齊和 C# 後備不同");
}

static void ExpectLocateNative(ImageBuffer image, ImageBuffer template)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = true;
    var native = Operators.LocateTemplate(image, template);
    NativeCore.UseNative = false;
    var managed = Operators.LocateTemplate(image, template);
    NativeCore.UseNative = previous;
    if (native.Row != managed.Row || native.Column != managed.Column || native.Score != managed.Score)
        throw new InvalidOperationException("原生樣板搜尋和 C# 後備不同");
}

static void CompareSegmentSplit()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);

    var diagonal = new Region(3, 3, new[] { 0, 1 }, new[] { 1, 0 }, new[] { 1, 1 });
    if (Operators.OpencvConnection(diagonal, 8).Length != 1)
        throw new InvalidOperationException("斜角 8 連通應是 1 個物件");
    if (Operators.OpencvConnection(diagonal, 4).Length != 2)
        throw new InvalidOperationException("斜角 4 連通應是 2 個物件");
    var empty = new Region(4, 4, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    if (Operators.OpencvConnection(empty, 8).Length != 0)
        throw new InvalidOperationException("空區域應沒有連通物件");
    var apart = new Region(8, 8, new[] { 2, 2 }, new[] { 2, 5 }, new[] { 1, 1 });
    if (Operators.OpencvConnection(apart, 8, 1).Length != 2)
        throw new InvalidOperationException("距離 1 不應合併隔開的點");
    if (Operators.OpencvConnection(apart, 8, 3).Length != 1)
        throw new InvalidOperationException("距離 3 應合併相隔 3 的點");
    ExpectSplitThrow(() => Operators.OpencvConnection(diagonal, 5), "Connectivity");
    ExpectSplitThrow(() => Operators.OpencvConnection(diagonal, 8, -1), "Distance");
    if (Operators.OpencvConnection(apart, 8, double.NaN).Length != 2)
        throw new InvalidOperationException("距離 NaN 不應合併隔開的點");
    if (Operators.OpencvConnection(apart, 8, double.PositiveInfinity).Length != 1)
        throw new InvalidOperationException("距離無限大應合併隔開的點");
    if (Operators.OpencvConnection(apart, 8, 1e301).Length != 1)
        throw new InvalidOperationException("超大距離應合併隔開的點");
    ExpectSplitSame("斜角", diagonal, 8, 1);
    ExpectSplitSame("隔開", apart, 4, 3);
    ExpectSplitSame("無限距離", apart, 8, double.PositiveInfinity);
    ExpectSplitSame("NaN 距離", apart, 8, double.NaN);

    var one = Operators.Watersheds(ImageBuffer.Gray(1, 1, new byte[] { 9 }));
    if (one.Basins.Length != 0 || one.Lines.Area != 1)
        throw new InvalidOperationException("1x1 分水嶺應只剩邊界");
    var flatPixels = Enumerable.Repeat((byte)40, 36).ToArray();
    var flat = Operators.Watersheds(ImageBuffer.Gray(6, 6, flatPixels));
    if (flat.Basins.Length != 1 || flat.Basins[0].Area != 16 || flat.Lines.Area != 20)
        throw new InvalidOperationException($"平坦圖盆地應是內部 16 點，得到 {flat.Basins.Length} {flat.Basins[0].Area} {flat.Lines.Area}");
    var wells = new byte[50 * 64];
    Array.Fill(wells, (byte)90);
    for (int row = 10; row <= 40; row++)
    {
        for (int col = 8; col <= 22; col++)
            wells[row * 64 + col] = 30;
        for (int col = 40; col <= 54; col++)
            wells[row * 64 + col] = 30;
    }
    var wellImage = ImageBuffer.Gray(64, 50, wells);
    var shed = Operators.Watersheds(wellImage);
    if (shed.Basins.Length != 3)
        throw new InvalidOperationException($"雙谷分水嶺應是 3 個盆地，得到 {shed.Basins.Length}");
    if (Operators.WatershedsThreshold(wellImage, 40).Length != 3)
        throw new InvalidOperationException("閾值 40 應留下 3 個盆地");
    if (Operators.WatershedsThreshold(wellImage, 100).Length != 1)
        throw new InvalidOperationException("閾值 100 應合成 1 個盆地");
    if (Operators.WatershedsThreshold(wellImage, 0).Length < 1)
        throw new InvalidOperationException("閾值 0 仍應有盆地");
    ExpectSplitThrow(() => Operators.WatershedsThreshold(wellImage, -1), "Threshold");
    if (Operators.WatershedsThreshold(wellImage, double.NaN).Length != 3)
        throw new InvalidOperationException("閾值 NaN 不應合併雙谷");
    if (Operators.WatershedsThreshold(wellImage, double.PositiveInfinity).Length != 1)
        throw new InvalidOperationException("閾值無限大應合成 1 個盆地");
    ExpectWatershedSame("雙谷", wellImage, 40);
    ExpectWatershedSame("NaN 閾值", wellImage, double.NaN);
    ExpectWatershedSame("無限閾值", wellImage, double.PositiveInfinity);
    ExpectWatershedSame("平坦", ImageBuffer.Gray(6, 6, flatPixels), 10);
    ExpectWatershedSame("1x1", ImageBuffer.Gray(1, 1, new byte[] { 9 }), 0);

    var random = new Random(7);
    for (int n = 0; n < 8; n++)
    {
        int width = 5 + n;
        int height = 4 + n;
        var mask = new byte[width * height];
        var gray = new byte[width * height];
        for (int i = 0; i < mask.Length; i++)
        {
            mask[i] = random.Next(2) == 0 ? (byte)255 : (byte)0;
            gray[i] = (byte)random.Next(256);
        }
        ExpectSplitSame($"隨機 {width}x{height}", RegionFromSplitMask(mask, width, height), n % 2 == 0 ? 8 : 4, n < 4 ? 1 : 2.5);
        ExpectWatershedSame($"隨機圖 {width}x{height}", ImageBuffer.Gray(width, height, gray), 20);
    }
}

static void ExpectSplitThrow(Action action, string name)
{
    try
    {
        action();
    }
    catch (ArgumentOutOfRangeException)
    {
        return;
    }
    throw new InvalidOperationException(name + " 應拒絕無效值");
}

static void ExpectSplitSame(string name, Region region, int connectivity, double distance)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = true;
    Region[] native = Operators.OpencvConnection(region, connectivity, distance);
    NativeCore.UseNative = false;
    Region[] managed = Operators.OpencvConnection(region, connectivity, distance);
    NativeCore.UseNative = previous;
    if (native.Length != managed.Length)
        throw new InvalidOperationException(name + " 連通物件數和 C# 後備不同");
    for (int i = 0; i < native.Length; i++)
    {
        if (native[i].Area != managed[i].Area || !SplitMaskOf(native[i]).SequenceEqual(SplitMaskOf(managed[i])))
            throw new InvalidOperationException(name + " 連通物件和 C# 後備不同");
    }
}

static void ExpectWatershedSame(string name, ImageBuffer image, double threshold)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = true;
    var native = Operators.Watersheds(image);
    Region[] nativeMerged = Operators.WatershedsThreshold(image, threshold);
    NativeCore.UseNative = false;
    var managed = Operators.Watersheds(image);
    Region[] managedMerged = Operators.WatershedsThreshold(image, threshold);
    NativeCore.UseNative = previous;
    if (native.Basins.Length != managed.Basins.Length || !SplitMaskOf(native.Lines).SequenceEqual(SplitMaskOf(managed.Lines)))
        throw new InvalidOperationException(name + " 分水嶺和 C# 後備不同");
    for (int i = 0; i < native.Basins.Length; i++)
    {
        if (!SplitMaskOf(native.Basins[i]).SequenceEqual(SplitMaskOf(managed.Basins[i])))
            throw new InvalidOperationException(name + " 盆地和 C# 後備不同");
    }
    if (nativeMerged.Length != managedMerged.Length)
        throw new InvalidOperationException(name + " 合併盆地數和 C# 後備不同");
    for (int i = 0; i < nativeMerged.Length; i++)
    {
        if (!SplitMaskOf(nativeMerged[i]).SequenceEqual(SplitMaskOf(managedMerged[i])))
            throw new InvalidOperationException(name + " 合併盆地和 C# 後備不同");
    }
}

static Region RegionFromSplitMask(byte[] mask, int width, int height)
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

static byte[] SplitMaskOf(Region region)
{
    var mask = new byte[region.Width * region.Height];
    for (int i = 0; i < region.Rows.Length; i++)
    {
        for (int column = 0; column < region.Lengths[i]; column++)
            mask[region.Rows[i] * region.Width + region.Columns[i] + column] = 255;
    }
    return mask;
}

static void CompareGauge()
{
    if (!NativeCore.IsLoaded)
        throw new InvalidOperationException("沒有載入 vizion_core：" + NativeCore.LoadDetail);

    ExpectGaugeNear("兩點距離", Operators.DistancePp(0, 0, 3, 4), 5, 1e-12);
    ExpectGaugeNear("點線距離", Operators.DistancePl(20, 0, 0, 10, 50, 10), 10, 1e-12);
    ExpectGaugeNear("延長線上的點線距離", Operators.DistancePl(0, 0, 0, 10, 0, 20), 0, 1e-12);
    ExpectGaugeNear("線段外的點段距離", Operators.DistancePs(0, 0, 0, 10, 0, 20), 10, 1e-12);
    ExpectGaugeNear("線段上的點段距離", Operators.DistancePs(0, 15, 0, 10, 0, 20), 0, 1e-12);
    ExpectGaugeNear("退化線段", Operators.DistancePs(5, 5, 1, 1, 1, 1), Math.Sqrt(32), 1e-12);
    ExpectGaugeThrow(() => Operators.DistancePl(0, 0, 1, 1, 1, 1), "重疊");
    if (!double.IsNaN(Operators.DistancePp(double.NaN, 0, 1, 1)))
        throw new InvalidOperationException("NaN 座標的兩點距離應是 NaN");
    if (!double.IsPositiveInfinity(Operators.DistancePp(0, 0, double.PositiveInfinity, 0)))
        throw new InvalidOperationException("無限大座標的兩點距離應是無限大");

    var near = new Region(8, 8, new[] { 2 }, new[] { 4 }, new[] { 3 });
    var far = new Region(8, 8, new[] { 6 }, new[] { 1 }, new[] { 1 });
    var empty = new Region(8, 8, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    ExpectGaugeNear("區域到直線", Operators.DistanceLr(new[] { near }, 0, 0, 0, 10)[0], 2, 1e-12);
    double[] both = Operators.DistanceLr(new[] { empty, near, far }, 0, 0, 0, 10);
    if (both.Length != 2 || Math.Abs(both[0] - 2) > 1e-12 || Math.Abs(both[1] - 6) > 1e-12)
        throw new InvalidOperationException($"多物件距離應是 2 與 6，得到 {string.Join(",", both)}");
    ExpectGaugeThrow(() => Operators.DistanceLr(new[] { empty }, 0, 0, 0, 10), "空");
    ExpectGaugeThrow(() => Operators.DistanceLr(new[] { near }, 1, 1, 1, 1), "重疊");

    var step = new byte[30 * 180];
    Array.Fill(step, (byte)20);
    for (int row = 0; row < 30; row++)
        for (int col = 100; col < 180; col++)
            step[row * 180 + col] = 200;
    var stepImage = ImageBuffer.Gray(180, 30, step);
    var hit = Operators.GaugePoint(stepImage, 15, 40, 15, 160, 1, 8, "all", "best");
    if (hit.Hits.Length != 1 || Math.Abs(hit.Hits[0].Column - 99.5) > 0.45)
        throw new InvalidOperationException($"合成階躍應在行 99.5，得到 {hit.Hits[0].Column}");
    ExpectGaugeThrow(() => Operators.GaugePoint(stepImage, 15, 40, 15, 160, 1, 8, "negative", "best"), "找不到邊緣");
    ExpectGaugeThrow(() => Operators.GaugePoint(stepImage, 15, -20, 15, 20, 1, 8, "all", "best"), "找不到邊緣");
    var blocked = Operators.ReduceDomain(stepImage, Operators.Rectangle(stepImage, 0, 0, 29, 90));
    ExpectGaugeThrow(() => Operators.GaugePoint(blocked, 15, 40, 15, 160, 1, 8, "all", "best"), "找不到邊緣");
    ExpectGaugeThrow(() => Operators.GaugeCircle(stepImage, 15, 90, 0, 8), "Radius");
    ExpectGaugeThrow(() => Operators.GaugeLine(stepImage, 15, 40, 15, 40, 8), "直線量規");

    var image = Operators.ReadImage(SampleFile("gauge.png"));
    var point = Operators.GaugePoint(image, 110, 80, 110, 220, 1, 8, "all", "first");
    ExpectGaugeNear("點的列", point.Hits[0].Row, 110.0, 1e-9);
    ExpectGaugeNear("點的行", point.Hits[0].Column, 107.5, 1e-9);
    ExpectGaugeNear("點的梯度", point.Hits[0].Amplitude, 74.42597255672143, 1e-9);
    ExpectGaugeNear("點的距離", point.Hits[0].Distance, 27.5, 1e-9);
    var line = Operators.GaugeLine(image, 200, 380, 200, 480, 12, 1, 8, "all", "best");
    ExpectGaugeNear("直線列1", line.Row1, 199.5, 1e-9);
    ExpectGaugeNear("直線行1", line.Column1, 380.0, 1e-9);
    ExpectGaugeNear("直線列2", line.Row2, 199.5, 1e-9);
    ExpectGaugeNear("直線行2", line.Column2, 480.0, 1e-9);
    ExpectGaugeNear("直線角", line.Angle, 0.0, 1e-9);
    if (line.Used != 26)
        throw new InvalidOperationException($"直線點數應是 26，得到 {line.Used}");
    var shortLine = Operators.GaugeLine(image, 200, 400, 200, 401, 12, 1, 8, "all", "best");
    ExpectGaugeNear("短直線列", shortLine.Row1, 199.5, 1e-6);
    var circle = Operators.GaugeCircle(image, 110, 150, 42, 12, 1, 8, "all", "best");
    ExpectGaugeNear("圓心列", circle.Row, 109.99810886686654, 1e-8);
    ExpectGaugeNear("圓心行", circle.Column, 149.99937420773622, 1e-8);
    ExpectGaugeNear("半徑", circle.Radius, 41.96384152183942, 1e-8);
    if (circle.Used != 66)
        throw new InvalidOperationException($"圓點數應是 66，得到 {circle.Used}");
    var rect = Operators.GaugeRectangle(image, 244.5, 429.5, 0, 70, 45, 12, 1, 8, "all", "best");
    ExpectGaugeNear("矩形列", rect.Row, 244.5, 1e-8);
    ExpectGaugeNear("矩形行", rect.Column, 429.5, 1e-8);
    ExpectGaugeNear("矩形角", rect.Phi, 0.0, 1e-8);
    ExpectGaugeNear("矩形半長", rect.Length1, 70.0, 1e-8);
    ExpectGaugeNear("矩形半寬", rect.Length2, 45.0, 1e-8);
    if (rect.Used != 100)
        throw new InvalidOperationException($"矩形點數應是 100，得到 {rect.Used}");
    var wedge = Operators.GaugeWedge(image, 340, 170, 24, 58, 0.35, 1.8, 10, 1, 8, "all", "best");
    ExpectGaugeNear("扇形列", wedge.Row, 339.6266792413941, 1e-8);
    ExpectGaugeNear("扇形行", wedge.Column, 169.97019350751626, 1e-8);
    ExpectGaugeNear("內半徑", wedge.Radius1, 24.280332822757654, 1e-8);
    ExpectGaugeNear("外半徑", wedge.Radius2, 58.34835310108747, 1e-8);
    ExpectGaugeNear("扇形起角", wedge.AngleStart, 0.3574274036228304, 1e-8);
    ExpectGaugeNear("扇形張角", wedge.AngleExtent, 1.7899241551174587, 1e-8);
    if (wedge.Used != 51)
        throw new InvalidOperationException($"扇形點數應是 51，得到 {wedge.Used}");
    var polygon = Operators.GaugePolygon(image, new[] { 200.0, 200, 290, 290 }, new[] { 360.0, 500, 500, 360 }, 12, 1, 8, "all", "best", 1);
    double[] expectRows = { 199.5, 199.5, 289.5, 289.5 };
    double[] expectCols = { 359.5, 499.5, 499.5, 359.5 };
    if (polygon.Rows.Length != 4 || polygon.Used != 100)
        throw new InvalidOperationException($"多邊形應有 4 點、用 100 點，得到 {polygon.Rows.Length} {polygon.Used}");
    for (int i = 0; i < 4; i++)
    {
        ExpectGaugeNear("多邊形列 " + i, polygon.Rows[i], expectRows[i], 1e-8);
        ExpectGaugeNear("多邊形行 " + i, polygon.Columns[i], expectCols[i], 1e-8);
    }
    var opened = Operators.GaugePolygon(image, new[] { 200.0, 200, 290 }, new[] { 360.0, 500, 500 }, 12, 1, 8, "all", "best", 0);
    ExpectGaugeNear("開放端點列", opened.Rows[0], 199.5, 1e-8);
    ExpectGaugeNear("開放端點行", opened.Columns[0], 360.0, 1e-8);
    if (opened.Used != 50)
        throw new InvalidOperationException($"開放多邊形點數應是 50，得到 {opened.Used}");

    var beside = new Region(8, 8, new[] { 2 }, new[] { 4 }, new[] { 3 });
    var farPixel = new Region(8, 8, new[] { 6 }, new[] { 1 }, new[] { 1 });
    ExpectGaugeNear("區域到線段延長線", Operators.DistanceSr(new[] { beside }, 0, 0, 0, 3)[0], Math.Sqrt(5), 1e-12);
    ExpectGaugeNear("區域在線段旁", Operators.DistanceSr(new[] { beside }, 0, 4, 0, 6)[0], 2, 1e-12);
    double[] segmentBoth = Operators.DistanceSr(new[] { empty, beside, farPixel }, 0, 0, 0, 3);
    if (segmentBoth.Length != 2 || Math.Abs(segmentBoth[0] - Math.Sqrt(5)) > 1e-12 || Math.Abs(segmentBoth[1] - 6) > 1e-12)
        throw new InvalidOperationException($"多物件線段距離應是 √5 與 6，得到 {string.Join(",", segmentBoth)}");
    ExpectGaugeThrow(() => Operators.DistanceSr(new[] { empty }, 0, 0, 0, 10), "空");
    ExpectGaugeThrow(() => Operators.DistanceSr(new[] { beside }, 1, 1, 1, 1), "重疊");
    if (!double.IsNaN(Operators.DistanceSr(new[] { beside }, double.NaN, 0, 0, 10)[0]))
        throw new InvalidOperationException("NaN 線段的區域距離應是 NaN");

    var lineContour = new[] { new EdgePoint(2, 4), new EdgePoint(2, 6) };
    var shortContour = new[] { new EdgePoint(2, 4) };
    var laterContour = new[] { new EdgePoint(6, 1), new EdgePoint(6, 2) };
    ExpectGaugeNear("輪廓到直線", Operators.DistanceLc(new[] { lineContour }, 0, 0, 0, 10)[0], 2, 1e-12);
    ExpectGaugeNear("略過短輪廓", Operators.DistanceLc(new[] { shortContour, laterContour }, 0, 0, 0, 10)[0], 6, 1e-12);
    ExpectGaugeThrow(() => Operators.DistanceLc(new[] { shortContour }, 0, 0, 0, 10), "空");
    ExpectGaugeThrow(() => Operators.DistanceLc(new[] { lineContour }, 1, 1, 1, 1), "重疊");
    if (!double.IsNaN(Operators.DistanceLc(new[] { new[] { new EdgePoint(double.NaN, 2), new EdgePoint(2, 6) } }, 0, 0, 0, 10)[0]))
        throw new InvalidOperationException("NaN 輪廓點的直線距離應是 NaN");

    var openSquare = new[] { new EdgePoint(2, 2), new EdgePoint(2, 8), new EdgePoint(8, 8), new EdgePoint(8, 2) };
    ExpectGaugeNear("輪廓到線段", Operators.DistanceSc(new[] { lineContour }, 0, 0, 0, 10)[0], 2, 1e-12);
    ExpectGaugeNear("輪廓與線段相交", Operators.DistanceSc(new[] { lineContour }, 1, 5, 3, 5)[0], 0, 1e-12);
    ExpectGaugeNear("開放輪廓不封閉", Operators.DistanceSc(new[] { openSquare }, 4, 1, 4, 3)[0], 2, 1e-12);
    ExpectGaugeNear("線段靠近開放端", Operators.DistanceSc(new[] { openSquare }, 5, 1, 5, 3)[0], 3, 1e-12);
    ExpectGaugeNear("端點落在輪廓上", Operators.DistanceSc(new[] { lineContour }, 2, 6, 4, 6)[0], 0, 1e-12);
    ExpectGaugeThrow(() => Operators.DistanceSc(new[] { lineContour }, 2, 5, 2, 5), "重疊");

    ExpectGaugeNear("平行線段", Operators.DistanceSs(0, 0, 0, 10, 5, 0, 5, 10), 5, 1e-12);
    ExpectGaugeNear("相交線段", Operators.DistanceSs(0, 0, 10, 10, 0, 10, 10, 0), 0, 1e-12);
    ExpectGaugeNear("端點相碰", Operators.DistanceSs(0, 0, 0, 10, 0, 10, 5, 10), 0, 1e-12);
    ExpectGaugeNear("共線重疊", Operators.DistanceSs(0, 0, 0, 10, 0, 5, 0, 15), 0, 1e-12);
    ExpectGaugeNear("共線空隙", Operators.DistanceSs(0, 0, 0, 10, 0, 12, 0, 20), 2, 1e-12);
    ExpectGaugeNear("退化線段距離", Operators.DistanceSs(1, 1, 1, 1, 0, 0, 0, 10), 1, 1e-12);
    if (!double.IsNaN(Operators.DistanceSs(double.NaN, 0, 0, 10, 5, 0, 5, 10)))
        throw new InvalidOperationException("第一個端點是 NaN 時線段距離應是 NaN");
    ExpectGaugeNear("後面的 NaN 不蓋掉有限距離", Operators.DistanceSs(0, 0, 0, 10, double.NaN, 0, 5, 10), 5, 1e-12);

    var foot = Operators.ProjectionPl(5, 4, 0, 0, 0, 10);
    ExpectGaugeNear("垂足列", foot.Row, 0, 1e-12);
    ExpectGaugeNear("垂足行", foot.Column, 4, 1e-12);
    var extended = Operators.ProjectionPl(0, 20, 0, 0, 0, 10);
    ExpectGaugeNear("延長線垂足行", extended.Column, 20, 1e-12);
    var collapsed = Operators.ProjectionPl(5, 4, 2, 3, 2, 3);
    ExpectGaugeNear("重合垂足列", collapsed.Row, 2, 1e-12);
    ExpectGaugeNear("重合垂足行", collapsed.Column, 3, 1e-12);

    ExpectGaugeNear("點在圓內", Operators.DistancePc(110, 150, 110, 150, 42), 42, 1e-12);
    ExpectGaugeNear("點在圓周", Operators.DistancePc(110, 192, 110, 150, 42), 0, 1e-12);
    ExpectGaugeNear("負半徑", Operators.DistancePc(110, 160, 110, 150, -42), 32, 1e-12);
    ExpectGaugeNear("零半徑", Operators.DistancePc(110, 160, 110, 150, 0), 10, 1e-12);
    if (!double.IsNaN(Operators.DistancePc(double.NaN, 160, 110, 150, 42)))
        throw new InvalidOperationException("NaN 點的圓周距離應是 NaN");

    ExpectGaugeNear("直角", Operators.AngleLl(0, 0, 0, 10, 0, 0, 10, 0), Math.PI / 2, 1e-12);
    ExpectGaugeNear("反向平行", Operators.AngleLl(0, 0, 0, 10, 0, 10, 0, 0), 0, 1e-12);
    ExpectGaugeNear("四十五度", Operators.AngleLl(0, 0, 0, 10, 0, 0, 10, 10), Math.PI / 4, 1e-12);
    ExpectGaugeThrow(() => Operators.AngleLl(0, 0, 0, 0, 0, 0, 10, 0), "第一條");
    ExpectGaugeThrow(() => Operators.AngleLl(0, 0, 0, 10, 1, 1, 1, 1), "第二條");
    double nanAngle = Operators.AngleLl(double.NaN, 0, 0, 10, 0, 0, 10, 0);
    if (double.IsNaN(nanAngle) || Math.Abs(nanAngle - Math.PI / 2) > 1e-12)
        throw new InvalidOperationException($"NaN 夾角應是 π/2，得到 {nanAngle}");

    var cross = Operators.IntersectionLl(0, 10, 50, 10, 20, 0, 20, 40);
    ExpectGaugeNear("交點列", cross.Row, 20, 1e-12);
    ExpectGaugeNear("交點行", cross.Column, 10, 1e-12);
    var extendedHit = Operators.IntersectionLl(0, 0, 0, 10, 5, 20, 15, 20);
    ExpectGaugeNear("延長線交點行", extendedHit.Column, 20, 1e-12);
    ExpectGaugeThrow(() => Operators.IntersectionLl(0, 0, 0, 10, 2, 0, 2, 10), "平行");
    ExpectGaugeThrow(() => Operators.IntersectionLl(0, 0, 0, 0, 0, 0, 10, 0), "平行");

    ExpectGaugeNear("朝右", Operators.AngleLx(0, 0, 0, 10), 0, 1e-12);
    ExpectGaugeNear("朝左", Operators.AngleLx(0, 10, 0, 0), Math.PI, 1e-12);
    ExpectGaugeNear("朝下", Operators.AngleLx(0, 0, 10, 0), Math.PI / 2, 1e-12);
    ExpectGaugeNear("朝上", Operators.AngleLx(10, 0, 0, 0), -Math.PI / 2, 1e-12);
    ExpectGaugeThrow(() => Operators.AngleLx(1, 1, 1, 1), "重合");
    ExpectGaugeNear("無向朝左", Operators.LineOrientation(0, 10, 0, 0), 0, 1e-12);
    ExpectGaugeNear("無向朝下", Operators.LineOrientation(0, 0, 10, 0), Math.PI / 2, 1e-12);
    ExpectGaugeNear("無向朝上", Operators.LineOrientation(10, 0, 0, 0), -Math.PI / 2, 1e-12);
    ExpectGaugeThrow(() => Operators.LineOrientation(1, 1, 1, 1), "重合");

    var placed = Operators.LinePosition(0, 0, 0, 10);
    ExpectGaugeNear("直線中點列", placed.RowCenter, 0, 1e-12);
    ExpectGaugeNear("直線中點行", placed.ColumnCenter, 5, 1e-12);
    ExpectGaugeNear("直線長度", placed.Length, 10, 1e-12);
    ExpectGaugeNear("直線方向", placed.Phi, 0, 1e-12);
    ExpectGaugeThrow(() => Operators.LinePosition(1, 1, 1, 1), "重合");
    if (!double.IsNaN(Operators.LinePosition(double.NaN, 0, 0, 10).Length))
        throw new InvalidOperationException("NaN 端點的直線長度應是 NaN");

    var crossed = Operators.IntersectionSegments(0, 0, 10, 10, 0, 10, 10, 0);
    ExpectGaugeNear("線段交點列", crossed.Row, 5, 1e-12);
    ExpectGaugeNear("線段交點行", crossed.Column, 5, 1e-12);
    if (crossed.Overlapping != 1)
        throw new InvalidOperationException("交叉線段應相交");
    var missed = Operators.IntersectionSegments(0, 0, 0, 10, 5, 0, 5, 10);
    if (missed.Overlapping != 0 || missed.Row != 0 || missed.Column != 0)
        throw new InvalidOperationException("不相交線段應回傳 0");
    var touched = Operators.IntersectionSegments(0, 0, 0, 10, 0, 10, 5, 10);
    if (touched.Overlapping != 1 || Math.Abs(touched.Column - 10) > 1e-12)
        throw new InvalidOperationException($"端點相碰應相交，得到 {touched.Row},{touched.Column},{touched.Overlapping}");
    var overlap = Operators.IntersectionSegments(0, 0, 0, 10, 0, 5, 0, 15);
    if (overlap.Overlapping != 1 || Math.Abs(overlap.Column - 10) > 1e-12)
        throw new InvalidOperationException($"共線重疊應回傳第一條線段落在第二條上的端點，得到 {overlap.Column}");
    var gap = Operators.IntersectionSegments(0, 0, 0, 10, 0, 12, 0, 20);
    if (gap.Overlapping != 0)
        throw new InvalidOperationException("共線空隙不應相交");
    var collapsedSeg = Operators.IntersectionSegments(1, 1, 1, 1, 0, 0, 0, 10);
    if (collapsedSeg.Overlapping != 0)
        throw new InvalidOperationException("退化線段不在另一條上時不應相交");

    var linesHit = Operators.IntersectionLines(0, 0, 0, 80, 0, 20, 40, 20);
    ExpectGaugeNear("直線交點列", linesHit.Row, 0, 1e-12);
    ExpectGaugeNear("直線交點行", linesHit.Column, 20, 1e-12);
    if (linesHit.Overlapping != 1)
        throw new InvalidOperationException("相交直線應有交點");
    var parallel = Operators.IntersectionLines(0, 0, 0, 10, 2, 0, 2, 10);
    if (parallel.Overlapping != 0 || parallel.Row != 0 || parallel.Column != 0)
        throw new InvalidOperationException("平行直線應回傳 0");
    ExpectGaugeThrow(() => Operators.IntersectionLines(0, 0, 0, 0, 0, 0, 10, 0), "重疊");

    var onSegment = Operators.IntersectionSegmentLine(10, 0, 10, 40, 0, 20, 40, 20);
    ExpectGaugeNear("線段與直線交點列", onSegment.Row, 10, 1e-12);
    ExpectGaugeNear("線段與直線交點行", onSegment.Column, 20, 1e-12);
    var outside = Operators.IntersectionSegmentLine(10, 0, 10, 10, 0, 20, 40, 20);
    if (outside.Overlapping != 0)
        throw new InvalidOperationException("交點在線段外應回傳 0");

    var through = Operators.IntersectionLineCircle(0, -10, 0, 10, 0, 0, 5);
    if (through.Rows.Length != 2 || Math.Abs(through.Columns[0] + 5) > 1e-12 || Math.Abs(through.Columns[1] - 5) > 1e-12)
        throw new InvalidOperationException("直線貫穿圓應有兩個交點");
    var tangent = Operators.IntersectionLineCircle(5, -10, 5, 10, 0, 0, 5);
    if (tangent.Rows.Length != 1 || Math.Abs(tangent.Rows[0] - 5) > 1e-12 || Math.Abs(tangent.Columns[0]) > 1e-12)
        throw new InvalidOperationException("直線與圓相切應只有一個交點");
    if (Operators.IntersectionLineCircle(8, -10, 8, 10, 0, 0, 5).Rows.Length != 0)
        throw new InvalidOperationException("直線與圓相離應沒有交點");
    ExpectGaugeThrow(() => Operators.IntersectionLineCircle(0, -10, 0, 10, 0, 0, -5), "負");
    var zeroCircle = Operators.IntersectionLineCircle(0, -10, 0, 10, 0, 0, 0);
    if (zeroCircle.Rows.Length != 1 || Math.Abs(zeroCircle.Rows[0]) > 1e-12 || Math.Abs(zeroCircle.Columns[0]) > 1e-12)
        throw new InvalidOperationException("零半徑應在圓心相交");
    ExpectGaugeThrow(() => Operators.IntersectionLineCircle(0, 0, 0, 0, 0, 0, 5), "重合");

    ExpectGaugeNear("平行線段到直線", Operators.DistanceSl(0, 0, 0, 10, 5, 0, 5, 20), 5, 1e-12);
    ExpectGaugeNear("線段穿過直線", Operators.DistanceSl(0, 0, 10, 10, 0, 10, 10, 0), 0, 1e-12);
    ExpectGaugeNear("端點落在直線上", Operators.DistanceSl(0, 0, 0, 10, 0, 0, 5, 0), 0, 1e-12);
    ExpectGaugeThrow(() => Operators.DistanceSl(0, 0, 0, 10, 1, 1, 1, 1), "重合");

    var twoCircles = Operators.IntersectionCircles(0, 0, 5, 0, 6, 5);
    if (twoCircles.Rows.Length != 2 || Math.Abs(twoCircles.Rows[0] + 4) > 1e-12 || Math.Abs(twoCircles.Rows[1] - 4) > 1e-12 || Math.Abs(twoCircles.Columns[0] - 3) > 1e-12)
        throw new InvalidOperationException("兩圓相交的交點順序不對");
    var outerTouch = Operators.IntersectionCircles(0, 0, 5, 0, 10, 5);
    if (outerTouch.Rows.Length != 1 || Math.Abs(outerTouch.Columns[0] - 5) > 1e-12)
        throw new InvalidOperationException("兩圓外切應只有一個交點");
    var innerTouch = Operators.IntersectionCircles(0, 0, 5, 0, 2, 3);
    if (innerTouch.Rows.Length != 1 || Math.Abs(innerTouch.Columns[0] - 5) > 1e-12)
        throw new InvalidOperationException("兩圓內切應只有一個交點");
    if (Operators.IntersectionCircles(0, 0, 5, 0, 20, 5).Rows.Length != 0)
        throw new InvalidOperationException("兩圓外離應沒有交點");
    if (Operators.IntersectionCircles(0, 0, 5, 0, 1, 1).Rows.Length != 0)
        throw new InvalidOperationException("兩圓內含應沒有交點");
    if (Operators.IntersectionCircles(0, 0, 5, 0, 0, 3).Rows.Length != 0)
        throw new InvalidOperationException("同心不同半徑應沒有交點");
    ExpectGaugeThrow(() => Operators.IntersectionCircles(0, 0, 5, 0, 0, 5), "重合");
    ExpectGaugeThrow(() => Operators.IntersectionCircles(0, 0, -5, 0, 6, 5), "負");

    var half = Operators.IntersectionSegmentCircle(0, 0, 0, 10, 0, 0, 5);
    if (half.Rows.Length != 1 || Math.Abs(half.Columns[0] - 5) > 1e-12)
        throw new InvalidOperationException("半條線段應只留下線段上的交點");
    if (Operators.IntersectionSegmentCircle(0, 8, 0, 10, 0, 0, 5).Rows.Length != 0)
        throw new InvalidOperationException("線段沒碰到圓時應沒有交點");

    ExpectGaugeThrow(() => Operators.GenMeasureRectangle2(20, 40, 0, 0.5, 1, 80, 40, "bilinear"), "Length1");
    ExpectGaugeThrow(() => Operators.GenMeasureRectangle2(20, 40, 0, 20, -1, 80, 40, "bilinear"), "Length2");
    ExpectGaugeThrow(() => Operators.GenMeasureRectangle2(20, 40, 0, 20, 1, 1, 40, "bilinear"), "Width");
    ExpectGaugeThrow(() => Operators.GenMeasureRectangle2(20, 40, 0, 20, 1, 80, 40, "lanczos"), "Interpolation");

    var step40 = new byte[40 * 80];
    Array.Fill(step40, (byte)20);
    for (int row = 0; row < 40; row++)
        for (int col = 40; col < 80; col++)
            step40[row * 80 + col] = 200;
    var measureImage = ImageBuffer.Gray(80, 40, step40);
    var bilinearHandle = Operators.GenMeasureRectangle2(20, 40, 0, 20, 1, 80, 40, "bilinear");
    var bilinearEdge = Operators.MeasurePos(measureImage, bilinearHandle, 1, 8, "all", "all");
    if (bilinearEdge.Rows.Length != 1)
        throw new InvalidOperationException($"雙線性量測應找到 1 個邊緣，得到 {bilinearEdge.Rows.Length}");
    ExpectGaugeNear("雙線性邊緣列", bilinearEdge.Rows[0], 20, 1e-9);
    ExpectGaugeNear("雙線性邊緣行", bilinearEdge.Columns[0], 39.5, 1e-9);
    ExpectGaugeNear("雙線性梯度", bilinearEdge.Amplitudes[0], 60.58901368348842, 1e-9);
    ExpectGaugeNear("雙線性距離", bilinearEdge.Distances[0], 19.5, 1e-9);
    var nearestHandle = Operators.GenMeasureRectangle2(20, 40, 0, 20, 0, 80, 40, "nearest_neighbor");
    var nearestEdge = Operators.MeasurePos(measureImage, nearestHandle, 1, 8, "all", "all");
    ExpectGaugeNear("最近鄰邊緣行", nearestEdge.Columns[0], 39.25, 1e-9);
    ExpectGaugeNear("最近鄰梯度", nearestEdge.Amplitudes[0], 67.65997505156498, 1e-9);
    var bicubicHandle = Operators.GenMeasureRectangle2(20, 40, 0, 20, 1, 80, 40, "bicubic");
    var bicubicEdge = Operators.MeasurePos(measureImage, bicubicHandle, 1, 8, "all", "all");
    ExpectGaugeNear("三次邊緣行", bicubicEdge.Columns[0], 39.5, 1e-9);
    ExpectGaugeNear("三次梯度", bicubicEdge.Amplitudes[0], 63.18771075127178, 1e-9);
    if (Operators.MeasurePos(measureImage, bilinearHandle, 1, 8, "negative", "all").Rows.Length != 0)
        throw new InvalidOperationException("負向邊緣不該出現在由暗到亮的階躍上");
    var outsideHandle = Operators.GenMeasureRectangle2(20, -30, 0, 10, 1, 80, 40, "bilinear");
    if (Operators.MeasurePos(measureImage, outsideHandle, 1, 8, "all", "all").Rows.Length != 0)
        throw new InvalidOperationException("量測矩形在影像外應找不到邊緣");
    var wrongSize = ImageBuffer.Gray(40, 20, new byte[40 * 20]);
    ExpectGaugeThrow(() => Operators.MeasurePos(wrongSize, bilinearHandle, 1, 8, "all", "all"), "影像是");
    Operators.CloseMeasure(bilinearHandle);
    ExpectGaugeThrow(() => Operators.MeasurePos(measureImage, bilinearHandle, 1, 8, "all", "all"), "close_measure");
    ExpectGaugeThrow(() => Operators.CloseMeasure(bilinearHandle), "close_measure");
    ExpectGaugeThrow(() => Operators.MeasurePos(measureImage, null!, 1, 8, "all", "all"), "MeasureHandle");

    var pairImageBytes = new byte[80 * 200];
    Array.Fill(pairImageBytes, (byte)30);
    for (int row = 0; row < 80; row++)
    {
        for (int col = 40; col < 70; col++)
            pairImageBytes[row * 200 + col] = 200;
        for (int col = 110; col < 150; col++)
            pairImageBytes[row * 200 + col] = 200;
    }
    var pairImage = ImageBuffer.Gray(200, 80, pairImageBytes);
    var pairHandle = Operators.GenMeasureRectangle2(40, 100, 0, 90, 2, 200, 80, "bilinear");
    var allPairs = Operators.MeasurePairs(pairImage, pairHandle, 1, 20, "all", "all");
    if (allPairs.RowFirst.Length != 2)
        throw new InvalidOperationException($"兩條亮帶應有 2 對邊緣，得到 {allPairs.RowFirst.Length}");
    ExpectGaugeNear("第一對起點行", allPairs.ColumnFirst[0], 39.5, 1e-9);
    ExpectGaugeNear("第一對終點行", allPairs.ColumnSecond[0], 69.5, 1e-9);
    ExpectGaugeNear("第一對對內距離", allPairs.IntraDistance[0], 30, 1e-9);
    ExpectGaugeNear("第一對對間距離", allPairs.InterDistance[0], 29.5, 1e-9);
    ExpectGaugeNear("第二對對內距離", allPairs.IntraDistance[1], 40, 1e-9);
    ExpectGaugeNear("第二對對間距離", allPairs.InterDistance[1], 40, 1e-9);
    var lastPair = Operators.MeasurePairs(pairImage, pairHandle, 1, 20, "all", "last");
    if (lastPair.RowFirst.Length != 1)
        throw new InvalidOperationException("Select last 應只留最後一對");
    ExpectGaugeNear("最後一對起點行", lastPair.ColumnFirst[0], 109.5, 1e-9);
    ExpectGaugeNear("最後一對對間距離", lastPair.InterDistance[0], 99.5, 1e-9);
    var negativePair = Operators.MeasurePairs(pairImage, pairHandle, 1, 20, "negative", "all");
    if (negativePair.RowFirst.Length != 1 || negativePair.AmplitudeFirst[0] >= 0)
        throw new InvalidOperationException("negative 應留下第一個邊緣為負的那一對");
    ExpectGaugeNear("負向配對起點行", negativePair.ColumnFirst[0], 69.5, 1e-9);
    ExpectGaugeNear("負向配對對內距離", negativePair.IntraDistance[0], 40, 1e-9);
    if (Operators.MeasurePairs(measureImage, Operators.GenMeasureRectangle2(20, 40, 0, 20, 1, 80, 40, "bilinear"), 1, 8, "negative", "all").RowFirst.Length != 0)
        throw new InvalidOperationException("只有正向邊緣時 negative 配對應是空的");
    ExpectGaugeThrow(() => Operators.MeasurePairs(wrongSize, pairHandle, 1, 20, "all", "all"), "影像是");
    Operators.CloseMeasure(pairHandle);
    ExpectGaugeThrow(() => Operators.MeasurePairs(pairImage, pairHandle, 1, 20, "all", "all"), "close_measure");
    ExpectGaugeThrow(() => Operators.MeasurePairs(pairImage, null!, 1, 20, "all", "all"), "MeasureHandle");

    var metroBytes = new byte[80 * 200];
    Array.Fill(metroBytes, (byte)30);
    for (int row = 40; row < 80; row++)
        for (int col = 0; col < 200; col++)
            metroBytes[row * 200 + col] = 190;
    var metroImage = ImageBuffer.Gray(200, 80, metroBytes);
    var emptyModel = Operators.CreateMetrologyModel();
    ExpectGaugeThrow(() => Operators.ApplyMetrologyModel(metroImage, emptyModel), "還沒有物件");
    ExpectGaugeThrow(() => Operators.SetMetrologyModelImageSize(emptyModel, 1, 80), "Width");
    var metro = Operators.CreateMetrologyModel();
    Operators.SetMetrologyModelImageSize(metro, 200, 80);
    ExpectGaugeThrow(() => Operators.AddMetrologyObjectLineMeasure(metro, 40, 20, 40, 160, 0.5, 1, 1, 20, "", ""), "MeasureLength1");
    int lineIndex = Operators.AddMetrologyObjectLineMeasure(metro, 40, 30, 40, 160, 12, 2, 1, 20, "", "");
    int secondIndex = Operators.AddMetrologyObjectLineMeasure(metro, 40, 40, 40, 150, 12, 1, 1, 20, "", "");
    if (lineIndex != 0 || secondIndex != 1)
        throw new InvalidOperationException("計量物件索引應從 0 開始");
    ExpectGaugeThrow(() => Operators.GetMetrologyObjectResult(metro, "0", "all", "result_type", "all_param"), "還沒有結果");
    ExpectGaugeThrow(() => Operators.ApplyMetrologyModel(ImageBuffer.Gray(20, 20, new byte[400]), metro), "影像是");
    Operators.ApplyMetrologyModel(metroImage, metro);
    var lineParam = Operators.GetMetrologyObjectResult(metro, "0", "all", "result_type", "all_param");
    if (lineParam.Length != 4)
        throw new InvalidOperationException("直線 all_param 應有 4 個值");
    ExpectGaugeNear("計量直線起點列", lineParam[0], 39.5, 0.2);
    var metroBoth = Operators.GetMetrologyObjectResult(metro, "all", "0", "", "all");
    if (metroBoth.Length != 8)
        throw new InvalidOperationException("兩個物件的 all 應接成 8 個值");
    ExpectGaugeThrow(() => Operators.GetMetrologyObjectResult(metro, "3", "all", "result_type", "all_param"), "超出範圍");
    ExpectGaugeThrow(() => Operators.GetMetrologyObjectResult(metro, "0", "1", "result_type", "all_param"), "Instance");
    ExpectGaugeThrow(() => Operators.GetMetrologyObjectResult(metro, "0", "all", "foo", "all_param"), "GenParamName");
    ExpectGaugeThrow(() => Operators.GetMetrologyObjectResult(metro, "0", "all", "result_type", "radius"), "沒有結果");
    var contours = Operators.GetMetrologyObjectResultContour(metro, "all", "all", 2);
    if (contours.Length != 2 || contours[0].Length < 2 || contours[1].Length < 13)
        throw new InvalidOperationException("計量輪廓數量或點數不對");
    ExpectGaugeNear("直線輪廓起點列", contours[0][0].Row, lineParam[0], 1e-9);
    ExpectGaugeNear("直線輪廓終點行", contours[0][^1].Column, lineParam[3], 1e-9);
    ExpectGaugeThrow(() => Operators.GetMetrologyObjectResultContour(metro, "0", "all", 0), "Resolution");
    var blankMetro = Operators.CreateMetrologyModel();
    Operators.SetMetrologyModelImageSize(blankMetro, 200, 80);
    Operators.AddMetrologyObjectLineMeasure(blankMetro, 10, 10, 10, 80, 8, 1, 1, 20, "", "");
    ExpectGaugeThrow(() => Operators.ApplyMetrologyModel(ImageBuffer.Gray(200, 80, Enumerable.Repeat((byte)40, 200 * 80).ToArray()), blankMetro), "找不到足夠的邊緣");
    Operators.ClearMetrologyModel(metro);
    Operators.ClearMetrologyModel(metro);
    ExpectGaugeThrow(() => Operators.ClearMetrologyModel(null!), "MetrologyHandle");
    ExpectGaugeThrow(() => Operators.ApplyMetrologyModel(metroImage, metro), "clear_metrology_model");
    ExpectGaugeThrow(() => Operators.GetMetrologyObjectResult(metro, "0", "all", "result_type", "all_param"), "clear_metrology_model");
    ExpectGaugeThrow(() => Operators.SetMetrologyModelImageSize(metro, 200, 80), "clear_metrology_model");

    var rampBytes = new byte[60 * 80];
    for (int pixel = 0; pixel < rampBytes.Length; pixel++)
        rampBytes[pixel] = (byte)(pixel % 80);
    var ramp = ImageBuffer.Gray(80, 60, rampBytes);
    var profileRect = Operators.GenMeasureRectangle2(30, 40, 0, 10, 0, 80, 60, "bilinear");
    double[] profile = Operators.MeasureProjection(ramp, profileRect);
    if (profile.Length != 41)
        throw new InvalidOperationException($"矩形剖面應有 41 點，得到 {profile.Length}");
    ExpectGaugeNear("剖面起點", profile[0], 30, 1e-6);
    ExpectGaugeNear("剖面中點", profile[20], 40, 1e-6);
    ExpectGaugeNear("剖面終點", profile[40], 50, 1e-6);
    var thresh = Operators.MeasureThresh(ramp, profileRect, 0, 40, "all");
    if (thresh.Rows.Length < 1)
        throw new InvalidOperationException("剖面應跨過門檻 40");
    ExpectGaugeNear("門檻列", thresh.Rows[0], 30, 1e-4);
    ExpectGaugeNear("門檻行", thresh.Columns[0], 40, 1e-4);
    ExpectGaugeNear("門檻距離", thresh.Distances[0], 10, 1e-4);
    Operators.TranslateMeasure(profileRect, 30, 50);
    double[] moved = Operators.MeasureProjection(ramp, profileRect);
    ExpectGaugeNear("平移後剖面起點", moved[0], 40, 1e-6);
    ExpectGaugeNear("平移後剖面終點", moved[^1], 60, 1e-6);
    ExpectGaugeThrow(() => Operators.GenMeasureArc(30, 40, -1, 0, Math.PI, 0, 80, 60, "bilinear"), "半徑");
    ExpectGaugeThrow(() => Operators.GenMeasureArc(30, 40, 10, 0, 0, 0, 80, 60, "bilinear"), "AngleExtent");
    ExpectGaugeThrow(() => Operators.GenMeasureArc(30, 40, 10, 0, Math.PI, -1, 80, 60, "bilinear"), "AnnulusRadius");
    var arc = Operators.GenMeasureArc(30, 40, 10, 0, Math.PI, 0, 80, 60, "bilinear");
    double[] arcProfile = Operators.MeasureProjection(ramp, arc);
    if (arcProfile.Length != 63)
        throw new InvalidOperationException($"圓弧剖面應有 63 點，得到 {arcProfile.Length}");
    ExpectGaugeNear("圓弧剖面起點", arcProfile[0], 50, 1e-4);
    ExpectGaugeNear("圓弧剖面中點", arcProfile[31], 40, 1e-4);
    ExpectGaugeNear("圓弧剖面終點", arcProfile[62], 30, 1e-4);
    var outsideArc = Operators.GenMeasureArc(300, 400, 10, 0, Math.PI, 0, 80, 60, "bilinear");
    if (Operators.MeasureProjection(ramp, outsideArc).Any(double.IsFinite))
        throw new InvalidOperationException("圓弧整段落在影像外時剖面應是空值");
    var arcStepBytes = new byte[60 * 80];
    for (int pixel = 0; pixel < arcStepBytes.Length; pixel++)
        arcStepBytes[pixel] = (byte)(pixel % 80 >= 40 ? 200 : 20);
    var arcStep = ImageBuffer.Gray(80, 60, arcStepBytes);
    var arcEdges = Operators.MeasurePos(arcStep, arc, 1, 8, "all", "all");
    if (arcEdges.Rows.Length < 1)
        throw new InvalidOperationException("圓弧 measure_pos 應找得到邊緣");
    var arcPairs = Operators.MeasurePairs(arcStep, arc, 1, 8, "all", "all");
    if (arcPairs.RowFirst.Length < 0)
        throw new InvalidOperationException("圓弧 measure_pairs 應能執行");
    Operators.CloseMeasure(arc);
    ExpectGaugeThrow(() => Operators.MeasureProjection(ramp, arc), "close_measure");
    ExpectGaugeThrow(() => Operators.TranslateMeasure(arc, 30, 40), "close_measure");
    ExpectGaugeThrow(() => Operators.CloseMeasure(arc), "close_measure");
    ExpectGaugeThrow(() => Operators.MeasureProjection(ramp, profileRect == null ? arc : Operators.GenMeasureRectangle2(30, 40, 0, 10, 0, 40, 40, "bilinear")), "影像是");

    var curve = Operators.CreateFunct1DPairs(new[] { 0.0, 2.0 }, new[] { 10.0, 30.0 });
    ExpectGaugeNear("函數中點", Operators.GetYValueFunct1D(curve, new[] { 1.0 }, "constant")[0], 20, 1e-12);
    ExpectGaugeNear("函數左端 constant", Operators.GetYValueFunct1D(curve, new[] { -1.0 }, "constant")[0], 10, 1e-12);
    ExpectGaugeNear("函數右端 zero", Operators.GetYValueFunct1D(curve, new[] { 3.0 }, "zero")[0], 0, 1e-12);
    ExpectGaugeNear("函數 mirror", Operators.GetYValueFunct1D(curve, new[] { -1.0 }, "mirror")[0], 20, 1e-12);
    ExpectGaugeNear("函數 cyclic", Operators.GetYValueFunct1D(curve, new[] { 3.0 }, "cyclic")[0], 20, 1e-12);
    ExpectGaugeThrow(() => Operators.GetYValueFunct1D(curve, new[] { 3.0 }, "error"), "超出");
    double[] sampled = Operators.SampleFunct1D(curve, 0, 2, 1, "constant");
    if (sampled.Length != 3)
        throw new InvalidOperationException("取樣應有 3 點");
    ExpectGaugeNear("取樣中點", sampled[1], 20, 1e-12);
    ExpectGaugeThrow(() => Operators.SampleFunct1D(curve, 0, 2, 0, "constant"), "XStep");
    ExpectGaugeThrow(() => Operators.CreateFunct1DPairs(new[] { 0.0, 0.0 }, new[] { 1.0, 2.0 }), "嚴格遞增");
    ExpectGaugeThrow(() => Operators.CreateFunct1DPairs(new[] { 0.0 }, new[] { 1.0 }), "至少要兩個點");
    ExpectGaugeThrow(() => Operators.CreateFunct1DArray(new[] { 1.0 }), "至少要兩個數");
    var lineFn = Operators.CreateFunct1DPairs(new[] { 0.0, 2.0 }, new[] { -1.0, 1.0 });
    double[] zeros = Operators.ZeroCrossingsFunct1D(lineFn);
    if (zeros.Length != 1)
        throw new InvalidOperationException("直線函數應有一個零點");
    ExpectGaugeNear("零點", zeros[0], 1, 1e-12);
    var flatZero = Operators.CreateFunct1DPairs(new[] { 0.0, 1.0, 2.0 }, new[] { 0.0, 0.0, 0.0 });
    double[] flatHits = Operators.ZeroCrossingsFunct1D(flatZero);
    if (flatHits.Length != 1 || Math.Abs(flatHits[0]) > 1e-12)
        throw new InvalidOperationException("連續 0 應只留下這一段的起點");
    var arrayFn = Operators.CreateFunct1DArray(new[] { 4.0, 8.0, 6.0 });
    ExpectGaugeNear("陣列函數中點", Operators.GetYValueFunct1D(arrayFn, new[] { 1.0 }, "constant")[0], 8, 1e-12);
    var pairs = Operators.Funct1DToPairs(arrayFn);
    if (pairs.X.Length != 3 || pairs.Y[1] != 8)
        throw new InvalidOperationException("函數節點讀出不對");
    ExpectGaugeNear("梯形積分", Operators.IntegrateFunct1D(curve, 0, 2), 40, 1e-12);
    ExpectGaugeNear("部分積分", Operators.IntegrateFunct1D(curve, 0, 1), 15, 1e-12);
    ExpectGaugeThrow(() => Operators.IntegrateFunct1D(curve, 2, 1), "XMax");
    ExpectGaugeThrow(() => Operators.IntegrateFunct1D(curve, -1, 1), "積分範圍");
    var kink = Operators.CreateFunct1DPairs(new[] { 0.0, 1.0, 2.0 }, new[] { 0.0, 2.0, 2.0 });
    var slope = Operators.DerivateFunct1D(kink, "first");
    ExpectGaugeNear("導數起點", slope.Y[0], 2, 1e-12);
    ExpectGaugeNear("導數中點", slope.Y[1], 1, 1e-12);
    ExpectGaugeNear("二階中點", Operators.DerivateFunct1D(kink, "second").Y[1], -1, 1e-12);
    ExpectGaugeThrow(() => Operators.DerivateFunct1D(kink, "third"), "Mode");
    var inverted = Operators.InvertFunct1D(curve);
    ExpectGaugeNear("反函數", Operators.GetYValueFunct1D(inverted, new[] { 20.0 }, "constant")[0], 1, 1e-12);
    ExpectGaugeThrow(() => Operators.InvertFunct1D(kink), "嚴格");
    var bend = Operators.CreateFunct1DPairs(new[] { 0.0, 1.0, 2.0, 3.0 }, new[] { 0.0, 2.0, -1.0, 0.0 });
    var extrema = Operators.LocalMinMaxFunct1D(bend);
    if (extrema.MinX.Length != 1 || extrema.MaxX.Length != 1 || extrema.MinX[0] != 2 || extrema.MaxX[0] != 1)
        throw new InvalidOperationException("局部極值不對");
    var flat = Operators.LocalMinMaxFunct1D(Operators.CreateFunct1DPairs(new[] { 0.0, 1.0, 2.0 }, new[] { 1.0, 1.0, 1.0 }));
    if (flat.MinX.Length != 0 || flat.MaxX.Length != 0)
        throw new InvalidOperationException("全平函數不應有極值");
    var plateau = Operators.LocalMinMaxFunct1D(Operators.CreateFunct1DPairs(new[] { 0.0, 1.0, 2.0, 3.0 }, new[] { 0.0, 2.0, 2.0, 0.0 }));
    if (plateau.MaxX.Length != 0)
        throw new InvalidOperationException("平台不應算局部最大");
    var absLine = Operators.AbsFunct1D(Operators.CreateFunct1DPairs(new[] { 0.0, 2.0 }, new[] { -1.0, 1.0 }));
    if (absLine.X.Length != 3)
        throw new InvalidOperationException("絕對值應補上零點");
    ExpectGaugeNear("絕對值零點", absLine.X[1], 1, 1e-12);
    var composed = Operators.ComposeFunct1D(curve, Operators.CreateFunct1DPairs(new[] { 0.0, 2.0 }, new[] { 0.0, 2.0 }), "constant");
    ExpectGaugeNear("合成中點", Operators.GetYValueFunct1D(composed, new[] { 1.0 }, "constant")[0], 20, 1e-12);
    ExpectGaugeThrow(() => Operators.ComposeFunct1D(curve, Operators.CreateFunct1DPairs(new[] { 0.0, 1.0 }, new[] { 3.0, 4.0 }), "error"), "超出");
    var leftBox = new Region(80, 60, new[] { 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25 }, Enumerable.Repeat(10, 16).ToArray(), Enumerable.Repeat(21, 16).ToArray());
    var rightBox = new Region(80, 60, new[] { 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25 }, Enumerable.Repeat(42, 16).ToArray(), Enumerable.Repeat(19, 16).ToArray());
    var inside = Operators.DistancePr(leftBox, new[] { 12.0 }, new[] { 12.0 });
    ExpectGaugeNear("點在區域內", inside.Min[0], 0, 1e-6);
    var outsidePoint = Operators.DistancePr(leftBox, new[] { 0.0 }, new[] { 0.0 });
    if (!(outsidePoint.Min[0] > 0) || !(outsidePoint.Max[0] > outsidePoint.Min[0]))
        throw new InvalidOperationException("點在區域外的距離不對");
    ExpectGaugeThrow(() => Operators.DistancePr(leftBox, new[] { -1.0 }, new[] { 0.0 }), "座標超出影像");
    ExpectGaugeThrow(() => Operators.DistancePr(new Region(8, 8, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()), new[] { 0.0 }, new[] { 0.0 }), "區域是空的");
    var regionGap = Operators.DistanceRr(leftBox, rightBox);
    if (!(regionGap.Min > 0) || !(regionGap.Max > regionGap.Min))
        throw new InvalidOperationException("分開的區域距離不對");
    ExpectGaugeNear("重疊區域", Operators.DistanceRr(leftBox, leftBox).Min, 0, 1e-6);
    ExpectGaugeThrow(() => Operators.DistanceRr(leftBox, new Region(10, 10, new[] { 1 }, new[] { 1 }, new[] { 1 })), "尺寸不同");
    var contour = new[] { new[] { new EdgePoint(0, 0), new EdgePoint(10, 10), new EdgePoint(0, 20) } };
    var lineHits = Operators.IntersectionLineContourXld(contour, 5, -5, 5, 25);
    if (lineHits.Rows.Length != 2)
        throw new InvalidOperationException("直線應與折線交於兩點");
    ExpectGaugeNear("交點行", lineHits.Columns[0], 5, 1e-9);
    ExpectGaugeNear("第二交點行", lineHits.Columns[1], 15, 1e-9);
    var miss = Operators.IntersectionLineContourXld(new[] { new[] { new EdgePoint(0, 0) } }, 0, 0, 1, 1);
    if (miss.Rows.Length != 0)
        throw new InvalidOperationException("少於兩點的輪廓不應有交點");
    var parallelHits = Operators.IntersectionLineContourXld(new[] { new[] { new EdgePoint(0, 0), new EdgePoint(0, 10) } }, 2, 0, 2, 10);
    if (parallelHits.Rows.Length != 0)
        throw new InvalidOperationException("平行線不應回傳交點");
    ExpectGaugeThrow(() => Operators.IntersectionLineContourXld(contour, 1, 1, 1, 1), "重疊");
    double batch58 = CompareBatch58();
    double batch59 = CompareBatch59();
    double batch60 = CompareBatch60();
    double batch61 = CompareBatch61();
    double batch62 = CompareBatch62();
    double batch63 = CompareBatch63();
    double batch64 = CompareBatch64();
    double batch65 = CompareBatch65();
    double batch66 = CompareBatch66();
    double batch67 = CompareBatch67();
    double batch68 = CompareBatch68();
    double batch69 = CompareBatch69();
    double batch70 = CompareBatch70();
    double batch71 = CompareBatch71();
    double batch72 = CompareBatch72();
    double batch73 = CompareBatch73();
    double batch74 = CompareBatch74();
    double batch75 = CompareBatch75();
    double batch76 = CompareBatch76();
    double batch77 = CompareBatch77();
    double batch78 = CompareBatch78();

    double nativeManaged = Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(Math.Max(CompareGaugeNativeManaged(image, stepImage, near), batch58), batch59), batch60), batch61), batch62), batch63), batch64), batch65), batch66), batch67), batch68), batch69), batch70), batch71), batch72), batch73), batch74), batch75), batch76), batch77), batch78);
    Console.WriteLine($"量測原生與 C# 最大差 {nativeManaged:0.0e+0}");
    Console.WriteLine("量測自我檢查通過");
}

static double CompareBatch58()
{
    var contour = new[] { new[] { new EdgePoint(0, 0), new EdgePoint(10, 10), new EdgePoint(0, 20) } };
    var segmentHits = Operators.IntersectionSegmentContourXld(contour, 5, 4, 5, 16);
    if (segmentHits.Rows.Length != 2)
        throw new InvalidOperationException("線段應與折線交於兩點");
    ExpectGaugeNear("線段交點行", segmentHits.Columns[0], 5, 1e-9);
    ExpectGaugeNear("線段第二交點行", segmentHits.Columns[1], 15, 1e-9);
    var shortHits = Operators.IntersectionSegmentContourXld(contour, 5, -5, 5, 4);
    if (shortHits.Rows.Length != 0)
        throw new InvalidOperationException("線段外的交點不應回傳");
    var closed = new[] { new[] { new EdgePoint(0, 0), new EdgePoint(0, 10), new EdgePoint(10, 10), new EdgePoint(10, 0), new EdgePoint(0, 0) } };
    var closedHits = Operators.IntersectionSegmentContourXld(closed, 5, -2, 5, 12);
    if (closedHits.Rows.Length != 2)
        throw new InvalidOperationException("封閉輪廓的線段交點數不對");
    var circleHits = Operators.IntersectionCircleContourXld(contour, 5, 10, 5);
    if (circleHits.Rows.Length != 3)
        throw new InvalidOperationException("圓應與折線交於三點");
    var tangent = Operators.IntersectionCircleContourXld(new[] { new[] { new EdgePoint(0, 0), new EdgePoint(0, 20) } }, 5, 10, 5);
    if (tangent.Rows.Length != 1)
        throw new InvalidOperationException("相切應只有一個交點");
    var zeroRadius = Operators.IntersectionCircleContourXld(new[] { new[] { new EdgePoint(0, 4), new EdgePoint(0, 8) } }, 0, 6, 0);
    if (zeroRadius.Rows.Length != 1)
        throw new InvalidOperationException("半徑 0 應在圓心留下交點");
    ExpectGaugeThrow(() => Operators.IntersectionCircleContourXld(contour, 0, 0, -1), "負");
    ExpectGaugeThrow(() => Operators.IntersectionSegmentContourXld(contour, 1, 1, 1, 1), "重疊");
    var shortContour = Operators.IntersectionCircleContourXld(new[] { new[] { new EdgePoint(0, 0) } }, 0, 0, 1);
    if (shortContour.Rows.Length != 0)
        throw new InvalidOperationException("少於兩點的輪廓不應有圓交點");
    double[] ellipse = Operators.DistEllipseContourXld(contour, 5, 10, 0, 10, 10);
    ExpectGaugeNear("橢圓最大距離", ellipse[0], 5, 1e-9);
    double[] center = Operators.DistEllipseContourXld(new[] { new[] { new EdgePoint(5, 10) } }, 5, 10, 0, 8, 3);
    ExpectGaugeNear("橢圓中心距離", center[0], 3, 1e-12);
    ExpectGaugeThrow(() => Operators.DistEllipseContourXld(contour, 0, 0, 0, 0, 1), "半徑");
    ExpectGaugeThrow(() => Operators.DistEllipseContourXld(new[] { Array.Empty<EdgePoint>() }, 0, 0, 0, 1, 1), "空");
    double[] rectangle = Operators.DistRectangle2ContourXld(new[] { new[] { new EdgePoint(5, 10) } }, 5, 10, 0, 4, 2);
    ExpectGaugeNear("矩形內部距離", rectangle[0], 2, 1e-12);
    double[] outside = Operators.DistRectangle2ContourXld(new[] { new[] { new EdgePoint(5, 16) } }, 5, 10, 0, 4, 2);
    ExpectGaugeNear("矩形外部距離", outside[0], 2, 1e-12);
    ExpectGaugeThrow(() => Operators.DistRectangle2ContourXld(contour, 0, 0, 0, -1, 1), "半長");

    var pixels = new byte[2 * 3];
    for (int i = 0; i < pixels.Length; i++)
        pixels[i] = (byte)(i + 1);
    var tiny = ImageBuffer.Gray(3, 2, pixels);
    var flipped = Operators.MirrorImage(tiny, "column");
    if (flipped.Pixels[0] != 3 || flipped.Pixels[2] != 1 || flipped.Pixels[5] != 4)
        throw new InvalidOperationException("左右鏡像不對");
    var upside = Operators.MirrorImage(tiny, "'row'");
    if (upside.Pixels[0] != 4 || upside.Pixels[5] != 3)
        throw new InvalidOperationException("上下鏡像不對");
    var transposed = Operators.MirrorImage(tiny, "diagonal");
    if (transposed.Width != 2 || transposed.Height != 3 || transposed.Pixels[1] != 4 || transposed.Pixels[2] != 2)
        throw new InvalidOperationException("轉置不對");
    ExpectGaugeThrow(() => Operators.MirrorImage(tiny, "both"), "Mode");

    var dotPixels = new byte[16];
    dotPixels[1 * 4 + 1] = 200;
    var dot = ImageBuffer.Gray(4, 4, dotPixels);
    var cubic = Operators.ZoomImageSize(dot, 6, 4, "bicubic");
    if (cubic.Pixels[1 * 6 + 1] != 112)
        throw new InvalidOperationException($"三次縮放半像素應是 112，得到 {cubic.Pixels[1 * 6 + 1]}");
    var linear = Operators.ZoomImageSize(dot, 6, 4, "bilinear");
    if (linear.Pixels[1 * 6 + 1] != 100)
        throw new InvalidOperationException($"雙線性縮放半像素應是 100，得到 {linear.Pixels[1 * 6 + 1]}");
    var same = Operators.ZoomImageFactor(dot, 1, 1, "bicubic");
    if (same.Pixels[1 * 4 + 1] != 200)
        throw new InvalidOperationException("一倍三次縮放應保留亮點");
    var nearest = Operators.ZoomImageFactor(tiny, 0.5, 1, "constant");
    if (nearest.Width != 2 || nearest.Height != 2)
        throw new InvalidOperationException("倍率縮放的尺寸不對");
    ExpectGaugeThrow(() => Operators.ZoomImageFactor(dot, 0, 1, "bilinear"), "倍率");
    ExpectGaugeThrow(() => Operators.ZoomImageFactor(dot, -1, 1, "bilinear"), "倍率");
    ExpectGaugeThrow(() => Operators.ZoomImageSize(dot, 0, 4, "bilinear"), "寬高");
    ExpectGaugeThrow(() => Operators.ZoomImageSize(dot, 4, 4, "lanczos"), "Interpolation");
    var rotated = Operators.RotateImage(dot, 0, "nearest_neighbor");
    if (rotated.Pixels[1 * 4 + 1] != 200)
        throw new InvalidOperationException("零度旋轉應保留亮點");
    ExpectGaugeThrow(() => Operators.RotateImage(dot, 0.2, "lanczos"), "Interpolation");

    var domain = Operators.ReduceDomain(tiny, new Region(3, 2, new[] { 0 }, new[] { 1 }, new[] { 1 }));
    var domainMirror = Operators.MirrorImage(domain, "column");
    if (domainMirror.Domain == null || domainMirror.Domain.Columns[0] != 1)
        throw new InvalidOperationException("鏡像後的定義域不對");
    var domainZoom = Operators.ZoomImageSize(domain, 6, 2, "nearest_neighbor");
    if (domainZoom.Domain == null || domainZoom.Domain.Area == 0)
        throw new InvalidOperationException("縮放後的定義域不應是空的");

    double[] identity = Operators.HomMat2dIdentity();
    if (identity.Length != 6 || identity[0] != 1 || identity[4] != 1 || identity[2] != 0)
        throw new InvalidOperationException("單位矩陣不對");
    double[] moved = Operators.HomMat2dTranslate(identity, 0, -0.5);
    ExpectGaugeNear("平移列", moved[2], 0, 0);
    ExpectGaugeNear("平行", moved[5], -0.5, 0);
    double[] nine = Operators.HomMat2dTranslate(new[] { 1.0, 0, 2, 0, 1, 3, 0, 0, 1 }, 1, 0);
    ExpectGaugeNear("九個數平移", nine[2], 3, 0);
    ExpectGaugeThrow(() => Operators.HomMat2dTranslate(new[] { 1.0, 0, 0 }, 1, 0), "6 個數");
    ExpectGaugeThrow(() => Operators.HomMat2dTranslate(identity, double.NaN, 0), "有限");
    ExpectGaugeThrow(() => Operators.HomMat2dTranslate(new[] { 1.0, 0, double.PositiveInfinity, 0, 1, 0 }, 0, 0), "非有限");

    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managedSegment = Operators.IntersectionSegmentContourXld(contour, 5, -5, 5, 25);
    var managedCircle = Operators.IntersectionCircleContourXld(contour, 5, 10, 5);
    double managedEllipse = Operators.DistEllipseContourXld(contour, 5, 10, 0.2, 12, 7)[0];
    double managedRect = Operators.DistRectangle2ContourXld(contour, 5, 10, 0.3, 4, 2)[0];
    var managedMirror = Operators.MirrorImage(tiny, "diagonal");
    var managedRotate = Operators.RotateImage(dot, 0.35, "bilinear");
    var managedCubicRotate = Operators.RotateImage(dot, 0.35, "bicubic");
    var managedZoom = Operators.ZoomImageSize(dot, 7, 5, "bilinear");
    var managedNear = Operators.ZoomImageFactor(dot, 1.5, 0.5, "nearest_neighbor");
    var managedHalf = Operators.ZoomImageSize(tiny, 2, 1, "bilinear");
    double[] managedHom = Operators.HomMat2dTranslate(new[] { 1.0, 0.25, 2.0, 0.0, 1.0, 3.0 }, 0.5, -1.5);
    NativeCore.UseNative = true;
    var nativeSegment = Operators.IntersectionSegmentContourXld(contour, 5, -5, 5, 25);
    var nativeCircle = Operators.IntersectionCircleContourXld(contour, 5, 10, 5);
    double nativeEllipse = Operators.DistEllipseContourXld(contour, 5, 10, 0.2, 12, 7)[0];
    double nativeRect = Operators.DistRectangle2ContourXld(contour, 5, 10, 0.3, 4, 2)[0];
    var nativeMirror = Operators.MirrorImage(tiny, "diagonal");
    var nativeRotate = Operators.RotateImage(dot, 0.35, "bilinear");
    var nativeCubicRotate = Operators.RotateImage(dot, 0.35, "bicubic");
    var nativeZoom = Operators.ZoomImageSize(dot, 7, 5, "bilinear");
    var nativeNear = Operators.ZoomImageFactor(dot, 1.5, 0.5, "nearest_neighbor");
    var nativeHalf = Operators.ZoomImageSize(tiny, 2, 1, "bilinear");
    double[] nativeHom = Operators.HomMat2dTranslate(new[] { 1.0, 0.25, 2.0, 0.0, 1.0, 3.0 }, 0.5, -1.5);
    NativeCore.UseNative = previous;
    double worst = 0;
    if (nativeSegment.Rows.Length != managedSegment.Rows.Length || nativeCircle.Rows.Length != managedCircle.Rows.Length)
        throw new InvalidOperationException("原生與 C# 的交點數不同");
    for (int i = 0; i < nativeSegment.Rows.Length; i++)
    {
        worst = Math.Max(worst, Math.Abs(nativeSegment.Rows[i] - managedSegment.Rows[i]));
        worst = Math.Max(worst, Math.Abs(nativeSegment.Columns[i] - managedSegment.Columns[i]));
    }
    for (int i = 0; i < nativeCircle.Rows.Length; i++)
    {
        worst = Math.Max(worst, Math.Abs(nativeCircle.Rows[i] - managedCircle.Rows[i]));
        worst = Math.Max(worst, Math.Abs(nativeCircle.Columns[i] - managedCircle.Columns[i]));
    }
    worst = Math.Max(worst, Math.Abs(nativeEllipse - managedEllipse));
    worst = Math.Max(worst, Math.Abs(nativeRect - managedRect));
    worst = Math.Max(worst, PixelDiff(nativeMirror, managedMirror));
    worst = Math.Max(worst, PixelDiff(nativeRotate, managedRotate));
    worst = Math.Max(worst, PixelDiff(nativeCubicRotate, managedCubicRotate));
    worst = Math.Max(worst, PixelDiff(nativeZoom, managedZoom));
    worst = Math.Max(worst, PixelDiff(nativeNear, managedNear));
    worst = Math.Max(worst, PixelDiff(nativeHalf, managedHalf));
    for (int i = 0; i < 6; i++)
        worst = Math.Max(worst, Math.Abs(nativeHom[i] - managedHom[i]));
    if (worst > 1e-8)
        throw new InvalidOperationException($"第 58 批原生與 C# 差 {worst}");
    return worst;
}

static double CompareBatch59()
{
    double[] identity = Operators.HomMat2dIdentity();
    double[] local = Operators.HomMat2dTranslateLocal(identity, 20, 0);
    ExpectGaugeNear("局部平移列", local[2], 20, 0);
    double[] rotated = Operators.HomMat2dRotate(identity, Math.PI / 2, 0, 0);
    ExpectGaugeNear("旋轉後平移前", rotated[1], -1, 1e-12);
    double[] globalMove = Operators.HomMat2dTranslate(rotated, 5, 0);
    double[] localMove = Operators.HomMat2dTranslateLocal(rotated, 5, 0);
    ExpectGaugeNear("全域平移加在列", globalMove[2], 5, 1e-12);
    ExpectGaugeNear("局部平移加在行", localMove[5], 5, 1e-12);
    double[] around = Operators.HomMat2dRotate(identity, Math.PI / 2, 10, 20);
    ExpectGaugeNear("繞點旋轉的列平移", around[2], 30, 1e-12);
    ExpectGaugeNear("繞點旋轉的行平移", around[5], 10, 1e-12);
    double[] localSpin = Operators.HomMat2dRotateLocal(rotated, Math.PI / 2, 10, 20);
    ExpectGaugeNear("局部旋轉", localSpin[0], -1, 1e-12);
    double[] scaled = Operators.HomMat2dScale(identity, 2, 3, 4, 5);
    ExpectGaugeNear("縮放列倍率", scaled[0], 2, 0);
    ExpectGaugeNear("縮放列平移", scaled[2], -4, 0);
    ExpectGaugeNear("縮放行平移", scaled[5], -10, 0);
    double[] flipped = Operators.HomMat2dScale(identity, -2, 0.5, 1, 1);
    ExpectGaugeNear("負倍率", flipped[0], -2, 0);
    ExpectGaugeThrow(() => Operators.HomMat2dScale(identity, 0, 1, 0, 0), "0");
    ExpectGaugeThrow(() => Operators.HomMat2dScaleLocal(identity, 1, 0, 0, 0), "0");
    double[] localScale = Operators.HomMat2dScaleLocal(rotated, 2, 3, 4, 5);
    ExpectGaugeNear("局部縮放", localScale[1], -3, 1e-12);
    double[] slanted = Operators.HomMat2dSlant(identity, Math.PI / 6, "x", 0, 0);
    ExpectGaugeNear("沿 x 剪切", slanted[3], Math.Tan(Math.PI / 6), 1e-12);
    double[] slantY = Operators.HomMat2dSlant(identity, Math.PI / 6, "'Y'", 2, 3);
    ExpectGaugeNear("沿 y 剪切", slantY[1], Math.Tan(Math.PI / 6), 1e-12);
    ExpectGaugeThrow(() => Operators.HomMat2dSlant(identity, 0.2, "z", 0, 0), "Axis");
    double[] left = Operators.HomMat2dTranslate(identity, 1, 2);
    double[] right = Operators.HomMat2dScale(identity, 2, 3, 0, 0);
    double[] composed = Operators.HomMat2dCompose(left, right);
    ExpectGaugeNear("合成先縮放", composed[0], 2, 0);
    ExpectGaugeNear("合成平移列", composed[2], 1, 0);
    double[] swapped = Operators.HomMat2dCompose(right, left);
    ExpectGaugeNear("合成順序", swapped[2], 2, 0);
    double[] nine = Operators.HomMat2dCompose(new[] { 1.0, 0, 1, 0, 1, 2, 0, 0, 1 }, right);
    ExpectGaugeNear("九個數合成", nine[2], 1, 0);
    ExpectGaugeThrow(() => Operators.HomMat2dCompose(new[] { 1.0, 0, 0 }, right), "6 個數");
    double[] inverted = Operators.HomMat2dInvert(rotated);
    double[] back = Operators.HomMat2dCompose(rotated, inverted);
    ExpectGaugeNear("反矩陣回到單位", back[0], 1, 1e-12);
    ExpectGaugeNear("反矩陣非對角", back[1], 0, 1e-12);
    ExpectGaugeThrow(() => Operators.HomMat2dInvert(new[] { 1.0, 0, 0, 0, 0, 0 }), "反轉");
    ExpectGaugeThrow(() => Operators.HomMat2dInvert(identity.Take(5).ToArray()), "6 個數");
    ExpectGaugeNear("單位行列式", Operators.HomMat2dDeterminant(identity), 1, 0);
    ExpectGaugeNear("鏡像行列式", Operators.HomMat2dDeterminant(new[] { -1.0, 0, 0, 0, 1, 0 }), -1, 0);
    ExpectGaugeNear("零行列式", Operators.HomMat2dDeterminant(new[] { 0.0, 0, 5, 0, 0, 6 }), 0, 0);
    var point = Operators.AffineTransPixel(rotated, new[] { 0.0 }, new[] { 10.0 });
    ExpectGaugeNear("旋轉後的列", point.Rows[0], -10, 1e-12);
    ExpectGaugeNear("旋轉後的行", point.Columns[0], 0, 1e-12);
    var many = Operators.AffineTransPixel(rotated, new[] { 0.0, 1.0 }, new[] { 10.0, 20.0 });
    if (many.Rows.Length != 2 || Math.Abs(many.Rows[1] + 20) > 1e-12)
        throw new InvalidOperationException("批次轉換不對");
    var clipped = Operators.AffineTransPixel(rotated, new[] { 0.0, 1.0, 2.0 }, new[] { 10.0 });
    if (clipped.Rows.Length != 1)
        throw new InvalidOperationException("長度不同時應只轉換較短的一邊");
    var empty = Operators.AffineTransPixel(rotated, Array.Empty<double>(), Array.Empty<double>());
    if (empty.Rows.Length != 0 || empty.Columns.Length != 0)
        throw new InvalidOperationException("空陣列應回傳空陣列");
    var nanPoint = Operators.AffineTransPixel(rotated, new[] { double.NaN }, new[] { 1.0 });
    if (!double.IsNaN(nanPoint.Rows[0]) || !double.IsNaN(nanPoint.Columns[0]))
        throw new InvalidOperationException("NaN 座標應得到 NaN");
    double[] nanShift = Operators.HomMat2dTranslateLocal(identity, double.NaN, 0);
    if (!double.IsNaN(nanShift[2]))
        throw new InvalidOperationException("NaN 平移應留在矩陣裡");

    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedLocal = Operators.HomMat2dTranslateLocal(new[] { 0.0, -1, 2, 1, 0, 3 }, 0.5, -1.5);
    double[] managedRot = Operators.HomMat2dRotate(new[] { 1.0, 0.25, 2, 0, 1, 3 }, 0.4, 1.5, -2);
    double[] managedRotLocal = Operators.HomMat2dRotateLocal(managedRot, -0.3, 0.5, 4);
    double[] managedScale = Operators.HomMat2dScale(managedRot, 1.5, -0.5, 2, 3);
    double[] managedScaleLocal = Operators.HomMat2dScaleLocal(managedRot, 0.25, 2, -1, 1);
    double[] managedSlant = Operators.HomMat2dSlant(managedScale, 0.2, "y", 1, 2);
    double[] managedCompose = Operators.HomMat2dCompose(managedSlant, managedScaleLocal);
    double[] managedInvert = Operators.HomMat2dInvert(managedCompose);
    double managedDet = Operators.HomMat2dDeterminant(managedCompose);
    var managedPts = Operators.AffineTransPixel(managedInvert, new[] { 1.0, 2.5, -3 }, new[] { 4.0, 0.5, 8 });
    NativeCore.UseNative = true;
    double[] nativeLocal = Operators.HomMat2dTranslateLocal(new[] { 0.0, -1, 2, 1, 0, 3 }, 0.5, -1.5);
    double[] nativeRot = Operators.HomMat2dRotate(new[] { 1.0, 0.25, 2, 0, 1, 3 }, 0.4, 1.5, -2);
    double[] nativeRotLocal = Operators.HomMat2dRotateLocal(nativeRot, -0.3, 0.5, 4);
    double[] nativeScale = Operators.HomMat2dScale(nativeRot, 1.5, -0.5, 2, 3);
    double[] nativeScaleLocal = Operators.HomMat2dScaleLocal(nativeRot, 0.25, 2, -1, 1);
    double[] nativeSlant = Operators.HomMat2dSlant(nativeScale, 0.2, "y", 1, 2);
    double[] nativeCompose = Operators.HomMat2dCompose(nativeSlant, nativeScaleLocal);
    double[] nativeInvert = Operators.HomMat2dInvert(nativeCompose);
    double nativeDet = Operators.HomMat2dDeterminant(nativeCompose);
    var nativePts = Operators.AffineTransPixel(nativeInvert, new[] { 1.0, 2.5, -3 }, new[] { 4.0, 0.5, 8 });
    NativeCore.UseNative = previous;
    double worst = Math.Abs(nativeDet - managedDet);
    worst = Math.Max(worst, HomDiff(nativeLocal, managedLocal));
    worst = Math.Max(worst, HomDiff(nativeRot, managedRot));
    worst = Math.Max(worst, HomDiff(nativeRotLocal, managedRotLocal));
    worst = Math.Max(worst, HomDiff(nativeScale, managedScale));
    worst = Math.Max(worst, HomDiff(nativeScaleLocal, managedScaleLocal));
    worst = Math.Max(worst, HomDiff(nativeSlant, managedSlant));
    worst = Math.Max(worst, HomDiff(nativeCompose, managedCompose));
    worst = Math.Max(worst, HomDiff(nativeInvert, managedInvert));
    for (int i = 0; i < nativePts.Rows.Length; i++)
    {
        worst = Math.Max(worst, Math.Abs(nativePts.Rows[i] - managedPts.Rows[i]));
        worst = Math.Max(worst, Math.Abs(nativePts.Columns[i] - managedPts.Columns[i]));
    }
    if (worst > 1e-12)
        throw new InvalidOperationException($"第 59 批原生與 C# 差 {worst}");
    return worst;
}

static double HomDiff(double[] left, double[] right)
{
    double worst = 0;
    for (int i = 0; i < 6; i++)
        worst = Math.Max(worst, Math.Abs(left[i] - right[i]));
    return worst;
}

static double CompareBatch60()
{
    double[] identity = Operators.HomMat2dIdentity();
    var point = Operators.AffineTransPoint2d(identity, new[] { 10.0 }, new[] { 20.0 });
    ExpectGaugeNear("點轉換列", point.Rows[0], 10, 0);
    ExpectGaugeNear("點轉換行", point.Columns[0], 20, 0);
    var clipped = Operators.AffineTransPoint2d(identity, new[] { 1.0, 2.0, 3.0 }, new[] { 4.0 });
    if (clipped.Rows.Length != 1)
        throw new InvalidOperationException("點轉換長度不同時應只取較短的一邊");
    var empty = Operators.AffineTransPoint2d(identity, Array.Empty<double>(), Array.Empty<double>());
    if (empty.Rows.Length != 0)
        throw new InvalidOperationException("空的點應回傳空陣列");
    var nanPoint = Operators.AffineTransPoint2d(identity, new[] { double.NaN }, new[] { 1.0 });
    if (!double.IsNaN(nanPoint.Rows[0]))
        throw new InvalidOperationException("NaN 點應得到 NaN");

    double[] affine = Operators.VectorToHomMat2d(new[] { 0.0, 0, 40, 40, 20 }, new[] { 0.0, 40, 0, 40, 20 }, new[] { 2.0, 2, 42, 42, 80 }, new[] { 5.0, 45, 5, 45, 90 });
    ExpectGaugeNear("仿射飛點後的列平移", affine[2], 2, 1e-9);
    ExpectGaugeNear("仿射飛點後的行平移", affine[5], 5, 1e-9);
    ExpectGaugeThrow(() => Operators.VectorToHomMat2d(new[] { 0.0, 1 }, new[] { 0.0, 1 }, new[] { 0.0, 1 }, new[] { 0.0, 1 }), "三個點");
    double[] similar = Operators.VectorToSimilarity(new[] { 0.0, 0 }, new[] { 0.0, 10 }, new[] { 0.0, 0 }, new[] { 0.0, 20 });
    ExpectGaugeNear("相似縮放", similar[0], 2, 1e-9);
    double[] rigid = Operators.VectorToRigid(new[] { 0.0, 0, 10 }, new[] { 0.0, 10, 0 }, new[] { 0.0, -10, 0 }, new[] { 0.0, 0, 10 });
    ExpectGaugeNear("剛體旋轉", rigid[1], -1, 1e-9);
    ExpectGaugeNear("剛體不縮放", rigid[0], 0, 1e-9);
    double[] reflected = Operators.HomMat2dReflect(identity, 0, 0, 10, 0);
    ExpectGaugeNear("鏡射行", reflected[4], -1, 1e-12);
    if (!(Operators.HomMat2dDeterminant(reflected) < 0))
        throw new InvalidOperationException("鏡射的行列式應為負");
    ExpectGaugeThrow(() => Operators.HomMat2dReflect(identity, 1, 1, 1, 1), "重合");

    double[] proj = Operators.HomVectorToProjHomMat2d(
        new[] { 0.0, 0, 40, 40, 20 }, new[] { 0.0, 40, 0, 40, 20 }, new[] { 1.0, 1, 1, 1, 1 },
        new[] { 3.0, 3, 43, 43, 90 }, new[] { 4.0, 44, 4, 44, 80 }, new[] { 1.0, 1, 1, 1, 1 });
    var corner = Operators.ProjectiveTransPixel(proj, new[] { 0.0 }, new[] { 0.0 });
    ExpectGaugeNear("投影飛點後的列", corner.Rows[0], 3, 1e-6);
    ExpectGaugeNear("投影飛點後的行", corner.Columns[0], 4, 1e-6);
    ExpectGaugeThrow(() => Operators.ProjectiveTransPixel(new[] { 1.0, 0, 0, 0, 1, 0, 1, 0, 0 }, new[] { 0.0 }, new[] { 1.0 }), "權重");
    ExpectGaugeThrow(() => Operators.HomVectorToProjHomMat2d(new[] { 0.0, 1, 2 }, new[] { 0.0, 1, 2 }, new[] { 1.0, 1, 1 }, new[] { 0.0, 1, 2 }, new[] { 0.0, 1, 2 }, new[] { 1.0, 1, 1 }), "四個點");

    var pixels = new byte[12 * 16];
    for (int i = 0; i < pixels.Length; i++)
        pixels[i] = (byte)((i * 7) % 256);
    var picture = ImageBuffer.Gray(16, 12, pixels);
    double[] shift = { 1, 0, 1.25, 0, 1, -0.75 };
    var moved = Operators.AffineTransImage(picture, shift, "bilinear", "false");
    if (moved.Width != 16 || moved.Height != 12)
        throw new InvalidOperationException("不加大畫布時尺寸應保持不變");
    var adapted = Operators.AffineTransImage(picture, shift, "nearest_neighbor", "true");
    if (adapted.Width < 16 || adapted.Height < 12)
        throw new InvalidOperationException("加大畫布後尺寸不應變小");
    ExpectGaugeThrow(() => Operators.AffineTransImage(picture, new[] { 0.0, 0, 0, 0, 0, 0 }, "bicubic", "false"), "一條線");
    var polar = Operators.PolarTransImageExt(picture, 6, 8, 0, Math.PI, 1, 5, 16, 8, "bilinear");
    if (polar.Width != 16 || polar.Height != 8)
        throw new InvalidOperationException("極座標輸出尺寸不對");
    ExpectGaugeThrow(() => Operators.PolarTransImageExt(picture, 6, 8, 0, 1, 0, 2, 0, 4, "bilinear"), "寬高");
    double[] projective = { 1, 0.02, 0.5, -0.01, 1, 0.25, 0.001, -0.0005, 1 };
    var projected = Operators.ProjectiveTransImage(picture, projective, "nearest_neighbor", "false");
    if (projected.Width != 16 || projected.Height != 12)
        throw new InvalidOperationException("投影影像尺寸不對");
    var domain = new Region(16, 12, new[] { 2, 3, 4 }, new[] { 3, 3, 3 }, new[] { 8, 8, 8 });
    var masked = Operators.ReduceDomain(picture, domain);
    var maskedWarp = Operators.AffineTransImage(masked, identity, "nearest_neighbor", "false");
    if (maskedWarp.Domain == null || maskedWarp.Pixels[0] != 0 || maskedWarp.Pixels[2 * 16 + 3] != pixels[2 * 16 + 3])
        throw new InvalidOperationException("仿射定義域外應清成 0，定義域內應保留");
    var maskedPolar = Operators.PolarTransImageExt(masked, 3, 6, 0, Math.PI, 0, 4, 12, 6, "nearest_neighbor");
    if (maskedPolar.Domain == null)
        throw new InvalidOperationException("極座標應帶回定義域");
    var manyPx = new double[13];
    var manyPy = new double[13];
    var manyQx = new double[13];
    var manyQy = new double[13];
    for (int i = 0; i < 13; i++)
    {
        manyPx[i] = i % 5;
        manyPy[i] = i / 5.0 * 4;
        manyQx[i] = manyPx[i] + 2;
        manyQy[i] = manyPy[i] + 3;
    }
    manyQx[6] += 15;
    double[] many = Operators.HomVectorToProjHomMat2d(manyPx, manyPy, Enumerable.Repeat(1.0, 13).ToArray(), manyQx, manyQy, Enumerable.Repeat(1.0, 13).ToArray());
    var manyMoved = Operators.ProjectiveTransPixel(many, new[] { 0.0 }, new[] { 0.0 });
    ExpectGaugeNear("十三點投影列", manyMoved.Rows[0], 2, 1e-4);
    ExpectGaugeNear("十三點投影行", manyMoved.Columns[0], 3, 1e-4);

    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedAffine = Operators.VectorToHomMat2d(new[] { 0.0, 0, 10, 4 }, new[] { 0.0, 8, 0, 3 }, new[] { 2.0, 2, 12, 6 }, new[] { 5.0, 13, 5, 8 });
    double[] managedSimilar = Operators.VectorToSimilarity(new[] { 0.0, 0, 8 }, new[] { 0.0, 10, 2 }, new[] { 1.0, 1, 9 }, new[] { 2.0, 22, 6 });
    double[] managedRigid = Operators.VectorToRigid(new[] { 0.0, 0, 6 }, new[] { 0.0, 5, 1 }, new[] { 1.0, -4, 2 }, new[] { 2.0, 2, 8 });
    double[] managedReflect = Operators.HomMat2dReflect(new[] { 1.0, 0.2, 3, -0.1, 1.1, -2 }, 1, 2, 4, 6);
    double[] managedProj = Operators.HomVectorToProjHomMat2d(new[] { 0.0, 0, 20, 20, 8 }, new[] { 0.0, 30, 30, 0, 12 }, new[] { 1.0, 1, 1, 1, 1 }, new[] { 7.0, 7, 27, 27, 15 }, new[] { 5.0, 35, 35, 5, 17 }, new[] { 1.0, 1, 1, 1, 1 });
    var managedPixel = Operators.ProjectiveTransPixel(managedProj, new[] { 2.0, 5 }, new[] { 3.0, 7 });
    var managedWarp = Operators.AffineTransImage(picture, shift, "bicubic", "true");
    var managedPolar = Operators.PolarTransImageExt(picture, 5.5, 7.5, 0.2, 2.4, 0.5, 6, 20, 9, "bilinear");
    var managedProjective = Operators.ProjectiveTransImage(picture, projective, "bilinear", "false");
    NativeCore.UseNative = true;
    double[] nativeAffine = Operators.VectorToHomMat2d(new[] { 0.0, 0, 10, 4 }, new[] { 0.0, 8, 0, 3 }, new[] { 2.0, 2, 12, 6 }, new[] { 5.0, 13, 5, 8 });
    double[] nativeSimilar = Operators.VectorToSimilarity(new[] { 0.0, 0, 8 }, new[] { 0.0, 10, 2 }, new[] { 1.0, 1, 9 }, new[] { 2.0, 22, 6 });
    double[] nativeRigid = Operators.VectorToRigid(new[] { 0.0, 0, 6 }, new[] { 0.0, 5, 1 }, new[] { 1.0, -4, 2 }, new[] { 2.0, 2, 8 });
    double[] nativeReflect = Operators.HomMat2dReflect(new[] { 1.0, 0.2, 3, -0.1, 1.1, -2 }, 1, 2, 4, 6);
    double[] nativeProj = Operators.HomVectorToProjHomMat2d(new[] { 0.0, 0, 20, 20, 8 }, new[] { 0.0, 30, 30, 0, 12 }, new[] { 1.0, 1, 1, 1, 1 }, new[] { 7.0, 7, 27, 27, 15 }, new[] { 5.0, 35, 35, 5, 17 }, new[] { 1.0, 1, 1, 1, 1 });
    var nativePixel = Operators.ProjectiveTransPixel(nativeProj, new[] { 2.0, 5 }, new[] { 3.0, 7 });
    var nativeWarp = Operators.AffineTransImage(picture, shift, "bicubic", "true");
    var nativePolar = Operators.PolarTransImageExt(picture, 5.5, 7.5, 0.2, 2.4, 0.5, 6, 20, 9, "bilinear");
    var nativeProjective = Operators.ProjectiveTransImage(picture, projective, "bilinear", "false");
    NativeCore.UseNative = previous;

    double worst = HomDiff(nativeAffine, managedAffine);
    worst = Math.Max(worst, HomDiff(nativeSimilar, managedSimilar));
    worst = Math.Max(worst, HomDiff(nativeRigid, managedRigid));
    worst = Math.Max(worst, HomDiff(nativeReflect, managedReflect));
    for (int i = 0; i < 9; i++)
        worst = Math.Max(worst, Math.Abs(nativeProj[i] - managedProj[i]));
    for (int i = 0; i < nativePixel.Rows.Length; i++)
    {
        worst = Math.Max(worst, Math.Abs(nativePixel.Rows[i] - managedPixel.Rows[i]));
        worst = Math.Max(worst, Math.Abs(nativePixel.Columns[i] - managedPixel.Columns[i]));
    }
    worst = Math.Max(worst, PixelDiff(nativeWarp, managedWarp));
    worst = Math.Max(worst, PixelDiff(nativePolar, managedPolar));
    worst = Math.Max(worst, PixelDiff(nativeProjective, managedProjective));
    if (worst > 1e-6)
        throw new InvalidOperationException($"第 60 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 60 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch61()
{
    double[] identity = Operators.HomMat2dIdentity();
    double[] parts = Operators.HomMat2dToAffinePar(identity);
    ExpectGaugeNear("單位矩陣 Sx", parts[0], 1, 1e-12);
    ExpectGaugeNear("單位矩陣 Sy", parts[1], 1, 1e-12);
    ExpectGaugeNear("單位矩陣 Phi", parts[2], 0, 1e-12);
    double[] reflected = Operators.HomMat2dToAffinePar(new[] { 1.0, 0, 0, 0, -1, 0 });
    ExpectGaugeNear("鏡射 Sx", reflected[0], -1, 1e-12);
    ExpectGaugeNear("鏡射 Phi", reflected[2], -Math.PI, 1e-12);
    ExpectGaugeThrow(() => Operators.HomMat2dToAffinePar(new[] { 1.0, 0, 0, 0, 0, 0 }), "y 倍率");
    double[] rigid = Operators.VectorAngleToRigid(10, 0, 0, 0, 10, Math.PI / 2);
    ExpectGaugeNear("點角剛體", rigid[1], -1, 1e-12);
    ExpectGaugeNear("點角平移", rigid[5], 0, 1e-12);
    var nanRigid = Operators.VectorAngleToRigid(double.NaN, 0, 0, 0, 0, 0);
    if (!double.IsNaN(nanRigid[2]))
        throw new InvalidOperationException("NaN 起點應得到 NaN 平移");

    double[] pose = Operators.CreatePose(1, 2, 3, 0.2, -0.3, 0.4, "Rp+T", "gba", "point");
    ExpectGaugeNear("姿態 Tx", pose[0], 1, 1e-12);
    ExpectGaugeNear("姿態型別", pose[6], 0, 0);
    double[] shifted = Operators.ConvertPoseType(pose, "R(p-T)", "gba", "point");
    ExpectGaugeNear("R(p-T) 型別", shifted[6], 1, 0);
    double[] coord = Operators.ConvertPoseType(pose, "Rp+T", "gba", "coordinate_system");
    ExpectGaugeNear("座標系型別", coord[6], 2, 0);
    double[] gimbal = Operators.CreatePose(1, 2, 3, 0.3, Math.PI / 2, 0.4, "Rp+T", "gba", "coordinate_system");
    if (gimbal.Length != 7)
        throw new InvalidOperationException("萬向節鎖姿態長度不對");
    ExpectGaugeThrow(() => Operators.CreatePose(0, 0, 0, 0, 0, 0, "Rp+T", "abg", "point"), "gba");
    ExpectGaugeThrow(() => Operators.ConvertPoseType(shifted, "Rp+T", "gba", "point"), "型別碼 0");

    var pixels = new byte[12 * 16];
    for (int i = 0; i < pixels.Length; i++)
        pixels[i] = (byte)((i * 7) % 256);
    var picture = ImageBuffer.Gray(16, 12, pixels);
    var rolled = Operators.ShiftImage(picture, 2.5, -1);
    if (rolled.Pixels[0] != pixels[10 * 16 + 1])
        throw new InvalidOperationException("循環平移 2.5 應收成 2，行 -1 應從右邊捲回來");
    var padded = Operators.PadImage(picture, 1, 1, 0, 0, 2.5, "constant");
    if (padded.Width != 17 || padded.Height != 13 || padded.Pixels[0] != 2 || padded.Pixels[17 + 1] != pixels[0])
        throw new InvalidOperationException("constant 補邊或灰階捨入不對");
    var mirrored = Operators.PadImage(picture, 1, 0, 0, 0, 0, "mirror");
    if (mirrored.Pixels[0] != pixels[16])
        throw new InvalidOperationException("mirror 補邊應取第二列，不重複邊緣");
    ExpectGaugeThrow(() => Operators.PadImage(picture, 12, 0, 0, 0, 0, "mirror"), "鏡射");
    var cyclic = Operators.PadImage(picture, 1, 0, 0, 0, 0, "cyclic");
    if (cyclic.Pixels[0] != pixels[11 * 16])
        throw new InvalidOperationException("cyclic 補邊應從最後一列捲過來");
    double[] move = { 1, 0, 1, 0, 1, 2 };
    var sized = Operators.AffineTransImageSize(picture, move, "nearest_neighbor", 16, 12);
    if (sized.Pixels[1 * 16 + 2] != pixels[0])
        throw new InvalidOperationException("指定尺寸仿射應把 (0,0) 送到列 1 行 2");
    ExpectGaugeThrow(() => Operators.AffineTransImageSize(picture, new[] { 0.0, 0, 0, 0, 0, 0 }, "bicubic", 4, 4), "一條線");
    var stamp = ImageBuffer.Gray(2, 2, new byte[] { 7, 7, 7, 7 });
    var tiled = Operators.TileImagesOffset(stamp, 1, 2, 0, 0, 1, 1, 4, 4);
    if (tiled.Pixels[1 * 4 + 2] != 7 || tiled.Pixels[0] != 0)
        throw new InvalidOperationException("貼圖位置不對");
    var projected = Operators.ProjectiveTransImageSize(picture, move, "nearest_neighbor", 16, 12);
    if (projected.Pixels[1 * 16 + 2] != pixels[0])
        throw new InvalidOperationException("指定尺寸投影應把 (0,0) 送到列 1 行 2");
    var singular = Operators.ProjectiveTransImageSize(picture, new double[9], "nearest_neighbor", 4, 4);
    if (singular.Pixels.Any(value => value != 0))
        throw new InvalidOperationException("奇異投影應整張補 0");
    var polar = Operators.PolarTransImageExt(picture, 6, 8, 0, Math.PI, 1, 5, 16, 8, "bilinear");
    var restored = Operators.PolarTransImageInv(polar, 6, 8, 0, Math.PI, 1, 5, 16, 12, "bilinear");
    if (restored.Width != 16 || restored.Height != 12)
        throw new InvalidOperationException("極座標還原尺寸不對");
    ExpectGaugeThrow(() => Operators.PolarTransImageInv(polar, 6, 8, 0, 0, 1, 5, 16, 12, "bilinear"), "範圍");
    var domain = new Region(16, 12, new[] { 2, 3, 4 }, new[] { 3, 3, 3 }, new[] { 8, 8, 8 });
    var masked = Operators.ReduceDomain(picture, domain);
    var maskedShift = Operators.ShiftImage(masked, 1, 0);
    if (maskedShift.Domain == null || maskedShift.Pixels[3 * 16 + 3] != pixels[2 * 16 + 3])
        throw new InvalidOperationException("循環平移應一起移動定義域");
    var maskedAffine = Operators.AffineTransImageSize(masked, identity, "nearest_neighbor", 16, 12);
    if (maskedAffine.Domain == null || maskedAffine.Pixels[0] != 0)
        throw new InvalidOperationException("指定尺寸仿射的定義域外應清成 0");
    var maskedPolar = Operators.PolarTransImageInv(Operators.ReduceDomain(polar, new Region(16, 8, new[] { 1 }, new[] { 2 }, new[] { 4 })), 6, 8, 0, Math.PI, 1, 5, 16, 12, "nearest_neighbor");
    if (maskedPolar.Domain == null)
        throw new InvalidOperationException("極座標還原應帶回定義域");

    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedParts = Operators.HomMat2dToAffinePar(new[] { 1.0, 0.5, 2, 0.1, 1.2, -3 });
    var managedShift = Operators.ShiftImage(picture, 3, 4);
    var managedPad = Operators.PadImage(picture, 2, 1, 1, 2, 9, "mirror");
    var managedAffine = Operators.AffineTransImageSize(picture, move, "bicubic", 18, 14);
    var managedTile = Operators.TileImagesOffset(picture, -1, 2, 1, 1, 4, 5, 10, 8);
    var managedProj = Operators.ProjectiveTransImageSize(picture, new[] { 1.0, 0.02, 0.5, -0.01, 1, 0.25, 0.001, -0.0005, 1 }, "bilinear", 16, 12);
    var managedPolar = Operators.PolarTransImageInv(polar, 5.5, 7.5, 0.2, 2.4, 0.5, 6, 16, 12, "bilinear");
    double[] managedRigid = Operators.VectorAngleToRigid(3, 4, 0.2, 8, -1, 1.1);
    double[] managedPose = Operators.CreatePose(1, 2, 3, 0.2, -0.3, 0.4, "R(p-T)", "gba", "coordinate_system");
    double[] managedConverted = Operators.ConvertPoseType(pose, "R(p-T)", "gba", "coordinate_system");
    NativeCore.UseNative = true;
    double[] nativeParts = Operators.HomMat2dToAffinePar(new[] { 1.0, 0.5, 2, 0.1, 1.2, -3 });
    var nativeShift = Operators.ShiftImage(picture, 3, 4);
    var nativePad = Operators.PadImage(picture, 2, 1, 1, 2, 9, "mirror");
    var nativeAffine = Operators.AffineTransImageSize(picture, move, "bicubic", 18, 14);
    var nativeTile = Operators.TileImagesOffset(picture, -1, 2, 1, 1, 4, 5, 10, 8);
    var nativeProj = Operators.ProjectiveTransImageSize(picture, new[] { 1.0, 0.02, 0.5, -0.01, 1, 0.25, 0.001, -0.0005, 1 }, "bilinear", 16, 12);
    var nativePolar = Operators.PolarTransImageInv(polar, 5.5, 7.5, 0.2, 2.4, 0.5, 6, 16, 12, "bilinear");
    double[] nativeRigid = Operators.VectorAngleToRigid(3, 4, 0.2, 8, -1, 1.1);
    double[] nativePose = Operators.CreatePose(1, 2, 3, 0.2, -0.3, 0.4, "R(p-T)", "gba", "coordinate_system");
    double[] nativeConverted = Operators.ConvertPoseType(pose, "R(p-T)", "gba", "coordinate_system");
    NativeCore.UseNative = previous;

    double worst = HomDiff(nativeParts, managedParts);
    worst = Math.Max(worst, HomDiff(nativeRigid, managedRigid));
    for (int i = 0; i < 7; i++)
    {
        worst = Math.Max(worst, Math.Abs(nativePose[i] - managedPose[i]));
        worst = Math.Max(worst, Math.Abs(nativeConverted[i] - managedConverted[i]));
    }
    worst = Math.Max(worst, PixelDiff(nativeShift, managedShift));
    worst = Math.Max(worst, PixelDiff(nativePad, managedPad));
    worst = Math.Max(worst, PixelDiff(nativeAffine, managedAffine));
    worst = Math.Max(worst, PixelDiff(nativeTile, managedTile));
    worst = Math.Max(worst, PixelDiff(nativeProj, managedProj));
    worst = Math.Max(worst, PixelDiff(nativePolar, managedPolar));
    if (worst > 1e-6)
        throw new InvalidOperationException($"第 61 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 61 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch62()
{
    double[] identity = Operators.HomMat3dIdentity();
    ExpectGaugeNear("單位矩陣", identity[0], 1, 0);
    ExpectGaugeNear("單位矩陣平移", identity[3], 0, 0);
    double[] moved = Operators.HomMat3dTranslate(identity, 1, 2, 3);
    ExpectGaugeNear("平移 x", moved[3], 1, 0);
    double[] spun = Operators.HomMat3dRotate(identity, Math.PI / 2, "z", 0, 0, 0);
    ExpectGaugeNear("繞 z 的第一列第二欄", spun[1], -1, 1e-12);
    ExpectGaugeNear("繞 z 的第二列第一欄", spun[4], 1, 1e-12);
    double[] around = Operators.HomMat3dRotate(identity, Math.PI / 2, "Z", 1, 0, 0);
    var fixedPoint = Operators.AffineTransPoint3d(around, new[] { 1.0 }, new[] { 0.0 }, new[] { 0.0 });
    ExpectGaugeNear("旋轉中心 x", fixedPoint.Qx[0], 1, 1e-12);
    var turned = Operators.AffineTransPoint3d(around, new[] { 2.0 }, new[] { 0.0 }, new[] { 0.0 });
    ExpectGaugeNear("繞中心後的 y", turned.Qy[0], 1, 1e-12);
    double[] composed = Operators.HomMat3dCompose(spun, moved);
    ExpectGaugeNear("先平移再旋轉的 x", composed[3], -2, 1e-12);
    double[] inverted = Operators.HomMat3dInvert(moved);
    ExpectGaugeNear("反平移", inverted[3], -1, 0);
    double[] restored = Operators.HomMat3dCompose(moved, inverted);
    ExpectGaugeNear("正反相乘", restored[0], 1, 1e-12);
    ExpectGaugeThrow(() => Operators.HomMat3dInvert(new double[12]), "不能取反");
    ExpectGaugeThrow(() => Operators.HomMat3dToPose(identity.Concat(new[] { 0.0, 0, 0, 1 }).ToArray()), "12 個數");
    ExpectGaugeThrow(() => Operators.HomMat3dRotate(identity, 0.2, "w", 0, 0, 0), "x、y 或 z");
    ExpectGaugeThrow(() => Operators.HomMat3dToPose(new[] { 2.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 }), "剛性");

    double[] pose = Operators.CreatePose(1, 2, 3, 0.2, -0.3, 0.4, "Rp+T", "gba", "point");
    double[] matrix = Operators.PoseToHomMat3d(pose);
    double[] back = Operators.HomMat3dToPose(matrix);
    ExpectGaugeNear("來回 Tx", back[0], 1, 1e-12);
    ExpectGaugeNear("來回 Rx", back[3], 0.2, 1e-12);
    double[] shifted = Operators.ConvertPoseType(pose, "R(p-T)", "gba", "point");
    double[] shiftedMatrix = Operators.PoseToHomMat3d(shifted);
    for (int i = 0; i < 12; i++)
        ExpectGaugeNear("R(p-T) 矩陣", shiftedMatrix[i], matrix[i], 1e-12);
    double[] coord = Operators.ConvertPoseType(pose, "Rp+T", "gba", "coordinate_system");
    double[] coordMatrix = Operators.PoseToHomMat3d(coord);
    for (int i = 0; i < 12; i++)
        ExpectGaugeNear("座標系矩陣", coordMatrix[i], matrix[i], 1e-12);
    double[] poseInv = Operators.PoseInvert(pose);
    double[] poseIdent = Operators.PoseCompose(pose, poseInv);
    ExpectGaugeNear("姿態正反合成 Tx", poseIdent[0], 0, 1e-12);
    ExpectGaugeNear("姿態正反合成 Rx", poseIdent[3], 0, 1e-12);
    double[] gimbal = Operators.CreatePose(1, 2, 3, 0.3, Math.PI / 2, 0.4, "Rp+T", "gba", "point");
    double[] gimbalBack = Operators.HomMat3dToPose(Operators.PoseToHomMat3d(gimbal));
    ExpectGaugeNear("萬向節鎖 Rx", gimbalBack[3], 0, 1e-12);
    ExpectGaugeNear("萬向節鎖 Rz", gimbalBack[5], 0.7, 1e-12);
    ExpectGaugeThrow(() => Operators.PoseToHomMat3d(new[] { 0.0, 0, 0, 0, 0, 0, 3 }), "0、1 或 2");
    ExpectGaugeThrow(() => Operators.PoseToHomMat3d(new[] { 1.0, 2, 3 }), "7 個數");

    var batch = Operators.AffineTransPoint3d(moved, new[] { 1.0, 2 }, new[] { 0.0 }, new[] { 0.0, 1 });
    if (batch.Qx.Length != 2 || batch.Qx[0] != 2 || batch.Qy[1] != 2 || batch.Qz[1] != 4)
        throw new InvalidOperationException("長度 1 的座標應重複後再平移");
    var empty = Operators.AffineTransPoint3d(identity, Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>());
    if (empty.Qx.Length != 0 || empty.Qy.Length != 0 || empty.Qz.Length != 0)
        throw new InvalidOperationException("空陣列應回傳空陣列");
    ExpectGaugeThrow(() => Operators.AffineTransPoint3d(identity, new[] { 1.0, 2 }, new[] { 0.0, 1, 2 }, new[] { 0.0, 0 }), "長度要相同");
    var nanPoint = Operators.AffineTransPoint3d(identity, new[] { double.NaN }, new[] { 0.0 }, new[] { 0.0 });
    if (!double.IsNaN(nanPoint.Qx[0]))
        throw new InvalidOperationException("NaN 點應得到 NaN");
    var infPoint = Operators.AffineTransPoint3d(moved, new[] { double.PositiveInfinity }, new[] { 0.0 }, new[] { 0.0 });
    if (!double.IsPositiveInfinity(infPoint.Qx[0]))
        throw new InvalidOperationException("無限大的點應保持無限大");

    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedMatrix = Operators.PoseToHomMat3d(pose);
    double[] managedBack = Operators.HomMat3dToPose(managedMatrix);
    double[] managedInv = Operators.PoseInvert(pose);
    double[] managedCompose = Operators.PoseCompose(
        Operators.CreatePose(4, 0, 0, 0, 0, Math.PI / 2, "Rp+T", "gba", "point"), pose);
    double[] managedMoved = Operators.HomMat3dTranslate(identity, 0.25, -1.5, 2.5);
    double[] managedSpun = Operators.HomMat3dRotate(managedMoved, 0.4, "y", 1, 2, 3);
    double[] managedHomInv = Operators.HomMat3dInvert(managedSpun);
    var managedPoint = Operators.AffineTransPoint3d(managedSpun, new[] { 0.5, -1.25 }, new[] { 2.0, 0.75 }, new[] { -0.5, 1.5 });
    double[] managedGimbal = Operators.HomMat3dToPose(Operators.PoseToHomMat3d(gimbal));
    NativeCore.UseNative = true;
    double[] nativeMatrix = Operators.PoseToHomMat3d(pose);
    double[] nativeBack = Operators.HomMat3dToPose(nativeMatrix);
    double[] nativeInv = Operators.PoseInvert(pose);
    double[] nativeCompose = Operators.PoseCompose(
        Operators.CreatePose(4, 0, 0, 0, 0, Math.PI / 2, "Rp+T", "gba", "point"), pose);
    double[] nativeMoved = Operators.HomMat3dTranslate(identity, 0.25, -1.5, 2.5);
    double[] nativeSpun = Operators.HomMat3dRotate(nativeMoved, 0.4, "y", 1, 2, 3);
    double[] nativeHomInv = Operators.HomMat3dInvert(nativeSpun);
    var nativePoint = Operators.AffineTransPoint3d(nativeSpun, new[] { 0.5, -1.25 }, new[] { 2.0, 0.75 }, new[] { -0.5, 1.5 });
    double[] nativeGimbal = Operators.HomMat3dToPose(Operators.PoseToHomMat3d(gimbal));
    NativeCore.UseNative = previous;

    double worst = Hom3Diff(nativeMatrix, managedMatrix);
    worst = Math.Max(worst, Hom3Diff(nativeHomInv, managedHomInv));
    worst = Math.Max(worst, Hom3Diff(nativeSpun, managedSpun));
    worst = Math.Max(worst, PoseDiff(nativeBack, managedBack));
    worst = Math.Max(worst, PoseDiff(nativeInv, managedInv));
    worst = Math.Max(worst, PoseDiff(nativeCompose, managedCompose));
    worst = Math.Max(worst, PoseDiff(nativeGimbal, managedGimbal));
    worst = Math.Max(worst, Point3Diff(nativePoint, managedPoint));
    if (worst > 1e-9)
        throw new InvalidOperationException($"第 62 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 62 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch63()
{
    double[] z90 = Operators.AxisAngleToQuat(0, 0, 1, Math.PI / 2);
    ExpectGaugeNear("繞 z 九十度的 z", z90[2], 0.7071067811865475, 1e-15);
    ExpectGaugeNear("繞 z 九十度的 w", z90[3], 0.7071067811865476, 1e-15);
    double[] scaled = Operators.AxisAngleToQuat(0, 0, 2, Math.PI / 2);
    ExpectGaugeNear("未歸一化軸", scaled[2], z90[2], 0);
    double[] zero = Operators.AxisAngleToQuat(0, 0, 1, 0);
    ExpectGaugeNear("角度 0 的 w", zero[3], 1, 0);
    double[] half = Operators.AxisAngleToQuat(0, 0, 1, Math.PI);
    ExpectGaugeNear("角度 π 的 z", half[2], 1, 0);
    ExpectGaugeNear("角度 π 的 w", half[3], 0, 0);
    double[] neg = Operators.AxisAngleToQuat(0, 0, 1, -Math.PI / 2);
    ExpectGaugeNear("負角度的 z", neg[2], -0.7071067811865475, 1e-15);
    ExpectGaugeThrow(() => Operators.AxisAngleToQuat(0, 0, 0, 1), "旋轉軸長度是 0");
    double[] nanAxis = Operators.AxisAngleToQuat(double.NaN, 0, 1, 0.2);
    if (!double.IsNaN(nanAxis[0]) || !double.IsNaN(nanAxis[3]))
        throw new InvalidOperationException("NaN 軸應得到 NaN 四元數");

    double[] x90 = Operators.AxisAngleToQuat(1, 0, 0, Math.PI / 2);
    double[] composed = Operators.QuatCompose(z90, x90);
    ExpectGaugeNear("先 x 再 z 的 x", composed[0], 0.5, 1e-15);
    ExpectGaugeNear("先 x 再 z 的 y", composed[1], 0.5, 1e-12);
    double[] swapped = Operators.QuatCompose(x90, z90);
    ExpectGaugeNear("左右對調後的 y", swapped[1], -0.5, 1e-12);
    ExpectGaugeThrow(() => Operators.QuatCompose(new[] { 0.0, 0, 0, 0 }, z90), "四元數長度是 0");
    ExpectGaugeThrow(() => Operators.QuatNormalize(new[] { 1.0, 2, 3 }), "4 個數");

    double[] conjugated = Operators.QuatConjugate(z90);
    ExpectGaugeNear("共軛的 z", conjugated[2], -z90[2], 1e-15);
    double[] normalized = Operators.QuatNormalize(new[] { 0.0, 0, 2, 2 });
    ExpectGaugeNear("非單位歸一化", normalized[2], 0.7071067811865475, 1e-15);
    ExpectGaugeThrow(() => Operators.QuatNormalize(new[] { 0.0, 0, 0, 0 }), "四元數長度是 0");
    double[] inverted = Operators.QuatInvert(new[] { 0.0, 0, 2, 2 });
    ExpectGaugeNear("非單位取反", inverted[2], -0.7071067811865475, 1e-15);
    ExpectGaugeThrow(() => Operators.QuatInvert(new[] { 0.0, 0, 0, 0 }), "四元數長度是 0");
    ExpectGaugeThrow(() => Operators.QuatInvert(new[] { 1e-7, 0, 0, 0 }), "四元數長度是 0");
    double[] tiny = Operators.QuatInvert(new[] { 1e-6, 0, 0, 0 });
    ExpectGaugeNear("剛好過門檻的取反", tiny[0], -1, 0);
    double[] nanQuat = Operators.QuatNormalize(new[] { double.NaN, 0, 0, 1 });
    if (!double.IsNaN(nanQuat[0]))
        throw new InvalidOperationException("NaN 四元數歸一化應得到 NaN");
    double[] infQuat = Operators.QuatNormalize(new[] { double.PositiveInfinity, 0, 0, 1 });
    if (!double.IsNaN(infQuat[0]) || infQuat[1] != 0)
        throw new InvalidOperationException("無限大四元數的歸一化結果不對");

    double[] hom = Operators.QuatToHomMat3d(z90);
    if (hom.Length != 12)
        throw new InvalidOperationException("四元數矩陣應是 12 個數");
    ExpectGaugeNear("旋轉矩陣第一列第二欄", hom[1], -1, 1e-12);
    ExpectGaugeNear("旋轉矩陣第二列第一欄", hom[4], 1, 1e-12);
    ExpectGaugeNear("旋轉矩陣平移", hom[3], 0, 0);
    double[] opposite = Operators.QuatToHomMat3d(new[] { -z90[0], -z90[1], -z90[2], -z90[3] });
    for (int i = 0; i < 12; i++)
        ExpectGaugeNear("雙覆蓋矩陣", opposite[i], hom[i], 1e-12);
    ExpectGaugeThrow(() => Operators.QuatToHomMat3d(new[] { 0.0, 0, 0, 0 }), "四元數長度是 0");

    double[] pose = Operators.QuatToPose(z90);
    ExpectGaugeNear("四元數姿態 Rz", pose[5], Math.PI / 2, 1e-12);
    ExpectGaugeNear("四元數姿態型別", pose[6], 0, 0);
    double[] poseNeg = Operators.QuatToPose(new[] { -z90[0], -z90[1], -z90[2], -z90[3] });
    ExpectGaugeNear("雙覆蓋姿態", poseNeg[5], pose[5], 1e-12);
    double[] back = Operators.PoseToQuat(pose);
    if (back[0] * z90[0] + back[1] * z90[1] + back[2] * z90[2] + back[3] * z90[3] < 0)
        back = new[] { -back[0], -back[1], -back[2], -back[3] };
    ExpectGaugeNear("姿態來回 z", back[2], z90[2], 1e-12);
    double[] ignored = Operators.PoseToQuat(new[] { 9.0, 8, 7, 0, 0, Math.PI / 2, 0 });
    ExpectGaugeNear("平移不進四元數", ignored[2], z90[2], 1e-12);
    double[] flipped = Operators.PoseToQuat(new[] { 0.0, 0, 0, 0, 0, Math.PI / 2, 2 });
    ExpectGaugeNear("型別碼 2 的反向 z", flipped[2], -z90[2], 1e-12);
    ExpectGaugeThrow(() => Operators.PoseToQuat(new[] { 0.0, 0, 0, 0, 0, 0, 3 }), "0、1 或 2");
    double[] gimbal = Operators.QuatToPose(Operators.AxisAngleToQuat(0, 1, 0, Math.PI / 2));
    ExpectGaugeNear("萬向節鎖 Ry", gimbal[4], Math.PI / 2, 1e-12);
    ExpectGaugeNear("萬向節鎖 Rx", gimbal[3], 0, 1e-12);

    var spun = Operators.QuatRotatePoint(z90, new[] { 1.0 }, new[] { 0.0 }, new[] { 0.0 });
    ExpectGaugeNear("四元數轉點 x", spun.Qx[0], 0, 1e-12);
    ExpectGaugeNear("四元數轉點 y", spun.Qy[0], 1, 1e-12);
    var matrixSpun = Operators.AffineTransPoint3d(hom, new[] { 1.0 }, new[] { 0.0 }, new[] { 0.0 });
    ExpectGaugeNear("和矩陣旋轉一致", spun.Qy[0], matrixSpun.Qy[0], 0);
    var batch = Operators.QuatRotatePoint(z90, new[] { 1.0, 0 }, new[] { 0.0, 1 }, new[] { 0.0, 0 });
    if (batch.Qx.Length != 2 || batch.Qx[0] != 0 || batch.Qy[1] != 0 || batch.Qx[1] != -1)
        throw new InvalidOperationException("一批點的四元數旋轉不對");

    var canvas = ImageBuffer.Gray(8, 8, new byte[64]);
    Region block = Operators.Rectangle(canvas, 3, 3, 5, 5);
    Region[] polar = Operators.PolarTransRegion(block, 4, 4, 0, Math.PI * 2, 0, 4, 8, 4);
    if (polar.Length != 1 || polar[0].Width != 8 || polar[0].Height != 4)
        throw new InvalidOperationException("極座標區域尺寸不對");
    byte[] polarMask = SplitMaskOf(polar[0]);
    if (polarMask[0] != 255 || polarMask[16] != 0 || polarMask[17] != 255 || polarMask[24] != 0)
        throw new InvalidOperationException("極座標區域取樣和參考不同");
    Region[] restored = Operators.PolarTransRegionInv(polar, 4, 4, 0, Math.PI * 2, 0, 4, 8, 8);
    if (restored.Length != 1 || restored[0].Area != 17)
        throw new InvalidOperationException($"來回還原面積應是 17，得到 {(restored.Length == 0 ? 0 : restored[0].Area)}");
    Region empty = new(8, 8, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    if (Operators.PolarTransRegion(empty, 4, 4, 0, Math.PI * 2, 0, 4, 8, 4).Length != 0)
        throw new InvalidOperationException("空區域展開後應沒有物件");
    Region far = Operators.Rectangle(canvas, 0, 0, 1, 1);
    if (Operators.PolarTransRegion(far, 4, 4, 0, Math.PI * 2, 0, 1, 8, 4).Length != 0)
        throw new InvalidOperationException("落在半徑範圍外的區域應被丟掉");
    Region[] kept = Operators.PolarTransRegion(block, 4, 4, 0, 0, 0, 4, 8, 4);
    if (kept.Length != 1)
        throw new InvalidOperationException("正向角度範圍是 0 時仍應能展開");
    Region[] reverse = Operators.PolarTransRegion(block, 4, 4, Math.PI * 2, 0, 0, 4, 8, 4);
    if (reverse.Length != 1 || reverse[0].Area != polar[0].Area)
        throw new InvalidOperationException("反向角度展開的面積應相同");
    ExpectGaugeThrow(() => Operators.PolarTransRegion(block, 4, 4, 0, Math.PI * 2, 0, 4, 0, 4), "寬高至少要 1");
    ExpectGaugeThrow(() => Operators.PolarTransRegionInv(polar, 4, 4, 0, 0, 0, 4, 8, 8), "範圍不能是 0");
    Region[] nanPolar = Operators.PolarTransRegion(block, double.NaN, 4, 0, Math.PI * 2, 0, 4, 8, 4);
    if (nanPolar.Length != 0)
        throw new InvalidOperationException("NaN 中心展開後應是空區域");
    Region left = Operators.Rectangle(canvas, 3, 3, 4, 4);
    Region right = Operators.Rectangle(canvas, 3, 5, 4, 6);
    Region[] two = Operators.PolarTransRegion(new[] { left, right }, 4, 4, 0, Math.PI * 2, 0, 4, 8, 4);
    if (two.Length != 2)
        throw new InvalidOperationException("兩個物件應各自展開");

    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    double[] managedZ = Operators.AxisAngleToQuat(0, 0, 1, Math.PI / 2);
    double[] managedCompose = Operators.QuatCompose(managedZ, Operators.AxisAngleToQuat(1, 0, 0, Math.PI / 2));
    double[] managedInv = Operators.QuatInvert(new[] { 0.0, 0, 2, 2 });
    double[] managedHom = Operators.QuatToHomMat3d(managedZ);
    double[] managedPose = Operators.QuatToPose(managedZ);
    double[] managedBack = Operators.PoseToQuat(managedPose);
    var managedSpun = Operators.QuatRotatePoint(managedZ, new[] { 0.5, -1.25 }, new[] { 2.0, 0.75 }, new[] { -0.5, 1.5 });
    Region[] managedPolar = Operators.PolarTransRegion(block, 4, 4, 0, Math.PI * 2, 0, 4, 8, 4);
    Region[] managedInvRegion = Operators.PolarTransRegionInv(managedPolar, 4, 4, 0, Math.PI * 2, 0, 4, 8, 8);
    NativeCore.UseNative = true;
    double[] nativeZ = Operators.AxisAngleToQuat(0, 0, 1, Math.PI / 2);
    double[] nativeCompose = Operators.QuatCompose(nativeZ, Operators.AxisAngleToQuat(1, 0, 0, Math.PI / 2));
    double[] nativeInv = Operators.QuatInvert(new[] { 0.0, 0, 2, 2 });
    double[] nativeHom = Operators.QuatToHomMat3d(nativeZ);
    double[] nativePose = Operators.QuatToPose(nativeZ);
    double[] nativeBack = Operators.PoseToQuat(nativePose);
    var nativeSpun = Operators.QuatRotatePoint(nativeZ, new[] { 0.5, -1.25 }, new[] { 2.0, 0.75 }, new[] { -0.5, 1.5 });
    Region[] nativePolar = Operators.PolarTransRegion(block, 4, 4, 0, Math.PI * 2, 0, 4, 8, 4);
    Region[] nativeInvRegion = Operators.PolarTransRegionInv(nativePolar, 4, 4, 0, Math.PI * 2, 0, 4, 8, 8);
    NativeCore.UseNative = previous;

    double worst = QuatDiff(nativeZ, managedZ);
    worst = Math.Max(worst, QuatDiff(nativeCompose, managedCompose));
    worst = Math.Max(worst, QuatDiff(nativeInv, managedInv));
    worst = Math.Max(worst, Hom3Diff(nativeHom, managedHom));
    worst = Math.Max(worst, PoseDiff(nativePose, managedPose));
    worst = Math.Max(worst, QuatDiff(nativeBack, managedBack));
    worst = Math.Max(worst, Point3Diff(nativeSpun, managedSpun));
    worst = Math.Max(worst, RegionMaskDiff(nativePolar, managedPolar));
    worst = Math.Max(worst, RegionMaskDiff(nativeInvRegion, managedInvRegion));
    if (worst > 0)
        throw new InvalidOperationException($"第 63 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 63 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double QuatDiff(double[] left, double[] right)
{
    double worst = 0;
    for (int i = 0; i < 4; i++)
        worst = Math.Max(worst, ProfileDiff(left[i], right[i]));
    return worst;
}

static double RegionMaskDiff(Region[] left, Region[] right)
{
    if (left.Length != right.Length)
        throw new InvalidOperationException("原生與 C# 的區域物件數不同");
    double worst = 0;
    for (int i = 0; i < left.Length; i++)
    {
        byte[] a = SplitMaskOf(left[i]);
        byte[] b = SplitMaskOf(right[i]);
        if (a.Length != b.Length)
            throw new InvalidOperationException("原生與 C# 的區域尺寸不同");
        for (int p = 0; p < a.Length; p++)
            worst = Math.Max(worst, Math.Abs(a[p] - b[p]));
    }
    return worst;
}

static double Hom3Diff(double[] left, double[] right)
{
    double worst = 0;
    for (int i = 0; i < 12; i++)
        worst = Math.Max(worst, ProfileDiff(left[i], right[i]));
    return worst;
}

static double CompareBatch64()
{
    var canvas = ImageBuffer.Gray(20, 20, new byte[400]);
    Region square = Operators.Rectangle(canvas, 4, 4, 7, 7);
    OrientedRectangle[] rects = Operators.SmallestRectangle2(square);
    if (rects.Length != 1)
        throw new InvalidOperationException("正方形應有一個旋轉矩形");
    ExpectGaugeNear("正方形中心列", rects[0].Row, 5.5, 1e-12);
    ExpectGaugeNear("正方形中心行", rects[0].Column, 5.5, 1e-12);
    ExpectGaugeNear("正方形 Phi", rects[0].Phi, -Math.PI / 2, 1e-12);
    ExpectGaugeNear("正方形 Length1", rects[0].Length1, 1.5, 1e-12);
    ExpectGaugeNear("正方形 Length2", rects[0].Length2, 1.5, 1e-12);
    Region empty = new(20, 20, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    if (Operators.SmallestRectangle2(empty).Length != 0 || Operators.SmallestCircle(empty).Length != 0)
        throw new InvalidOperationException("空區域不應有外接矩形或圓");
    Region pixel = Operators.Rectangle(canvas, 3, 4, 3, 4);
    OrientedRectangle[] pixRect = Operators.SmallestRectangle2(pixel);
    ExpectGaugeNear("單像素 Length1", pixRect[0].Length1, 0, 0);
    EnclosingCircle[] pixCircle = Operators.SmallestCircle(pixel);
    ExpectGaugeNear("單像素半徑", pixCircle[0].Radius, 9.999999747378752e-05, 0);
    EnclosingCircle[] squareCircle = Operators.SmallestCircle(square);
    ExpectGaugeNear("正方形半徑", squareCircle[0].Radius, 2.12142014503479, 1e-12);
    Region hole = Operators.Difference(Operators.Rectangle(canvas, 2, 2, 17, 17), Operators.Rectangle(canvas, 6, 6, 11, 11));
    double[] holeFeat = Operators.RegionFeatures(new[] { hole }, new[] { "holes_num", "area_holes", "euler_number", "area" });
    ExpectGaugeNear("洞數", holeFeat[0], 1, 0);
    ExpectGaugeNear("洞面積", holeFeat[1], 47, 0);
    ExpectGaugeNear("尤拉數", holeFeat[2], 0, 0);
    ExpectGaugeNear("含洞面積", holeFeat[3], 220, 0);
    ExpectGaugeThrow(() => Operators.RegionFeatures(square, "no_such"), "不支援的特徵");
    if (Operators.RegionFeatures(square, Array.Empty<string>()).Length != 0)
        throw new InvalidOperationException("空的區域特徵串應回傳空結果");
    ExpectGaugeThrow(() => Operators.GrayFeatures(new[] { square }, canvas, Array.Empty<string>()), "Features 不能是空的");
    var ramp = new byte[64];
    for (int i = 0; i < 64; i++)
        ramp[i] = (byte)i;
    var rampImage = ImageBuffer.Gray(8, 8, ramp);
    Region rampArea = Operators.Rectangle(rampImage, 2, 1, 5, 6);
    double[] grayFeat = Operators.GrayFeatures(rampArea, rampImage, new[] { "gray_min", "gray_max", "gray_mean", "gray_deviation", "gray_median" });
    ExpectGaugeNear("灰階最小", grayFeat[0], 17, 0);
    ExpectGaugeNear("灰階最大", grayFeat[1], 46, 0);
    ExpectGaugeNear("灰階平均", grayFeat[2], 31.5, 0);
    ExpectGaugeNear("灰階中位", grayFeat[4], 31.5, 0);
    var size = Operators.GetImageSize(rampImage);
    if (size.Width != 8 || size.Height != 8)
        throw new InvalidOperationException("影像寬高不對");
    GrayReadout one = Operators.GetGrayval(rampImage, new[] { 1.5 }, new[] { 1.5 }, true);
    if (!one.Scalar || one.Values[0] != 18)
        throw new InvalidOperationException("銀行家捨入後的灰階不對");
    ExpectGaugeThrow(() => Operators.GetGrayval(rampImage, new[] { -0.6 }, new[] { 0.0 }), "座標超出影像");
    var colorPixels = new byte[4 * 4 * 3];
    for (int i = 0; i < 16; i++)
    {
        colorPixels[i * 3] = 10;
        colorPixels[i * 3 + 1] = 20;
        colorPixels[i * 3 + 2] = 30;
    }
    GrayReadout color = Operators.GetGrayval(ImageBuffer.Bgr(4, 4, colorPixels), new[] { 1.0 }, new[] { 2.0 }, true);
    if (color.Values.Length != 3 || color.Values[0] != 30 || color.Values[1] != 20 || color.Values[2] != 10)
        throw new InvalidOperationException("彩色灰階應是紅、綠、藍");
    var span = Operators.MinMaxGray(rampArea, rampImage, 0);
    ExpectGaugeNear("最小灰階", span.Min, 17, 0);
    ExpectGaugeNear("最大灰階", span.Max, 46, 0);
    var clipped = Operators.MinMaxGray(rampArea, rampImage, 50);
    ExpectGaugeNear("Percent 50 最小", clipped.Min, 24.25, 1e-12);
    ExpectGaugeNear("Percent 50 最大", clipped.Max, 38.75, 1e-12);
    ExpectGaugeThrow(() => Operators.MinMaxGray(empty, canvas, 0), "區域是空的");
    var histo = Operators.GrayHisto(rampArea, rampImage);
    if (histo.Absolute[17] != 1 || histo.Absolute[46] != 1 || Math.Abs(histo.Relative[17] - 1.0 / 24.0) > 1e-15)
        throw new InvalidOperationException("直方圖格子不對");
    var emptyHisto = Operators.GrayHisto(new Region(8, 8, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()), rampImage);
    if (emptyHisto.Absolute.Sum() != 0 || emptyHisto.Relative.Any(item => item != 0))
        throw new InvalidOperationException("空區域直方圖應是全 0");
    var proj = Operators.GrayProjections(rampArea, rampImage, "simple");
    ExpectGaugeNear("水平投影第 2 列", proj.Hor[2], 17 + 18 + 19 + 20 + 21 + 22, 0);
    ExpectGaugeThrow(() => Operators.GrayProjections(rampArea, rampImage, "sum"), "simple");
    var harrisImageBytes = new byte[40 * 40];
    for (int y = 10; y < 30; y++)
        for (int x = 10; x < 30; x++)
            harrisImageBytes[y * 40 + x] = 200;
    var harrisImage = ImageBuffer.Gray(40, 40, harrisImageBytes);
    var peaks = Operators.PointsHarris(harrisImage, 1, 0.05, 0.04, "false");
    if (peaks.Rows.Length != 4)
        throw new InvalidOperationException($"正方形應有 4 個 Harris 角點，得到 {peaks.Rows.Length}");
    var sub = Operators.PointsHarris(harrisImage, 1, 0.05, 0.04, "true");
    if (sub.Rows.Length != 4)
        throw new InvalidOperationException("亞像素 Harris 角點數不對");
    ExpectGaugeThrow(() => Operators.PointsHarris(harrisImage, 0, 0.05, 0.04, "false"), "Sigma");
    ExpectGaugeThrow(() => Operators.PointsHarris(harrisImage, 1, 0.05, 0.04, "maybe"), "SubPixel");

    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    OrientedRectangle[] managedRect = Operators.SmallestRectangle2(square);
    EnclosingCircle[] managedCircle = Operators.SmallestCircle(square);
    double[] managedFeat = Operators.RegionFeatures(hole, Operators.RegionFeatureNames);
    double[] managedGray = Operators.GrayFeatures(rampArea, rampImage, Operators.GrayFeatureNames);
    var managedSpan = Operators.MinMaxGray(rampArea, rampImage, 50);
    var managedHisto = Operators.GrayHisto(rampArea, rampImage);
    var managedProj = Operators.GrayProjections(rampArea, rampImage, "simple");
    var managedPeaks = Operators.PointsHarris(harrisImage, 1, 0.05, 0.04, "true");
    GrayReadout managedGrayval = Operators.GetGrayval(rampImage, new[] { 1.5, 2.5 }, new[] { 1.5, 2.4 }, false);
    NativeCore.UseNative = true;
    OrientedRectangle[] nativeRect = Operators.SmallestRectangle2(square);
    EnclosingCircle[] nativeCircle = Operators.SmallestCircle(square);
    double[] nativeFeat = Operators.RegionFeatures(hole, Operators.RegionFeatureNames);
    double[] nativeGray = Operators.GrayFeatures(rampArea, rampImage, Operators.GrayFeatureNames);
    var nativeSpan = Operators.MinMaxGray(rampArea, rampImage, 50);
    var nativeHisto = Operators.GrayHisto(rampArea, rampImage);
    var nativeProj = Operators.GrayProjections(rampArea, rampImage, "simple");
    var nativePeaks = Operators.PointsHarris(harrisImage, 1, 0.05, 0.04, "true");
    GrayReadout nativeGrayval = Operators.GetGrayval(rampImage, new[] { 1.5, 2.5 }, new[] { 1.5, 2.4 }, false);
    NativeCore.UseNative = previous;

    double worst = 0;
    worst = Math.Max(worst, ProfileDiff(nativeRect[0].Row, managedRect[0].Row));
    worst = Math.Max(worst, ProfileDiff(nativeRect[0].Column, managedRect[0].Column));
    worst = Math.Max(worst, ProfileDiff(nativeRect[0].Phi, managedRect[0].Phi));
    worst = Math.Max(worst, ProfileDiff(nativeRect[0].Length1, managedRect[0].Length1));
    worst = Math.Max(worst, ProfileDiff(nativeRect[0].Length2, managedRect[0].Length2));
    worst = Math.Max(worst, ProfileDiff(nativeCircle[0].Row, managedCircle[0].Row));
    worst = Math.Max(worst, ProfileDiff(nativeCircle[0].Column, managedCircle[0].Column));
    worst = Math.Max(worst, ProfileDiff(nativeCircle[0].Radius, managedCircle[0].Radius));
    worst = Math.Max(worst, FeatureDiff(nativeFeat, managedFeat));
    worst = Math.Max(worst, FeatureDiff(nativeGray, managedGray));
    worst = Math.Max(worst, ProfileDiff(nativeSpan.Min, managedSpan.Min));
    worst = Math.Max(worst, ProfileDiff(nativeSpan.Max, managedSpan.Max));
    for (int i = 0; i < 256; i++)
    {
        worst = Math.Max(worst, Math.Abs(nativeHisto.Absolute[i] - managedHisto.Absolute[i]));
        worst = Math.Max(worst, ProfileDiff(nativeHisto.Relative[i], managedHisto.Relative[i]));
    }
    worst = Math.Max(worst, FeatureDiff(nativeProj.Hor, managedProj.Hor));
    worst = Math.Max(worst, FeatureDiff(nativeProj.Vert, managedProj.Vert));
    worst = Math.Max(worst, FeatureDiff(nativePeaks.Rows, managedPeaks.Rows));
    worst = Math.Max(worst, FeatureDiff(nativePeaks.Columns, managedPeaks.Columns));
    for (int i = 0; i < nativeGrayval.Values.Length; i++)
        worst = Math.Max(worst, Math.Abs(nativeGrayval.Values[i] - managedGrayval.Values[i]));
    if (worst > 0)
        throw new InvalidOperationException($"第 64 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 64 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch65()
{
    var squareBytes = new byte[40 * 40];
    for (int y = 10; y < 30; y++)
        for (int x = 10; x < 30; x++)
            squareBytes[y * 40 + x] = 200;
    var square = ImageBuffer.Gray(40, 40, squareBytes);
    var foerstner = Operators.PointsFoerstner(square, 1.5, 0.05);
    if (foerstner.Rows.Length != 4)
        throw new InvalidOperationException($"正方形應有 4 個 Förstner 角點，得到 {foerstner.Rows.Length}");
    bool foerstnerHit = false;
    for (int i = 0; i < foerstner.Rows.Length; i++)
    {
        if (Math.Abs(foerstner.Rows[i] - 28.814343084202854) < 1e-6 && Math.Abs(foerstner.Columns[i] - 28.814343111520923) < 1e-6)
            foerstnerHit = true;
    }
    if (!foerstnerHit)
        throw new InvalidOperationException("Förstner 角點沒有對上參考位置");
    var flat = ImageBuffer.Gray(16, 16, new byte[256]);
    if (Operators.PointsFoerstner(flat, 1.0, 0.1).Rows.Length != 0)
        throw new InvalidOperationException("平圖不應有 Förstner 角點");
    ExpectGaugeThrow(() => Operators.PointsFoerstner(square, 0, 0.05), "Sigma");
    ExpectGaugeThrow(() => Operators.PointsFoerstner(square, 1.5, 1.5), "Threshold");

    var peakBytes = new byte[48 * 48];
    peakBytes[20 * 48 + 30] = 200;
    peakBytes[20 * 48 + 31] = 100;
    var peak = ImageBuffer.Gray(48, 48, peakBytes);
    var facet = Operators.LocalMaxSubPix(peak, "facet", 1, 5);
    if (facet.Rows.Length != 1)
        throw new InvalidOperationException("facet 應找到一個峰");
    ExpectGaugeNear("facet 列", facet.Rows[0], 20, 1e-12);
    ExpectGaugeNear("facet 行", facet.Columns[0], 30.166666666666668, 1e-9);
    var gauss = Operators.LocalMaxSubPix(peak, "gauss", 3, 5);
    if (gauss.Rows.Length != 1)
        throw new InvalidOperationException("gauss 應找到一個峰");
    ExpectGaugeNear("gauss 行", gauss.Columns[0], 30.33298435807228, 1e-12);
    ExpectGaugeThrow(() => Operators.LocalMaxSubPix(peak, "mean", 1, 5), "Filter");
    ExpectGaugeThrow(() => Operators.LocalMaxSubPix(peak, "gauss", 0, 5), "Sigma");
    var valleyBytes = new byte[48 * 48];
    for (int i = 0; i < valleyBytes.Length; i++)
        valleyBytes[i] = 80;
    valleyBytes[20 * 48 + 30] = 10;
    valleyBytes[20 * 48 + 31] = 40;
    var valley = Operators.LocalMinSubPix(ImageBuffer.Gray(48, 48, valleyBytes), "facet", 1, 20);
    if (valley.Rows.Length != 1)
        throw new InvalidOperationException("facet 應找到一個谷");

    var sheetBytes = new byte[90 * 120];
    for (int i = 0; i < sheetBytes.Length; i++)
        sheetBytes[i] = 20;
    for (int y = 24; y < 65; y++)
        for (int x = 36; x < 85; x++)
            sheetBytes[y * 120 + x] = 220;
    var sheet = ImageBuffer.Gray(120, 90, sheetBytes);
    var lepetit = Operators.PointsLepetit(sheet, 30, "true");
    if (lepetit.Rows.Length != 24)
        throw new InvalidOperationException($"方塊應有 24 個 FAST 角點，得到 {lepetit.Rows.Length}");
    double best = double.PositiveInfinity;
    double bestRow = 0, bestCol = 0;
    for (int i = 0; i < lepetit.Rows.Length; i++)
    {
        double dist = (lepetit.Rows[i] - 24) * (lepetit.Rows[i] - 24) + (lepetit.Columns[i] - 36) * (lepetit.Columns[i] - 36);
        if (dist < best)
        {
            best = dist;
            bestRow = lepetit.Rows[i];
            bestCol = lepetit.Columns[i];
        }
    }
    ExpectGaugeNear("FAST 列", bestRow, 24.094262617339446, 1e-6);
    ExpectGaugeNear("FAST 行", bestCol, 36.094262648985456, 1e-6);
    ExpectGaugeThrow(() => Operators.PointsLepetit(sheet, 0, "true"), "MinGray");
    ExpectGaugeThrow(() => Operators.PointsLepetit(sheet, 30, "maybe"), "NonMax");
    if (Operators.PointsLepetit(flat, 30, "true").Rows.Length != 0)
        throw new InvalidOperationException("平圖不應有 FAST 角點");

    var binary = new byte[] { 0, 0, 255, 255, 0, 0, 255, 255 };
    var binaryImage = ImageBuffer.Gray(4, 2, binary);
    Region binaryRegion = Operators.Rectangle(binaryImage, 0, 0, 1, 3);
    ExpectGaugeNear("熵底數 2", Operators.EntropyGray(binaryRegion, binaryImage, "2")[0], 1, 1e-15);
    ExpectGaugeNear("熵底數 e", Operators.EntropyGray(binaryRegion, binaryImage, "e")[0], 0.6931471805599453, 1e-15);
    Region empty = new(4, 2, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    ExpectGaugeNear("空區域熵", Operators.EntropyGray(empty, binaryImage, "2")[0], 0, 0);
    ExpectGaugeThrow(() => Operators.EntropyGray(binaryRegion, binaryImage, "10"), "Base");

    var planeBytes = new byte[64];
    for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++)
            planeBytes[y * 8 + x] = (byte)(10 + 2 * y + 3 * x);
    var planeImage = ImageBuffer.Gray(8, 8, planeBytes);
    Region full = Operators.Rectangle(planeImage, 0, 0, 7, 7);
    var plane = Operators.MomentsGrayPlane(full, planeImage);
    ExpectGaugeNear("平面重心列", plane.MRow[0], 3.5, 1e-12);
    ExpectGaugeNear("平面重心行", plane.MCol[0], 3.5, 1e-12);
    ExpectGaugeNear("平面 Alpha", plane.Alpha[0], 2, 1e-12);
    ExpectGaugeNear("平面 Beta", plane.Beta[0], 3, 1e-12);
    ExpectGaugeNear("平面平均", plane.Mean[0], 27.5, 1e-12);
    ExpectGaugeNear("平面偏差", Operators.PlaneDeviation(full, planeImage)[0], 0, 1e-12);
    var grayCenter = Operators.AreaCenterGray(full, planeImage);
    ExpectGaugeNear("灰階面積", grayCenter.Area[0], 1760, 1e-12);
    ExpectGaugeNear("亮度重心列", grayCenter.Row[0], 3.881818181818182, 1e-12);
    ExpectGaugeNear("亮度重心行", grayCenter.Column[0], 4.072727272727272, 1e-12);
    var zero = Operators.AreaCenterGray(full, ImageBuffer.Gray(8, 8, new byte[64]));
    ExpectGaugeNear("零灰階面積", zero.Area[0], 0, 0);
    ExpectGaugeNear("零灰階列", zero.Row[0], 0, 0);
    ExpectGaugeNear("零灰階行", zero.Column[0], 0, 0);
    ExpectGaugeNear("空區域平面", Operators.MomentsGrayPlane(new Region(8, 8, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()), planeImage).Mean[0], 0, 0);

    var cooc = Operators.CoocFeatureImage(full, planeImage, 8, "0");
    ExpectGaugeNear("共生能量", cooc.Energy[0], 0.6906887755102039, 1e-12);
    ExpectGaugeNear("共生相關", cooc.Correlation[0], 0.6715507368448513, 1e-12);
    ExpectGaugeNear("共生均質", cooc.Homogeneity[0], 0.9553571428571428, 1e-12);
    ExpectGaugeNear("共生對比", cooc.Contrast[0], 0.08928571428571429, 1e-12);
    var constant = Operators.CoocFeatureImage(full, ImageBuffer.Gray(8, 8, Enumerable.Repeat((byte)40, 64).ToArray()), 8, "0");
    ExpectGaugeNear("單色能量", constant.Energy[0], 1, 0);
    ExpectGaugeNear("單色相關", constant.Correlation[0], 0, 0);
    var emptyCooc = Operators.CoocFeatureImage(new Region(8, 8, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()), planeImage, 8, "45");
    ExpectGaugeNear("空區域能量", emptyCooc.Energy[0], 0, 0);
    ExpectGaugeThrow(() => Operators.CoocFeatureImage(full, planeImage, 1, "0"), "LdGray");
    ExpectGaugeThrow(() => Operators.CoocFeatureImage(full, planeImage, 8, "30"), "Direction");

    var saddleBytes = new byte[21 * 21];
    for (int y = 0; y < 21; y++)
    {
        for (int x = 0; x < 21; x++)
        {
            int value = 128 + (x - 10) * (x - 10) - (y - 10) * (y - 10);
            saddleBytes[y * 21 + x] = (byte)Math.Clamp(value, 0, 255);
        }
    }
    var saddle = Operators.SaddlePointsSubPix(ImageBuffer.Gray(21, 21, saddleBytes), 0, 0.2);
    if (saddle.Rows.Length < 1)
        throw new InvalidOperationException("鞍點圖應找到鞍點");
    ExpectGaugeNear("鞍點列", saddle.Rows[0], 10, 1e-9);
    ExpectGaugeNear("鞍點行", saddle.Columns[0], 10, 1e-9);
    if (Operators.SaddlePointsSubPix(ImageBuffer.Gray(16, 16, Enumerable.Repeat((byte)80, 256).ToArray()), 0, 0.2).Rows.Length != 0)
        throw new InvalidOperationException("平圖不應有鞍點");
    ExpectGaugeThrow(() => Operators.SaddlePointsSubPix(square, -1, 0.2), "Sigma");

    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managedFoerstner = Operators.PointsFoerstner(square, 1.5, 0.05);
    var managedLepetit = Operators.PointsLepetit(sheet, 30, "true");
    var managedFacet = Operators.LocalMaxSubPix(peak, "facet", 1, 5);
    var managedGauss = Operators.LocalMaxSubPix(peak, "gauss", 3, 5);
    var managedMin = Operators.LocalMinSubPix(ImageBuffer.Gray(48, 48, valleyBytes), "facet", 1, 20);
    var managedEntropy = Operators.EntropyGray(binaryRegion, binaryImage, "e");
    var managedPlane = Operators.MomentsGrayPlane(full, planeImage);
    var managedDev = Operators.PlaneDeviation(full, planeImage);
    var managedCenter = Operators.AreaCenterGray(full, planeImage);
    var managedCooc = Operators.CoocFeatureImage(full, planeImage, 8, "0");
    var managedSaddle = Operators.SaddlePointsSubPix(ImageBuffer.Gray(21, 21, saddleBytes), 0, 0.2);
    NativeCore.UseNative = true;
    var nativeFoerstner = Operators.PointsFoerstner(square, 1.5, 0.05);
    var nativeLepetit = Operators.PointsLepetit(sheet, 30, "true");
    var nativeFacet = Operators.LocalMaxSubPix(peak, "facet", 1, 5);
    var nativeGauss = Operators.LocalMaxSubPix(peak, "gauss", 3, 5);
    var nativeMin = Operators.LocalMinSubPix(ImageBuffer.Gray(48, 48, valleyBytes), "facet", 1, 20);
    var nativeEntropy = Operators.EntropyGray(binaryRegion, binaryImage, "e");
    var nativePlane = Operators.MomentsGrayPlane(full, planeImage);
    var nativeDev = Operators.PlaneDeviation(full, planeImage);
    var nativeCenter = Operators.AreaCenterGray(full, planeImage);
    var nativeCooc = Operators.CoocFeatureImage(full, planeImage, 8, "0");
    var nativeSaddle = Operators.SaddlePointsSubPix(ImageBuffer.Gray(21, 21, saddleBytes), 0, 0.2);
    NativeCore.UseNative = previous;

    double worst = 0;
    worst = Math.Max(worst, FeatureDiff(nativeFoerstner.Rows, managedFoerstner.Rows));
    worst = Math.Max(worst, FeatureDiff(nativeFoerstner.Columns, managedFoerstner.Columns));
    worst = Math.Max(worst, FeatureDiff(nativeLepetit.Rows, managedLepetit.Rows));
    worst = Math.Max(worst, FeatureDiff(nativeLepetit.Columns, managedLepetit.Columns));
    worst = Math.Max(worst, FeatureDiff(nativeFacet.Rows, managedFacet.Rows));
    worst = Math.Max(worst, FeatureDiff(nativeFacet.Columns, managedFacet.Columns));
    worst = Math.Max(worst, FeatureDiff(nativeGauss.Rows, managedGauss.Rows));
    worst = Math.Max(worst, FeatureDiff(nativeGauss.Columns, managedGauss.Columns));
    worst = Math.Max(worst, FeatureDiff(nativeMin.Rows, managedMin.Rows));
    worst = Math.Max(worst, FeatureDiff(nativeMin.Columns, managedMin.Columns));
    worst = Math.Max(worst, FeatureDiff(nativeEntropy, managedEntropy));
    worst = Math.Max(worst, FeatureDiff(nativePlane.MRow, managedPlane.MRow));
    worst = Math.Max(worst, FeatureDiff(nativePlane.MCol, managedPlane.MCol));
    worst = Math.Max(worst, FeatureDiff(nativePlane.Alpha, managedPlane.Alpha));
    worst = Math.Max(worst, FeatureDiff(nativePlane.Beta, managedPlane.Beta));
    worst = Math.Max(worst, FeatureDiff(nativePlane.Mean, managedPlane.Mean));
    worst = Math.Max(worst, FeatureDiff(nativeDev, managedDev));
    worst = Math.Max(worst, FeatureDiff(nativeCenter.Area, managedCenter.Area));
    worst = Math.Max(worst, FeatureDiff(nativeCenter.Row, managedCenter.Row));
    worst = Math.Max(worst, FeatureDiff(nativeCenter.Column, managedCenter.Column));
    worst = Math.Max(worst, FeatureDiff(nativeCooc.Energy, managedCooc.Energy));
    worst = Math.Max(worst, FeatureDiff(nativeCooc.Correlation, managedCooc.Correlation));
    worst = Math.Max(worst, FeatureDiff(nativeCooc.Homogeneity, managedCooc.Homogeneity));
    worst = Math.Max(worst, FeatureDiff(nativeCooc.Contrast, managedCooc.Contrast));
    worst = Math.Max(worst, FeatureDiff(nativeSaddle.Rows, managedSaddle.Rows));
    worst = Math.Max(worst, FeatureDiff(nativeSaddle.Columns, managedSaddle.Columns));
    if (worst > 0)
        throw new InvalidOperationException($"第 65 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 65 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch66()
{
    var leftBytes = new byte[8 * 8];
    var rightBytes = new byte[8 * 8];
    for (int i = 0; i < leftBytes.Length; i++)
    {
        leftBytes[i] = (byte)(i * 3);
        rightBytes[i] = (byte)(i * 3);
    }
    var left = ImageBuffer.Gray(8, 8, leftBytes);
    var right = ImageBuffer.Gray(8, 8, rightBytes);
    var histo = Operators.Histo2Dim(left, right);
    if (histo.Width != 256 || histo.Height != 256 || histo.Pixels[0] != 1 || histo.Pixels[3 * 256 + 3] != 1)
        throw new InvalidOperationException("二維直方圖沒有對上相同灰階");
    ExpectGaugeThrow(() => Operators.Histo2Dim(left, ImageBuffer.Gray(4, 4, new byte[16])), "尺寸不同");

    var squareBytes = new byte[32 * 32];
    for (int y = 8; y < 24; y++)
        for (int x = 8; x < 24; x++)
            squareBytes[y * 32 + x] = 200;
    var square = ImageBuffer.Gray(32, 32, squareBytes);
    var corner = Operators.CornerResponse(square, 3, 0.04, 0.001);
    if (corner.Pixels[8 * 32 + 8] != 165 || corner.Pixels[8 * 32 + 16] != 121)
        throw new InvalidOperationException($"角點回應不對，角 {corner.Pixels[8 * 32 + 8]} 邊 {corner.Pixels[8 * 32 + 16]}");
    var flat = Operators.CornerResponse(ImageBuffer.Gray(16, 16, Enumerable.Repeat((byte)40, 256).ToArray()), 3, 0.04, 0.001);
    if (flat.Pixels.Any(value => value != 128))
        throw new InvalidOperationException("平圖的角點回應應是 128");
    ExpectGaugeThrow(() => Operators.CornerResponse(square, 4, 0.04, 0.001), "Size");
    ExpectGaugeThrow(() => Operators.CornerResponse(square, 3, -0.01, 0.001), "Weight");
    ExpectGaugeThrow(() => Operators.CornerResponse(square, 3, 0.04, 0), "Scale");

    var spotBytes = new byte[32 * 32];
    spotBytes[10 * 32 + 10] = 200;
    var spot = ImageBuffer.Gray(32, 32, spotBytes);
    var onPixel = Operators.GetGrayvalInterpolated(spot, new[] { 10.0 }, new[] { 10.0 }, "bicubic", true);
    var cubic = Operators.GetGrayvalInterpolated(spot, new[] { 10.0 }, new[] { 10.5 }, "bicubic");
    var linear = Operators.GetGrayvalInterpolated(spot, new[] { 10.0 }, new[] { 10.5 }, "bilinear");
    var nearest = Operators.GetGrayvalInterpolated(spot, new[] { 10.0 }, new[] { 10.5 }, "nearest");
    if (!onPixel.Scalar || onPixel.Values[0] != 200 || cubic.Values[0] != 112.5 || linear.Values[0] != 100 || nearest.Values[0] != 0)
        throw new InvalidOperationException("內插灰階沒有對上半像素參考");
    ExpectGaugeThrow(() => Operators.GetGrayvalInterpolated(spot, new[] { -0.1 }, new[] { 0.0 }, "bilinear"), "超出");
    ExpectGaugeThrow(() => Operators.GetGrayvalInterpolated(spot, new[] { 10.0 }, new[] { 10.0 }, "cubic"), "Interpolation");

    var ramp = new byte[64];
    for (int i = 0; i < ramp.Length; i++)
        ramp[i] = (byte)i;
    var rampImage = ImageBuffer.Gray(8, 8, ramp);
    var full = new Region(8, 8, Enumerable.Range(0, 8).ToArray(), new int[8], Enumerable.Repeat(8, 8).ToArray());
    var ranged = Operators.GrayHistoRange(full, rampImage, 0, 255, 10);
    int[] wantRange = { 26, 25, 13, 0, 0, 0, 0, 0, 0, 0 };
    if (!ranged.Histo.SequenceEqual(wantRange) || Math.Abs(ranged.BinSize - 25.5) > 0)
        throw new InvalidOperationException("範圍直方圖沒有對上");
    ExpectGaugeThrow(() => Operators.GrayHistoRange(full, rampImage, 10, 10, 4), "Max");
    var empty = new Region(8, 8, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    if (Operators.GrayHistoRange(empty, rampImage, 0, 20, 4).Histo.Any(value => value != 0))
        throw new InvalidOperationException("空區域的範圍直方圖應是 0");
    var absHisto = Operators.GrayHistoAbs(full, rampImage, 1);
    if (absHisto.Length != 256 || absHisto[0] != 1 || absHisto[63] != 1 || absHisto.Sum() != 64)
        throw new InvalidOperationException("量化直方圖沒有對上");
    var abs2 = Operators.GrayHistoAbs(full, rampImage, 2);
    if (abs2.Length != 128 || abs2[0] != 2)
        throw new InvalidOperationException("Quantization 2 應把 0 和 1 算同一格");
    ExpectGaugeThrow(() => Operators.GrayHistoAbs(full, rampImage, 0), "Quantization");

    var barBytes = new byte[20 * 30];
    for (int x = 5; x < 10; x++)
        barBytes[8 * 30 + x] = 200;
    var barMask = new Region(30, 20, new[] { 8 }, new[] { 5 }, new[] { 5 });
    var grayAxis = Operators.EllipticAxisGray(barMask, ImageBuffer.Gray(30, 20, barBytes));
    ExpectGaugeNear("灰階長軸", grayAxis.Ra[0], 2.8284271247461903, 1e-12);
    ExpectGaugeNear("灰階短軸", grayAxis.Rb[0], 0, 1e-12);
    ExpectGaugeNear("灰階角度", grayAxis.Phi[0], 0, 1e-12);
    var dark = Operators.EllipticAxisGray(barMask, ImageBuffer.Gray(30, 20, new byte[600]));
    if (dark.Ra[0] != 0 || dark.Rb[0] != 0 || dark.Phi[0] != 0)
        throw new InvalidOperationException("零總灰階的等效橢圓應是 0");

    var brightBytes = new byte[8 * 16];
    for (int y = 1; y < 4; y++)
        for (int x = 1; x < 4; x++)
            brightBytes[y * 16 + x] = 200;
    for (int y = 1; y < 4; y++)
        for (int x = 10; x < 13; x++)
            brightBytes[y * 16 + x] = 20;
    var brightImage = ImageBuffer.Gray(16, 8, brightBytes);
    var leftObj = new Region(16, 8, new[] { 1, 2, 3 }, new[] { 1, 1, 1 }, new[] { 3, 3, 3 });
    var rightObj = new Region(16, 8, new[] { 1, 2, 3 }, new[] { 10, 10, 10 }, new[] { 3, 3, 3 });
    var kept = Operators.SelectGray(new[] { leftObj, rightObj }, brightImage, new[] { "mean" }, "and", new[] { 100.0 }, new[] { 255.0 });
    if (kept.Length != 1 || kept[0].Columns[0] != 1)
        throw new InvalidOperationException("select_gray 應留下亮的物件");
    var either = Operators.SelectGray(new[] { leftObj, rightObj }, brightImage, new[] { "min", "max" }, "or", new[] { 0.0 }, new[] { 30.0, 255.0 });
    if (either.Length != 2)
        throw new InvalidOperationException("select_gray 的 or 應留下兩個物件");
    ExpectGaugeThrow(() => Operators.SelectGray(leftObj, brightImage, new[] { "area" }, "and", new[] { 0.0 }, new[] { 1.0 }), "Features");

    var wide = new Region(80, 60, Enumerable.Range(10, 5).ToArray(), Enumerable.Repeat(10, 5).ToArray(), Enumerable.Repeat(20, 5).ToArray());
    var tall = new Region(80, 60, Enumerable.Range(10, 20).ToArray(), Enumerable.Repeat(50, 20).ToArray(), Enumerable.Repeat(5, 20).ToArray());
    var wideAxis = Operators.EllipticAxis(wide);
    var tallAxis = Operators.EllipticAxis(tall);
    ExpectGaugeNear("橫條長軸", wideAxis.Ra[0], 11.532562594670797, 1e-9);
    ExpectGaugeNear("橫條短軸", wideAxis.Rb[0], 2.8284271247461903, 1e-9);
    ExpectGaugeNear("橫條角度", wideAxis.Phi[0], 0, 1e-12);
    ExpectGaugeNear("直條角度", tallAxis.Phi[0], 1.5707963267948966, 1e-12);
    ExpectGaugeNear("橫條方向", Operators.OrientationRegion(wide)[0], 0, 1e-12);
    ExpectGaugeNear("直條方向", Operators.OrientationRegion(tall)[0], 1.5707963267948966, 1e-12);
    var emptyAxis = Operators.EllipticAxis(empty);
    if (emptyAxis.Ra[0] != 0 || emptyAxis.Phi[0] != 0)
        throw new InvalidOperationException("空物件的等效橢圓應是 0");

    var rect = new Region(16, 12, Enumerable.Range(2, 5).ToArray(), Enumerable.Repeat(3, 5).ToArray(), Enumerable.Repeat(6, 5).ToArray());
    var span = Operators.DiameterRegion(rect);
    ExpectGaugeNear("矩形直徑", span.Diameter[0], 6.4031242374328485, 1e-12);
    if (span.Row1[0] != 2 || span.Column1[0] != 8 || span.Row2[0] != 6 || span.Column2[0] != 3)
        throw new InvalidOperationException($"矩形直徑端點不對 ({span.Row1[0]},{span.Column1[0]})-({span.Row2[0]},{span.Column2[0]})");
    var pixel = Operators.DiameterRegion(new Region(8, 8, new[] { 3 }, new[] { 4 }, new[] { 1 }));
    if (pixel.Diameter[0] != 0 || pixel.Row1[0] != 3 || pixel.Column1[0] != 4 || pixel.Row2[0] != 3 || pixel.Column2[0] != 4)
        throw new InvalidOperationException("單像素直徑應是 0");
    var line = Operators.DiameterRegion(new Region(10, 6, new[] { 2 }, new[] { 1 }, new[] { 7 }));
    if (line.Diameter[0] != 6 || line.Column1[0] != 7 || line.Column2[0] != 1)
        throw new InvalidOperationException("共線直徑端點不對");
    var blank = Operators.DiameterRegion(empty);
    if (blank.Diameter[0] != 0 || blank.Row1[0] != 0)
        throw new InvalidOperationException("空區域直徑應是 0");

    double worst = 0;
    NativeCore.UseNative = false;
    try
    {
        var managedHisto = Operators.Histo2Dim(left, right);
        for (int i = 0; i < histo.Pixels.Length; i++)
            worst = Math.Max(worst, Math.Abs(histo.Pixels[i] - managedHisto.Pixels[i]));
        var managedCorner = Operators.CornerResponse(square, 3, 0.04, 0.001);
        for (int i = 0; i < corner.Pixels.Length; i++)
            worst = Math.Max(worst, Math.Abs(corner.Pixels[i] - managedCorner.Pixels[i]));
        var managedCubic = Operators.GetGrayvalInterpolated(spot, new[] { 10.0 }, new[] { 10.5 }, "bicubic");
        worst = Math.Max(worst, Math.Abs(cubic.Values[0] - managedCubic.Values[0]));
        var managedRange = Operators.GrayHistoRange(full, rampImage, 0, 255, 10);
        for (int i = 0; i < ranged.Histo.Length; i++)
            worst = Math.Max(worst, Math.Abs(ranged.Histo[i] - managedRange.Histo[i]));
        var managedAbs = Operators.GrayHistoAbs(full, rampImage, 2);
        for (int i = 0; i < abs2.Length; i++)
            worst = Math.Max(worst, Math.Abs(abs2[i] - managedAbs[i]));
        var managedGray = Operators.EllipticAxisGray(barMask, ImageBuffer.Gray(30, 20, barBytes));
        worst = Math.Max(worst, FeatureDiff(grayAxis.Ra, managedGray.Ra));
        worst = Math.Max(worst, FeatureDiff(grayAxis.Rb, managedGray.Rb));
        worst = Math.Max(worst, FeatureDiff(grayAxis.Phi, managedGray.Phi));
        var managedSpan = Operators.DiameterRegion(rect);
        worst = Math.Max(worst, FeatureDiff(span.Row1, managedSpan.Row1));
        worst = Math.Max(worst, FeatureDiff(span.Column1, managedSpan.Column1));
        worst = Math.Max(worst, FeatureDiff(span.Row2, managedSpan.Row2));
        worst = Math.Max(worst, FeatureDiff(span.Column2, managedSpan.Column2));
        worst = Math.Max(worst, FeatureDiff(span.Diameter, managedSpan.Diameter));
        var managedAxis = Operators.EllipticAxis(wide);
        worst = Math.Max(worst, FeatureDiff(wideAxis.Ra, managedAxis.Ra));
        worst = Math.Max(worst, FeatureDiff(wideAxis.Phi, managedAxis.Phi));
    }
    finally
    {
        NativeCore.UseNative = true;
    }
    if (worst > 0)
        throw new InvalidOperationException($"第 66 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 66 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch67()
{
    var canvas = ImageBuffer.Gray(32, 32, new byte[32 * 32]);
    Region empty = new(32, 32, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    Region pixel = Operators.Rectangle(canvas, 3, 4, 3, 4);
    Region square = Operators.Rectangle(canvas, 4, 4, 7, 7);
    Region rect = Operators.Rectangle(canvas, 2, 3, 6, 8);
    Region hline = Operators.Rectangle(canvas, 2, 1, 2, 7);
    Region vline = Operators.Rectangle(canvas, 2, 3, 17, 3);
    Region disk = Operators.Circle(canvas, 16, 16, 6);
    Region ell = Operators.Union(Operators.Rectangle(canvas, 2, 2, 11, 4), Operators.Rectangle(canvas, 9, 2, 11, 11));
    Region hole = Operators.Difference(Operators.Rectangle(canvas, 2, 2, 17, 17), Operators.Rectangle(canvas, 6, 6, 11, 11));
    Region[] objects = { empty, pixel, square, rect, hline, vline, disk, ell, hole };

    void SameFeature(string label, double[] got, string feature)
    {
        double[] want = Operators.RegionFeatures(objects, new[] { feature });
        if (got.Length != want.Length)
            throw new InvalidOperationException(label + " 長度不對");
        for (int i = 0; i < got.Length; i++)
        {
            if (got[i] != want[i])
                throw new InvalidOperationException($"{label} 第 {i} 個沒有對上 region_features");
        }
    }

    SameFeature("circularity", Operators.Circularity(objects), "circularity");
    SameFeature("compactness", Operators.Compactness(objects), "compactness");
    SameFeature("convexity", Operators.Convexity(objects), "convexity");
    SameFeature("contlength", Operators.Contlength(objects), "contlength");
    SameFeature("rectangularity", Operators.Rectangularity(objects), "rectangularity");
    SameFeature("roundness", Operators.Roundness(objects), "roundness");
    SameFeature("eccentricity", Operators.Eccentricity(objects), "anisometry");

    if (Operators.Circularity(empty)[0] != 0 || Operators.Contlength(pixel)[0] != 0 || Operators.Convexity(hline)[0] != 0)
        throw new InvalidOperationException("空物件、單像素或共線的退化值不對");
    if (Operators.Rectangularity(hline)[0] != 0 || Operators.Eccentricity(pixel)[0] != 0)
        throw new InvalidOperationException("共線矩形度或單像素偏心率應是 0");
    ExpectGaugeNear("正方形圓度", Operators.Circularity(square)[0], 1, 1e-12);
    ExpectGaugeNear("正方形周長", Operators.Contlength(square)[0], 12, 1e-9);
    ExpectGaugeNear("正方形緊實度", Operators.Compactness(square)[0], 0.716197243913529, 1e-12);
    ExpectGaugeNear("正方形凸度", Operators.Convexity(square)[0], 1.7777777777777777, 1e-12);
    ExpectGaugeNear("正方形矩形度", Operators.Rectangularity(square)[0], 1.7777777777777777, 1e-12);
    ExpectGaugeNear("橫條周長", Operators.Contlength(hline)[0], 12, 1e-9);
    ExpectGaugeNear("橫條圓整度", Operators.Roundness(hline)[0], 1, 1e-12);
    ExpectGaugeNear("直條偏心率", Operators.Eccentricity(vline)[0], 0, 1e-12);
    ExpectGaugeNear("L 形凸度", Operators.Convexity(ell)[0], 0.9026548672566371, 1e-9);
    ExpectGaugeNear("L 形矩形度", Operators.Rectangularity(ell)[0], 0.6296296296296297, 1e-9);
    ExpectGaugeNear("帶洞圓度", Operators.Circularity(hole)[0], 0.7679448708775051, 1e-9);
    ExpectGaugeNear("帶洞圓整度", Operators.Roundness(hole)[0], 0.984573592442346, 1e-9);
    if (Operators.Circularity(Array.Empty<Region>()).Length != 0)
        throw new InvalidOperationException("沒有物件時圓度應是空陣列");

    Region[] pool = { square, rect, ell, empty };
    Region[] big = Operators.SelectShapeStd(pool, "max_area", 50);
    if (big.Length != 2 || big[0].Area != 30 || big[1].Area != 51)
        throw new InvalidOperationException("max_area 50 應留下矩形與 L 形");
    Region[] boxed = Operators.SelectShapeStd(pool, "'rectangle'", 80);
    if (boxed.Length != 2 || boxed[0].Area != 16 || boxed[1].Area != 30)
        throw new InvalidOperationException("rectangle 80 應留下兩個矩形");
    Region[] convex = Operators.SelectShapeStd(pool, "convex", 90);
    if (convex.Length != 3)
        throw new InvalidOperationException("convex 90 應留下正方形、矩形與 L 形");
    if (Operators.SelectShapeStd(pool, "max_area", 0).Length != 4)
        throw new InvalidOperationException("Percent 0 應留下全部物件");
    if (Operators.SelectShapeStd(Array.Empty<Region>(), "max_area", 100).Length != 0)
        throw new InvalidOperationException("空輸入應得到空集合");
    ExpectGaugeThrow(() => Operators.SelectShapeStd(pool, "rectangle1", 50), "Shape");
    ExpectGaugeThrow(() => Operators.SelectShapeStd(pool, "max_area", 101), "Percent");
    ExpectGaugeThrow(() => Operators.SelectShapeStd(pool, "max_area", -1), "Percent");

    Region[] protoSrc = { square, rect, ell, pixel };
    Region[] byArea = Operators.SelectShapeProto(protoSrc, new[] { square }, "area", 0.5, 1.5);
    if (byArea.Length != 1 || byArea[0].Area != 16)
        throw new InvalidOperationException("範本面積比值應只留下正方形");
    Region[] byCirc = Operators.SelectShapeProto(protoSrc, new[] { square, rect }, "'circularity'", 0.8, 1.2);
    if (byCirc.Length != 2)
        throw new InvalidOperationException("範本圓度應留下兩個矩形，而且只用第一個範本");
    ExpectGaugeThrow(() => Operators.SelectShapeProto(protoSrc, Array.Empty<Region>(), "area", 0, 2), "範本是空的");
    ExpectGaugeThrow(() => Operators.SelectShapeProto(protoSrc, new[] { pixel }, "rb", 0.5, 1.5), "特徵是 0");
    ExpectGaugeThrow(() => Operators.SelectShapeProto(protoSrc, new[] { square }, "no_such", 0, 2), "不支援的特徵");
    ExpectGaugeThrow(() => Operators.SelectShapeProto(new[] { new Region(8, 8, new[] { 1 }, new[] { 1 }, new[] { 1 }) }, new[] { square }, "area", 0, 2), "尺寸不同");

    var squareMoments = Operators.MomentsRegion2nd(square);
    ExpectGaugeNear("正方形 M11", squareMoments.M11[0], 0, 1e-12);
    ExpectGaugeNear("正方形 M20", squareMoments.M20[0], 20, 1e-12);
    ExpectGaugeNear("正方形 M02", squareMoments.M02[0], 20, 1e-12);
    var lineMoments = Operators.MomentsRegion2nd(hline);
    ExpectGaugeNear("橫條 M20", lineMoments.M20[0], 0, 1e-12);
    ExpectGaugeNear("橫條 M02", lineMoments.M02[0], 28, 1e-12);
    var vertMoments = Operators.MomentsRegion2nd(vline);
    ExpectGaugeNear("直條 M20", vertMoments.M20[0], 340, 1e-12);
    ExpectGaugeNear("直條 M02", vertMoments.M02[0], 0, 1e-12);
    var ellMoments = Operators.MomentsRegion2nd(ell);
    ExpectGaugeNear("L 形 M11", ellMoments.M11[0], 216.1764705882354, 1e-9);
    ExpectGaugeNear("L 形 M20", ellMoments.M20[0], 412.82352941176464, 1e-9);
    ExpectGaugeNear("L 形 M02", ellMoments.M02[0], 412.82352941176475, 1e-9);
    var holeMoments = Operators.MomentsRegion2nd(hole);
    ExpectGaugeNear("帶洞 M11", holeMoments.M11[0], -41.890909090909915, 1e-9);
    ExpectGaugeNear("帶洞 M20", holeMoments.M20[0], 5293.10909090909, 1e-8);
    var emptyMoments = Operators.MomentsRegion2nd(new[] { empty, pixel });
    if (emptyMoments.M11[0] != 0 || emptyMoments.M20[1] != 0 || emptyMoments.M02[1] != 0)
        throw new InvalidOperationException("空物件與單像素的二次矩應是 0");
    if (Operators.MomentsRegion2nd(Array.Empty<Region>()).M11.Length != 0)
        throw new InvalidOperationException("沒有物件時二次矩應是空陣列");

    double[] nativeCirc = Operators.Circularity(objects);
    double[] nativeCompact = Operators.Compactness(objects);
    double[] nativeConvex = Operators.Convexity(objects);
    double[] nativeLength = Operators.Contlength(objects);
    double[] nativeRect = Operators.Rectangularity(objects);
    double[] nativeRound = Operators.Roundness(objects);
    double[] nativeEcc = Operators.Eccentricity(objects);
    var nativeMoments = Operators.MomentsRegion2nd(objects);
    double worst = 0;
    NativeCore.UseNative = false;
    try
    {
        worst = Math.Max(worst, FeatureDiff(nativeCirc, Operators.Circularity(objects)));
        worst = Math.Max(worst, FeatureDiff(nativeCompact, Operators.Compactness(objects)));
        worst = Math.Max(worst, FeatureDiff(nativeConvex, Operators.Convexity(objects)));
        worst = Math.Max(worst, FeatureDiff(nativeLength, Operators.Contlength(objects)));
        worst = Math.Max(worst, FeatureDiff(nativeRect, Operators.Rectangularity(objects)));
        worst = Math.Max(worst, FeatureDiff(nativeRound, Operators.Roundness(objects)));
        worst = Math.Max(worst, FeatureDiff(nativeEcc, Operators.Eccentricity(objects)));
        var managedMoments = Operators.MomentsRegion2nd(objects);
        worst = Math.Max(worst, FeatureDiff(nativeMoments.M11, managedMoments.M11));
        worst = Math.Max(worst, FeatureDiff(nativeMoments.M20, managedMoments.M20));
        worst = Math.Max(worst, FeatureDiff(nativeMoments.M02, managedMoments.M02));
        var managedStd = Operators.SelectShapeStd(pool, "convex", 90);
        if (managedStd.Length != convex.Length)
            throw new InvalidOperationException("C# 後備的 convex 篩選個數不同");
    }
    finally
    {
        NativeCore.UseNative = true;
    }
    if (worst > 0)
        throw new InvalidOperationException($"第 67 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 67 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch68()
{
    var canvas = ImageBuffer.Gray(30, 20, new byte[600]);
    Region empty = new(30, 20, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    Region pixel = Operators.Rectangle(canvas, 3, 4, 3, 4);
    Region square = Operators.Rectangle(canvas, 4, 4, 7, 7);
    Region ell = Operators.Union(Operators.Rectangle(canvas, 2, 2, 11, 4), Operators.Rectangle(canvas, 9, 2, 11, 11));
    Region hole = Operators.Difference(Operators.Rectangle(canvas, 2, 2, 17, 17), Operators.Rectangle(canvas, 6, 6, 11, 11));
    Region twoHole = Operators.Difference(
        Operators.Difference(Operators.Rectangle(canvas, 1, 1, 18, 22), Operators.Rectangle(canvas, 4, 4, 7, 7)),
        Operators.Rectangle(canvas, 12, 12, 17, 15));
    Region solid = Operators.Rectangle(canvas, 2, 2, 8, 8);

    var square3 = Operators.MomentsRegion3rd(square);
    if (square3.M21[0] != 0 || square3.M12[0] != 0 || square3.M03[0] != 0 || square3.M30[0] != 0)
        throw new InvalidOperationException("正方形的三次矩應是 0");
    var empty3 = Operators.MomentsRegion3rd(new[] { empty, pixel });
    if (empty3.M21[0] != 0 || empty3.M30[1] != 0)
        throw new InvalidOperationException("空物件與單像素的三次矩應是 0");
    var ell3 = Operators.MomentsRegion3rd(ell);
    ExpectGaugeNear("L 形 M21", ell3.M21[0], -334.861591695495, 1e-9);
    ExpectGaugeNear("L 形 M12", ell3.M12[0], 334.8615916955023, 1e-9);
    ExpectGaugeNear("L 形 M03", ell3.M03[0], 890.1384083044971, 1e-9);
    ExpectGaugeNear("L 形 M30", ell3.M30[0], -890.1384083044945, 1e-9);
    if (Operators.MomentsRegion3rd(Array.Empty<Region>()).M21.Length != 0)
        throw new InvalidOperationException("沒有物件時三次矩應是空陣列");

    ExpectGaugeNear("帶洞像素", Operators.AreaHoles(hole)[0], 36, 0);
    ExpectGaugeNear("無洞", Operators.AreaHoles(solid)[0], 0, 0);
    ExpectGaugeNear("空物件洞", Operators.AreaHoles(empty)[0], 0, 0);
    double twoArea = Operators.AreaHoles(twoHole)[0];
    if (twoArea != 16 + 24)
        throw new InvalidOperationException($"兩個洞的像素應是 40，得到 {twoArea}");
    if (Operators.AreaHoles(Array.Empty<Region>()).Length != 0)
        throw new InvalidOperationException("沒有物件時孔洞面積應是空陣列");
    if (Operators.RegionFeatures(hole, "area_holes")[0] == Operators.AreaHoles(hole)[0])
        throw new InvalidOperationException("area_holes 算子應是像素數，不是輪廓面積");

    Region a = Operators.Rectangle(canvas, 1, 1, 2, 4);
    Region b = Operators.Rectangle(canvas, 1, 10, 4, 14);
    Region c = Operators.Rectangle(canvas, 8, 1, 9, 4);
    Region d = Operators.Rectangle(canvas, 8, 10, 10, 12);
    Region[] pool = { a, b, c, d };
    if (a.Area != 8 || b.Area != 20 || c.Area != 8 || d.Area != 9)
        throw new InvalidOperationException("排序測試的面積不對");
    Region[] down = Operators.SortFeature(pool, "area", "down");
    if (down[0].Area != 20 || down[1].Area != 9 || down[2] != a || down[3] != c)
        throw new InvalidOperationException("down 排序或同分次序不對");
    Region[] up = Operators.SortFeature(pool, "'area'", "up");
    if (up[0] != a || up[1] != c || up[2].Area != 9 || up[3].Area != 20)
        throw new InvalidOperationException("up 排序或同分次序不對");
    Region[] top = Operators.SelectTop(pool, 2, "area", "down");
    if (top.Length != 2 || top[0].Area != 20 || top[1].Area != 9)
        throw new InvalidOperationException("select_top 沒有留下前兩名");
    if (Operators.SelectExtreme(pool, "max", "area")[0].Area != 20)
        throw new InvalidOperationException("最大面積不對");
    if (Operators.SelectExtreme(pool, "min", "area")[0] != a)
        throw new InvalidOperationException("最小面積同分應留原來較前的物件");
    double[] ranks = Operators.FeatureRank(pool, "area", "down");
    if (ranks[0] != 3 || ranks[1] != 1 || ranks[2] != 4 || ranks[3] != 2)
        throw new InvalidOperationException("名次不對");
    double[] indexes = Operators.FeatureIndex(pool, "area", "down");
    if (indexes[0] != 2 || indexes[1] != 4 || indexes[2] != 1 || indexes[3] != 3)
        throw new InvalidOperationException("排序編號不對");
    Region[] picked = Operators.SelectRank(pool, new[] { 1.0, 3.0 }, "area", "down");
    if (picked.Length != 2 || picked[0].Area != 20 || picked[1] != a)
        throw new InvalidOperationException("select_rank 沒有依名次留下物件");
    Region[] above = Operators.SelectRelative(pool, 50, "area", "above");
    if (above.Length != 2 || above[0].Area != 20 || above[1].Area != 9)
        throw new InvalidOperationException("百分位 above 不對");
    Region[] below = Operators.SelectRelative(pool, 50, "area", "below");
    if (below.Length != 2 || below[0] != a || below[1] != c)
        throw new InvalidOperationException("百分位 below 不對");
    var span = Operators.FeatureRange(pool, "area");
    if (span.Minimum != 8 || span.Maximum != 20)
        throw new InvalidOperationException("特徵範圍不對");
    var one = Operators.FeatureRange(b, "area");
    if (one.Minimum != 20 || one.Maximum != 20)
        throw new InvalidOperationException("單一物件的範圍應是 0");
    if (Operators.SelectRelative(b, 50, "area", "above").Length != 1)
        throw new InvalidOperationException("單一物件應留在百分位上");

    ExpectGaugeThrow(() => Operators.SortFeature(Array.Empty<Region>(), "area", "down"), "空");
    ExpectGaugeThrow(() => Operators.SelectTop(pool, 0, "area", "down"), "Count");
    ExpectGaugeThrow(() => Operators.SelectTop(pool, 9, "area", "down"), "超出");
    ExpectGaugeThrow(() => Operators.SelectExtreme(pool, "mid", "area"), "Which");
    ExpectGaugeThrow(() => Operators.SortFeature(pool, "area", "side"), "Order");
    ExpectGaugeThrow(() => Operators.SelectRank(pool, new[] { 0.0 }, "area", "down"), "名次");
    ExpectGaugeThrow(() => Operators.SelectRank(pool, new[] { 1.0, 1.0 }, "area", "down"), "重複");
    ExpectGaugeThrow(() => Operators.SelectRelative(pool, 101, "area", "above"), "Percent");
    ExpectGaugeThrow(() => Operators.SelectRelative(pool, 50, "area", "mid"), "Side");
    ExpectGaugeThrow(() => Operators.FeatureRange(pool, "no_such"), "不支援的特徵");
    ExpectGaugeThrow(() => Operators.FeatureRank(Array.Empty<Region>(), "area", "down"), "空");
    ExpectGaugeThrow(() => Operators.FeatureRange(Array.Empty<Region>(), "area"), "空");

    double[] nativeM21 = ell3.M21;
    double[] nativeHoles = Operators.AreaHoles(new[] { hole, twoHole, solid, empty });
    double[] nativeRank = ranks;
    double worst = 0;
    NativeCore.UseNative = false;
    try
    {
        var managed3 = Operators.MomentsRegion3rd(ell);
        worst = Math.Max(worst, FeatureDiff(nativeM21, managed3.M21));
        worst = Math.Max(worst, FeatureDiff(ell3.M12, managed3.M12));
        worst = Math.Max(worst, FeatureDiff(ell3.M03, managed3.M03));
        worst = Math.Max(worst, FeatureDiff(ell3.M30, managed3.M30));
        worst = Math.Max(worst, FeatureDiff(nativeHoles, Operators.AreaHoles(new[] { hole, twoHole, solid, empty })));
        worst = Math.Max(worst, FeatureDiff(nativeRank, Operators.FeatureRank(pool, "area", "down")));
        var managedSpan = Operators.FeatureRange(pool, "area");
        worst = Math.Max(worst, Math.Abs(span.Minimum - managedSpan.Minimum));
        worst = Math.Max(worst, Math.Abs(span.Maximum - managedSpan.Maximum));
        if (Operators.SelectRelative(pool, 50, "area", "above").Length != above.Length)
            throw new InvalidOperationException("C# 後備的百分位篩選個數不同");
    }
    finally
    {
        NativeCore.UseNative = true;
    }
    if (worst > 0)
        throw new InvalidOperationException($"第 68 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 68 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch69()
{
    var blank = new byte[80 * 60];
    for (int row = 10; row <= 29; row++)
    {
        for (int col = 10; col <= 19; col++)
            blank[row * 80 + col] = 50;
        for (int col = 20; col <= 29; col++)
            blank[row * 80 + col] = 200;
        for (int col = 40; col <= 59; col++)
            blank[row * 80 + col] = 100;
    }
    for (int row = 40; row <= 49; row++)
        for (int col = 40; col <= 59; col++)
            blank[row * 80 + col] = 200;
    for (int row = 50; row <= 59; row++)
        for (int col = 40; col <= 59; col++)
            blank[row * 80 + col] = 50;
    ImageBuffer picture = ImageBuffer.Gray(80, 60, blank);
    Region rightLeft = Operators.Rectangle(picture, 10, 10, 29, 19);
    Region rightRight = Operators.Rectangle(picture, 10, 20, 29, 29);
    Region right = Operators.Union(rightLeft, rightRight);
    Region flat = Operators.Rectangle(picture, 10, 40, 19, 59);
    Region top = Operators.Union(Operators.Rectangle(picture, 40, 40, 49, 59), Operators.Rectangle(picture, 50, 40, 59, 59));
    Region[] parts = { right, flat, top };

    var offset = Operators.GrayOffset(parts, picture);
    ExpectGaugeNear("右亮列", offset.DRow[0], 0, 1e-12);
    ExpectGaugeNear("右亮行", offset.DColumn[0], 3, 1e-12);
    ExpectGaugeNear("均勻列", offset.DRow[1], 0, 1e-12);
    ExpectGaugeNear("上亮列", offset.DRow[2], -3, 1e-12);
    double[] shift = Operators.GrayShift(parts, picture);
    if (shift[0] != 3 || shift[1] != 0 || shift[2] != 3)
        throw new InvalidOperationException("gray_shift 不對");
    double[] phi = Operators.GrayDirection(parts, picture);
    if (phi[0] != 0 || phi[1] != 0 || phi[2] != 270)
        throw new InvalidOperationException("gray_direction 不對");
    string[] sides = Operators.BrightSide(parts, picture);
    if (sides[0] != "right" || sides[1] != "center" || sides[2] != "above")
        throw new InvalidOperationException("bright_side 不對");
    double[] balance = Operators.GrayBalance(parts, picture);
    ExpectGaugeNear("右亮平衡", balance[0], 1.0 - 3.0 / 9.5, 1e-12);
    if (balance[1] != 1)
        throw new InvalidOperationException("均勻平衡應是 1");
    Region[] bright = Operators.BrightHalf(parts, picture);
    Region[] dark = Operators.DarkHalf(parts, picture);
    if (bright[0].Area != 200 || dark[0].Area != 200)
        throw new InvalidOperationException("亮暗半邊面積不對");
    Region[] kept = Operators.SelectBright(parts, picture, "right", 1);
    if (kept.Length != 1 || kept[0].Area != 400)
        throw new InvalidOperationException("select_bright right 不對");
    Region[] middle = Operators.SelectBright(parts, picture, "'center'", 0.5);
    if (middle.Length != 1 || middle[0].Area != 200)
        throw new InvalidOperationException("select_bright center 不對");

    var edgeBlank = new byte[80 * 60];
    for (int row = 10; row <= 29; row++)
        for (int col = 10; col <= 29; col++)
            edgeBlank[row * 80 + col] = 200;
    for (int row = 8; row <= 31; row++)
        for (int col = 38; col <= 61; col++)
            edgeBlank[row * 80 + col] = 100;
    for (int row = 10; row <= 29; row++)
        for (int col = 40; col <= 59; col++)
            edgeBlank[row * 80 + col] = 100;
    for (int row = 38; row <= 59; row++)
        for (int col = 8; col <= 31; col++)
            edgeBlank[row * 80 + col] = 180;
    for (int row = 40; row <= 59; row++)
        for (int col = 10; col <= 29; col++)
            edgeBlank[row * 80 + col] = 20;
    ImageBuffer edgePic = ImageBuffer.Gray(80, 60, edgeBlank);
    Region sharp = Operators.Rectangle(edgePic, 10, 10, 29, 29);
    Region flatEdge = Operators.Rectangle(edgePic, 10, 40, 29, 59);
    Region darkObj = Operators.Rectangle(edgePic, 40, 10, 59, 29);
    Region[] edgeParts = { sharp, flatEdge, darkObj };
    double[] contrast = Operators.EdgeContrast(edgeParts, edgePic);
    double[] absContrast = Operators.EdgeAbs(edgeParts, edgePic);
    if (contrast[0] != 200 || contrast[1] != 0 || contrast[2] != -160)
        throw new InvalidOperationException($"edge_contrast 不對 {contrast[0]} {contrast[1]} {contrast[2]}");
    if (absContrast[0] != 200 || absContrast[1] != 0 || absContrast[2] != 160)
        throw new InvalidOperationException("edge_abs 不對");

    ImageBuffer black = ImageBuffer.Gray(20, 20, new byte[400]);
    Region box = Operators.Rectangle(black, 2, 2, 11, 11);
    var blackOffset = Operators.GrayOffset(box, black);
    if (blackOffset.DRow[0] != 0 || Operators.GrayBalance(box, black)[0] != 1 || Operators.BrightSide(box, black)[0] != "center")
        throw new InvalidOperationException("全黑應在正中間");
    if (Operators.BrightHalf(box, black)[0].Area != 100)
        throw new InvalidOperationException("全黑的亮半邊應是整個物件");

    var oddPixels = new byte[81];
    for (int i = 0; i < oddPixels.Length; i++)
        oddPixels[i] = 10;
    for (int row = 1; row <= 7; row++)
        for (int col = 5; col <= 7; col++)
            oddPixels[row * 9 + col] = 200;
    ImageBuffer oddPic = ImageBuffer.Gray(9, 9, oddPixels);
    Region odd = Operators.Rectangle(oddPic, 1, 1, 7, 7);
    if (Operators.BrightHalf(odd, oddPic)[0].Area != 21)
        throw new InvalidOperationException("奇數寬的中心行不應留在半邊");

    var leftPixels = new byte[80 * 60];
    for (int row = 10; row <= 29; row++)
    {
        for (int col = 10; col <= 19; col++)
            leftPixels[row * 80 + col] = 200;
        for (int col = 20; col <= 29; col++)
            leftPixels[row * 80 + col] = 50;
    }
    ImageBuffer leftPic = ImageBuffer.Gray(80, 60, leftPixels);
    Region leftBlock = Operators.Rectangle(leftPic, 10, 10, 29, 29);
    if (Operators.BrightSide(leftBlock, leftPic)[0] != "left" || Operators.GrayDirection(leftBlock, leftPic)[0] != 180)
        throw new InvalidOperationException("左亮應是 left、180 度");

    var belowPixels = new byte[80 * 60];
    for (int row = 10; row <= 19; row++)
        for (int col = 10; col <= 29; col++)
            belowPixels[row * 80 + col] = 50;
    for (int row = 20; row <= 29; row++)
        for (int col = 10; col <= 29; col++)
            belowPixels[row * 80 + col] = 200;
    ImageBuffer belowPic = ImageBuffer.Gray(80, 60, belowPixels);
    Region belowBlock = Operators.Rectangle(belowPic, 10, 10, 29, 29);
    if (Operators.BrightSide(belowBlock, belowPic)[0] != "below" || Operators.GrayDirection(belowBlock, belowPic)[0] != 90)
        throw new InvalidOperationException("下亮應是 below、90 度");

    var colorPixels = new byte[80 * 60 * 3];
    for (int i = 0; i < blank.Length; i++)
    {
        colorPixels[i * 3] = blank[i];
        colorPixels[i * 3 + 1] = blank[i];
        colorPixels[i * 3 + 2] = blank[i];
    }
    ImageBuffer colorPic = ImageBuffer.Bgr(80, 60, colorPixels);
    ExpectGaugeNear("彩色右亮行", Operators.GrayOffset(right, colorPic).DColumn[0], 3, 1e-12);

    ImageBuffer pixelPic = ImageBuffer.Gray(8, 8, new byte[64]);
    Region pixel = Operators.Rectangle(pixelPic, 3, 3, 3, 3);
    if (Operators.EdgeContrast(pixel, pixelPic)[0] != 0)
        throw new InvalidOperationException("單像素內外都是 0 時對比應是 0");

    ImageBuffer fullPic = ImageBuffer.Gray(8, 8, new byte[64]);
    Region full = Operators.Rectangle(fullPic, 0, 0, 7, 7);
    ExpectGaugeThrow(() => Operators.EdgeContrast(full, fullPic), "外側");
    ExpectGaugeThrow(() => Operators.GrayOffset(Array.Empty<Region>(), picture), "空");
    ExpectGaugeThrow(() => Operators.GrayOffset(new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()), picture), "空");
    ExpectGaugeThrow(() => Operators.GrayOffset(right, ImageBuffer.Gray(20, 10, new byte[200])), "尺寸");
    ExpectGaugeThrow(() => Operators.SelectBright(parts, picture, "mid", 1), "Side");
    ExpectGaugeThrow(() => Operators.SelectBright(parts, picture, "right", -1), "MinShift");

    double[] nativeShift = shift;
    double[] nativeContrast = contrast;
    double worst = 0;
    NativeCore.UseNative = false;
    try
    {
        worst = Math.Max(worst, FeatureDiff(nativeShift, Operators.GrayShift(parts, picture)));
        worst = Math.Max(worst, FeatureDiff(offset.DColumn, Operators.GrayOffset(parts, picture).DColumn));
        worst = Math.Max(worst, FeatureDiff(balance, Operators.GrayBalance(parts, picture)));
        worst = Math.Max(worst, FeatureDiff(phi, Operators.GrayDirection(parts, picture)));
        worst = Math.Max(worst, FeatureDiff(nativeContrast, Operators.EdgeContrast(edgeParts, edgePic)));
        if (Operators.BrightHalf(parts, picture)[0].Area != 200)
            throw new InvalidOperationException("C# 後備的亮半邊面積不同");
        if (Operators.BrightSide(parts, picture)[0] != "right")
            throw new InvalidOperationException("C# 後備的側邊不同");
    }
    finally
    {
        NativeCore.UseNative = true;
    }
    if (worst > 0)
        throw new InvalidOperationException($"第 69 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 69 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch70()
{
    var edgeBlank = new byte[80 * 60];
    for (int row = 10; row <= 29; row++)
        for (int col = 10; col <= 29; col++)
            edgeBlank[row * 80 + col] = 200;
    for (int row = 8; row <= 31; row++)
        for (int col = 38; col <= 61; col++)
            edgeBlank[row * 80 + col] = 100;
    for (int row = 10; row <= 29; row++)
        for (int col = 40; col <= 59; col++)
            edgeBlank[row * 80 + col] = 100;
    for (int row = 38; row <= 59; row++)
        for (int col = 8; col <= 31; col++)
            edgeBlank[row * 80 + col] = 180;
    for (int row = 40; row <= 59; row++)
        for (int col = 10; col <= 29; col++)
            edgeBlank[row * 80 + col] = 20;
    ImageBuffer edgePic = ImageBuffer.Gray(80, 60, edgeBlank);
    Region sharp = Operators.Rectangle(edgePic, 10, 10, 29, 29);
    Region flatEdge = Operators.Rectangle(edgePic, 10, 40, 29, 59);
    Region darkObj = Operators.Rectangle(edgePic, 40, 10, 59, 29);
    Region[] edgeParts = { sharp, flatEdge, darkObj };

    double[] inner = Operators.InnerGray(edgeParts, edgePic);
    double[] outer = Operators.OuterGray(edgeParts, edgePic);
    if (inner[0] != 200 || inner[1] != 100 || inner[2] != 20)
        throw new InvalidOperationException($"inner_gray 不對 {inner[0]} {inner[1]} {inner[2]}");
    if (outer[0] != 0 || outer[1] != 100 || outer[2] != 180)
        throw new InvalidOperationException($"outer_gray 不對 {outer[0]} {outer[1]} {outer[2]}");
    Region[] kept = Operators.SelectEdge(edgeParts, edgePic, 100);
    if (kept.Length != 2 || kept[0].Area != 400 || kept[1].Area != 400)
        throw new InvalidOperationException("select_edge 100 不對");
    Region[] soft = Operators.SelectSoft(edgeParts, edgePic, 10);
    if (soft.Length != 1 || soft[0].Area != 400)
        throw new InvalidOperationException("select_soft 10 不對");
    Region[] best = Operators.StrongestEdge(edgeParts, edgePic);
    if (best.Length != 1 || best[0].Area != 400)
        throw new InvalidOperationException("strongest_edge 不對");
    var bestCenter = Operators.AreaCenterOf(best)[0];
    ExpectGaugeNear("strongest_edge 列", bestCenter.Row, 19.5, 1e-12);
    Region[] innerRing = Operators.EdgeRing(edgeParts, edgePic, "inner");
    Region[] outerRing = Operators.EdgeRing(edgeParts, edgePic, "'outer'");
    if (innerRing.Length != 3 || innerRing[0].Area != 76 || outerRing[0].Area != 84)
        throw new InvalidOperationException("edge_ring 面積不對");
    if (innerRing[0].Rows.Length != 38 || outerRing[0].Rows.Length != 42)
        throw new InvalidOperationException("edge_ring 行程數不對");

    var gapBlank = new byte[80 * 60];
    for (int row = 15; row <= 34; row++)
        for (int col = 15; col <= 34; col++)
            gapBlank[row * 80 + col] = 200;
    for (int row = 20; row <= 24; row++)
        gapBlank[row * 80 + 35] = 210;
    for (int row = 15; row <= 34; row++)
        for (int col = 50; col <= 69; col++)
            gapBlank[row * 80 + col] = 200;
    for (int row = 36; row <= 59; row++)
        for (int col = 6; col <= 29; col++)
            gapBlank[row * 80 + col] = 100;
    ImageBuffer gapPic = ImageBuffer.Gray(80, 60, gapBlank);
    Region gap = Operators.Rectangle(gapPic, 15, 15, 34, 34);
    Region sharpGap = Operators.Rectangle(gapPic, 15, 50, 34, 69);
    Region flatGap = Operators.Rectangle(gapPic, 38, 8, 57, 27);
    Region[] gapParts = { gap, sharpGap, flatGap };
    double[] edgeMin = Operators.EdgeMin(gapParts, gapPic);
    double[] edgeFloor = Operators.EdgeFloor(gapParts, gapPic);
    var edgePoint = Operators.EdgeMinPoint(gapParts, gapPic);
    string[] edgeSide = Operators.EdgeMinSide(gapParts, gapPic);
    if (edgeMin[0] != -10 || edgeMin[1] != 200 || edgeMin[2] != 0)
        throw new InvalidOperationException($"edge_min 不對 {edgeMin[0]} {edgeMin[1]} {edgeMin[2]}");
    if (edgeFloor[0] != 10 || edgeFloor[1] != 200 || edgeFloor[2] != 0)
        throw new InvalidOperationException("edge_floor 不對");
    if (edgePoint.Row[0] != 20 || edgePoint.Column[0] != 34 || edgePoint.Row[1] != 15 || edgePoint.Column[1] != 50 || edgePoint.Row[2] != 38 || edgePoint.Column[2] != 8)
        throw new InvalidOperationException("edge_min_point 不對");
    if (edgeSide[0] != "right" || edgeSide[1] != "above" || edgeSide[2] != "above")
        throw new InvalidOperationException("edge_min_side 不對");

    ImageBuffer pixelPic = ImageBuffer.Gray(8, 8, PixelGray(3, 3, 200));
    Region pixel = Operators.Rectangle(pixelPic, 3, 3, 3, 3);
    if (Operators.InnerGray(pixel, pixelPic)[0] != 200 || Operators.OuterGray(pixel, pixelPic)[0] != 0)
        throw new InvalidOperationException("單像素內外圈不對");
    if (Operators.EdgeRing(pixel, pixelPic, "INNER")[0].Area != 1 || Operators.EdgeRing(pixel, pixelPic, "outer")[0].Area != 8)
        throw new InvalidOperationException("單像素環帶不對");
    if (Operators.EdgeMin(pixel, pixelPic)[0] != 200 || Operators.EdgeMinSide(pixel, pixelPic)[0] != "above")
        throw new InvalidOperationException("單像素最弱點不對");
    var pixelPoint = Operators.EdgeMinPoint(pixel, pixelPic);
    if (pixelPoint.Row[0] != 3 || pixelPoint.Column[0] != 3)
        throw new InvalidOperationException("單像素座標不對");

    ImageBuffer cornerPic = ImageBuffer.Gray(8, 8, PixelGray(0, 0, 10));
    Region corner = Operators.Rectangle(cornerPic, 0, 0, 0, 0);
    if (Operators.EdgeMin(corner, cornerPic)[0] != 10 || Operators.EdgeMinSide(corner, cornerPic)[0] != "below")
        throw new InvalidOperationException("角落最弱點不對");

    var borderPixels = new byte[64];
    for (int row = 0; row <= 3; row++)
        for (int col = 0; col <= 3; col++)
            borderPixels[row * 8 + col] = 50;
    ImageBuffer borderPic = ImageBuffer.Gray(8, 8, borderPixels);
    Region border = Operators.Rectangle(borderPic, 0, 0, 3, 3);
    var borderPoint = Operators.EdgeMinPoint(border, borderPic);
    if (borderPoint.Row[0] != 0 || borderPoint.Column[0] != 3 || Operators.EdgeMinSide(border, borderPic)[0] != "right")
        throw new InvalidOperationException("貼邊最弱點不對");
    if (Operators.EdgeRing(border, borderPic, "inner")[0].Area != 7 || Operators.EdgeRing(border, borderPic, "outer")[0].Area != 9)
        throw new InvalidOperationException("貼邊環帶不對");

    var linePixels = new byte[64];
    for (int col = 1; col <= 5; col++)
        linePixels[4 * 8 + col] = 5;
    ImageBuffer linePic = ImageBuffer.Gray(8, 8, linePixels);
    Region line = Operators.Rectangle(linePic, 4, 1, 4, 5);
    var linePoint = Operators.EdgeMinPoint(line, linePic);
    if (Operators.InnerGray(line, linePic)[0] != 5 || linePoint.Row[0] != 4 || linePoint.Column[0] != 1 || Operators.EdgeMinSide(line, linePic)[0] != "above")
        throw new InvalidOperationException("單像素寬線不對");

    var threshPixels = new byte[400];
    for (int row = 5; row <= 14; row++)
        for (int col = 5; col <= 14; col++)
            threshPixels[row * 20 + col] = 50;
    ImageBuffer threshPic = ImageBuffer.Gray(20, 20, threshPixels);
    Region thresh = Operators.Rectangle(threshPic, 5, 5, 14, 14);
    if (Operators.SelectEdge(thresh, threshPic, 50).Length != 1 || Operators.SelectEdge(thresh, threshPic, 50 + 1e-9).Length != 1)
        throw new InvalidOperationException("select_edge 應含 1e-9");
    if (Operators.SelectEdge(thresh, threshPic, 50 + 2e-9).Length != 0)
        throw new InvalidOperationException("select_edge 超過 1e-9 應丟掉");
    if (Operators.SelectSoft(thresh, threshPic, 50).Length != 1 || Operators.SelectSoft(thresh, threshPic, 50 - 1e-9).Length != 1)
        throw new InvalidOperationException("select_soft 應含 1e-9");
    if (Operators.SelectSoft(thresh, threshPic, 49.999).Length != 0)
        throw new InvalidOperationException("select_soft 低於門檻應丟掉");
    ImageBuffer zeroPic = ImageBuffer.Gray(8, 8, new byte[64]);
    Region zeroPixel = Operators.Rectangle(zeroPic, 3, 3, 3, 3);
    if (Operators.SelectSoft(zeroPixel, zeroPic, 0).Length != 1)
        throw new InvalidOperationException("零對比應被 select_soft 0 留下");

    var tiePixels = new byte[20 * 40];
    for (int i = 0; i < tiePixels.Length; i++)
        tiePixels[i] = 100;
    for (int row = 2; row <= 7; row++)
    {
        for (int col = 2; col <= 7; col++)
            tiePixels[row * 40 + col] = 180;
        for (int col = 20; col <= 25; col++)
            tiePixels[row * 40 + col] = 20;
    }
    ImageBuffer tiePic = ImageBuffer.Gray(40, 20, tiePixels);
    Region tieA = Operators.Rectangle(tiePic, 2, 2, 7, 7);
    Region tieB = Operators.Rectangle(tiePic, 2, 20, 7, 25);
    Region[] tieBest = Operators.StrongestEdge(new[] { tieA, tieB }, tiePic);
    var tieCenter = Operators.AreaCenterOf(tieBest)[0];
    ExpectGaugeNear("同分留前面", tieCenter.Column, 4.5, 1e-12);

    ImageBuffer fullPic = ImageBuffer.Gray(8, 8, new byte[64]);
    Region full = Operators.Rectangle(fullPic, 0, 0, 7, 7);
    ExpectGaugeThrow(() => Operators.InnerGray(full, fullPic), "貼滿");
    ExpectGaugeThrow(() => Operators.EdgeRing(full, fullPic, "inner"), "貼滿");
    ExpectGaugeThrow(() => Operators.EdgeMin(full, fullPic), "沒有外側");
    ExpectGaugeThrow(() => Operators.InnerGray(Array.Empty<Region>(), edgePic), "空");
    ExpectGaugeThrow(() => Operators.SelectEdge(Array.Empty<Region>(), edgePic, -1), "空");
    ExpectGaugeThrow(() => Operators.InnerGray(new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()), edgePic), "空");
    ExpectGaugeThrow(() => Operators.InnerGray(sharp, ImageBuffer.Gray(20, 10, new byte[200])), "尺寸");
    ExpectGaugeThrow(() => Operators.SelectEdge(edgeParts, edgePic, -1), "MinContrast");
    ExpectGaugeThrow(() => Operators.SelectSoft(edgeParts, edgePic, -1), "MaxContrast");
    ExpectGaugeThrow(() => Operators.EdgeRing(edgeParts, edgePic, "mid"), "Which");
    ExpectGaugeThrow(() => Operators.EdgeRing(Array.Empty<Region>(), edgePic, "mid"), "空");

    double[] nativeInner = inner;
    double[] nativeOuter = outer;
    double[] nativeMin = edgeMin;
    double[] nativeFloor = edgeFloor;
    double[] nativeRow = edgePoint.Row;
    double[] nativeCol = edgePoint.Column;
    double worst = 0;
    NativeCore.UseNative = false;
    try
    {
        worst = Math.Max(worst, FeatureDiff(nativeInner, Operators.InnerGray(edgeParts, edgePic)));
        worst = Math.Max(worst, FeatureDiff(nativeOuter, Operators.OuterGray(edgeParts, edgePic)));
        worst = Math.Max(worst, FeatureDiff(nativeMin, Operators.EdgeMin(gapParts, gapPic)));
        worst = Math.Max(worst, FeatureDiff(nativeFloor, Operators.EdgeFloor(gapParts, gapPic)));
        var managedPoint = Operators.EdgeMinPoint(gapParts, gapPic);
        worst = Math.Max(worst, FeatureDiff(nativeRow, managedPoint.Row));
        worst = Math.Max(worst, FeatureDiff(nativeCol, managedPoint.Column));
        if (Operators.EdgeRing(edgeParts, edgePic, "inner")[0].Area != 76)
            throw new InvalidOperationException("C# 後備的內圈面積不同");
        if (Operators.EdgeMinSide(gapParts, gapPic)[0] != "right")
            throw new InvalidOperationException("C# 後備的最弱側不同");
        if (Operators.SelectEdge(edgeParts, edgePic, 100).Length != 2)
            throw new InvalidOperationException("C# 後備的 select_edge 不同");
    }
    finally
    {
        NativeCore.UseNative = true;
    }
    if (worst > 0)
        throw new InvalidOperationException($"第 70 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 70 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch71()
{
    var gapBlank = new byte[80 * 60];
    for (int row = 15; row <= 34; row++)
        for (int col = 15; col <= 34; col++)
            gapBlank[row * 80 + col] = 200;
    for (int row = 20; row <= 24; row++)
        gapBlank[row * 80 + 35] = 210;
    for (int row = 15; row <= 34; row++)
        for (int col = 50; col <= 69; col++)
            gapBlank[row * 80 + col] = 200;
    for (int row = 36; row <= 59; row++)
        for (int col = 6; col <= 29; col++)
            gapBlank[row * 80 + col] = 100;
    ImageBuffer gapPic = ImageBuffer.Gray(80, 60, gapBlank);
    Region gap = Operators.Rectangle(gapPic, 15, 15, 34, 34);
    Region sharpGap = Operators.Rectangle(gapPic, 15, 50, 34, 69);
    Region flatGap = Operators.Rectangle(gapPic, 38, 8, 57, 27);
    Region[] gapParts = { gap, sharpGap, flatGap };
    double[] weakCount = Operators.WeakCount(gapParts, gapPic, 30);
    if (weakCount[0] != 5 || weakCount[1] != 0 || weakCount[2] != 76)
        throw new InvalidOperationException($"weak_count 不對 {weakCount[0]} {weakCount[1]} {weakCount[2]}");
    Region[] weak = Operators.WeakEdge(gapParts, gapPic, 30);
    if (weak.Length != 2 || weak[0].Area != 5 || weak[1].Area != 76)
        throw new InvalidOperationException("weak_edge 不對");
    var weakCenter = Operators.AreaCenterOf(weak[0])[0];
    ExpectGaugeNear("weak_edge 列", weakCenter.Row, 22, 1e-12);
    ExpectGaugeNear("weak_edge 行", weakCenter.Column, 34, 1e-12);
    Region[] closed = Operators.SelectClosed(gapParts, gapPic, 100);
    if (closed.Length != 1 || closed[0].Area != 400)
        throw new InvalidOperationException("select_closed 不對");
    Region[] broken = Operators.SelectBroken(gapParts, gapPic, 30);
    if (broken.Length != 2)
        throw new InvalidOperationException("select_broken 不對");

    var threshPixels = new byte[400];
    for (int row = 5; row <= 14; row++)
        for (int col = 5; col <= 14; col++)
            threshPixels[row * 20 + col] = 50;
    ImageBuffer threshPic = ImageBuffer.Gray(20, 20, threshPixels);
    Region thresh = Operators.Rectangle(threshPic, 5, 5, 14, 14);
    if (Operators.WeakCount(thresh, threshPic, 50)[0] != 36 || Operators.WeakCount(thresh, threshPic, 50 + 2e-9)[0] != 36)
        throw new InvalidOperationException("weak_count 應含 1e-9");
    if (Operators.WeakCount(thresh, threshPic, 49.999)[0] != 0)
        throw new InvalidOperationException("weak_count 低於門檻應是 0");
    if (Operators.SelectClosed(thresh, threshPic, 50 + 1e-9).Length != 1 || Operators.SelectClosed(thresh, threshPic, 50 + 2e-9).Length != 0)
        throw new InvalidOperationException("select_closed 門檻不對");
    if (Operators.SelectBroken(thresh, threshPic, 50).Length != 1 || Operators.SelectBroken(thresh, threshPic, 49.999).Length != 0)
        throw new InvalidOperationException("select_broken 門檻不對");

    var bandPixels = new byte[80 * 60];
    for (int row = 10; row <= 19; row++)
    {
        for (int col = 10; col <= 19; col++)
            bandPixels[row * 80 + col] = 40;
        for (int col = 20; col <= 29; col++)
            bandPixels[row * 80 + col] = 180;
    }
    for (int row = 30; row <= 39; row++)
        for (int col = 10; col <= 19; col++)
            bandPixels[row * 80 + col] = 200;
    for (int row = 30; row <= 39; row++)
        for (int col = 40; col <= 59; col++)
            bandPixels[row * 80 + col] = 20;
    for (int row = 30; row <= 31; row++)
        for (int col = 40; col <= 41; col++)
            bandPixels[row * 80 + col] = 255;
    ImageBuffer bandPic = ImageBuffer.Gray(80, 60, bandPixels);
    Region blockA = Operators.Union(Operators.Rectangle(bandPic, 10, 10, 19, 19), Operators.Rectangle(bandPic, 10, 20, 19, 29));
    Region blockB = Operators.Rectangle(bandPic, 30, 10, 39, 19);
    Region blockC = Operators.Rectangle(bandPic, 30, 40, 39, 59);
    Region[] bandParts = { blockA, blockB, blockC };
    double[] bandCount = Operators.BandCount(bandParts, bandPic, 100, 255);
    double[] swapped = Operators.BandCount(bandParts, bandPic, 255, 100);
    double[] bandRatio = Operators.BandRatio(bandParts, bandPic, 100, 255);
    if (bandCount[0] != 100 || bandCount[1] != 100 || bandCount[2] != 4 || swapped[0] != 100)
        throw new InvalidOperationException("band_count 不對");
    ExpectGaugeNear("band_ratio 半邊", bandRatio[0], 0.5, 1e-12);
    if (bandRatio[1] != 1)
        throw new InvalidOperationException("band_ratio 全亮應是 1");
    ExpectGaugeNear("band_ratio 小點", bandRatio[2], 0.02, 1e-12);
    Region[] band = Operators.BandRegion(bandParts, bandPic, 100, 255);
    if (band.Length != 3 || band[0].Area != 100 || band[2].Area != 4)
        throw new InvalidOperationException("band_region 不對");
    Region[] bandKept = Operators.SelectBand(bandParts, bandPic, 100, 255, 0.8);
    if (bandKept.Length != 1 || bandKept[0].Area != 100)
        throw new InvalidOperationException("select_band 不對");
    var bright = Operators.BrightPoint(bandParts, bandPic);
    var dark = Operators.DarkPoint(bandParts, bandPic);
    if (bright.Row[0] != 10 || bright.Column[0] != 20 || bright.Gray[0] != 180)
        throw new InvalidOperationException("bright_point 第一個物件不對");
    if (bright.Row[2] != 30 || bright.Column[2] != 40 || bright.Gray[2] != 255)
        throw new InvalidOperationException("bright_point 第三個物件不對");
    if (dark.Row[0] != 10 || dark.Column[0] != 10 || dark.Gray[0] != 40)
        throw new InvalidOperationException("dark_point 第一個物件不對");
    if (dark.Row[1] != 30 || dark.Gray[1] != 200)
        throw new InvalidOperationException("dark_point 第二個物件不對");
    if (dark.Row[2] != 30 || dark.Column[2] != 42 || dark.Gray[2] != 20)
        throw new InvalidOperationException("dark_point 第三個物件不對");

    if (Operators.BandCount(blockA, bandPic, 1, 2)[0] != 0 || Operators.BandRatio(blockA, bandPic, 1, 2)[0] != 0)
        throw new InvalidOperationException("沒有合格像素時個數與比例應是 0");
    if (Operators.BandRegion(blockA, bandPic, 1, 2).Length != 0)
        throw new InvalidOperationException("沒有合格像素時 band_region 應是空的");
    if (Operators.BandCount(blockA, bandPic, -10, 50)[0] != 100)
        throw new InvalidOperationException("負下限應仍能數到 40");
    if (Operators.SelectBand(blockB, bandPic, 200, 200, 1).Length != 1 || Operators.SelectBand(blockB, bandPic, 200, 200, 1 + 2e-9).Length != 0)
        throw new InvalidOperationException("select_band 1e-9 不對");

    var tiePixels = new byte[100];
    for (int i = 0; i < tiePixels.Length; i++)
        tiePixels[i] = 7;
    tiePixels[4 * 10 + 4] = 9;
    tiePixels[4 * 10 + 6] = 9;
    tiePixels[5 * 10 + 3] = 9;
    tiePixels[1 * 10 + 1] = 1;
    tiePixels[1 * 10 + 2] = 1;
    tiePixels[2 * 10 + 0] = 1;
    ImageBuffer tiePic = ImageBuffer.Gray(10, 10, tiePixels);
    Region tie = Operators.Rectangle(tiePic, 1, 1, 7, 7);
    var tieBright = Operators.BrightPoint(tie, tiePic);
    var tieDark = Operators.DarkPoint(tie, tiePic);
    if (tieBright.Row[0] != 4 || tieBright.Column[0] != 4 || tieDark.Row[0] != 1 || tieDark.Column[0] != 1)
        throw new InvalidOperationException("亮暗極值同分應留列小再行小");

    ImageBuffer flatPic = ImageBuffer.Gray(8, 8, FlatGray(33));
    Region flatBox = Operators.Rectangle(flatPic, 2, 2, 5, 5);
    var flatBright = Operators.BrightPoint(flatBox, flatPic);
    var flatDark = Operators.DarkPoint(flatBox, flatPic);
    if (flatBright.Row[0] != 2 || flatBright.Column[0] != 2 || flatDark.Row[0] != 2 || flatDark.Gray[0] != 33)
        throw new InvalidOperationException("常數物件的亮暗點應是同一點");

    ImageBuffer fullPic = ImageBuffer.Gray(8, 8, new byte[64]);
    Region full = Operators.Rectangle(fullPic, 0, 0, 7, 7);
    ExpectGaugeThrow(() => Operators.WeakCount(full, fullPic, 30), "沒有外側");
    ExpectGaugeThrow(() => Operators.WeakCount(full, fullPic, -1), "沒有外側");
    ExpectGaugeThrow(() => Operators.WeakEdge(full, fullPic, -1), "沒有外側");
    ExpectGaugeThrow(() => Operators.WeakCount(Array.Empty<Region>(), gapPic, -1), "空");
    ExpectGaugeThrow(() => Operators.WeakCount(gapParts, gapPic, -1), "MaxContrast");
    ExpectGaugeThrow(() => Operators.SelectClosed(full, fullPic, -1), "沒有外側");
    ExpectGaugeThrow(() => Operators.SelectBroken(full, fullPic, -1), "沒有外側");
    ExpectGaugeThrow(() => Operators.SelectClosed(gapParts, gapPic, -1), "MinContrast");
    ExpectGaugeThrow(() => Operators.BandCount(Array.Empty<Region>(), bandPic, 0, 10), "空");
    ExpectGaugeThrow(() => Operators.SelectBand(Array.Empty<Region>(), bandPic, 0, 255, -0.1), "空");
    ExpectGaugeThrow(() => Operators.SelectBand(bandParts, bandPic, 100, 255, -0.1), "MinRatio");
    ExpectGaugeThrow(() => Operators.BrightPoint(gap, ImageBuffer.Gray(20, 10, new byte[200])), "尺寸");
    ExpectGaugeThrow(() => Operators.BandCount(new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()), bandPic, 0, 10), "空");

    double[] nativeWeak = weakCount;
    double[] nativeBand = bandCount;
    double[] nativeRatio = bandRatio;
    double worst = 0;
    NativeCore.UseNative = false;
    try
    {
        worst = Math.Max(worst, FeatureDiff(nativeWeak, Operators.WeakCount(gapParts, gapPic, 30)));
        worst = Math.Max(worst, FeatureDiff(nativeBand, Operators.BandCount(bandParts, bandPic, 100, 255)));
        worst = Math.Max(worst, FeatureDiff(nativeRatio, Operators.BandRatio(bandParts, bandPic, 100, 255)));
        var managedBright = Operators.BrightPoint(bandParts, bandPic);
        worst = Math.Max(worst, FeatureDiff(bright.Row, managedBright.Row));
        worst = Math.Max(worst, FeatureDiff(bright.Column, managedBright.Column));
        worst = Math.Max(worst, FeatureDiff(bright.Gray, managedBright.Gray));
        if (Operators.WeakEdge(gapParts, gapPic, 30)[0].Area != 5)
            throw new InvalidOperationException("C# 後備的弱點面積不同");
        if (Operators.DarkPoint(bandParts, bandPic).Gray[2] != 20)
            throw new InvalidOperationException("C# 後備的最暗灰階不同");
    }
    finally
    {
        NativeCore.UseNative = true;
    }
    if (worst > 0)
        throw new InvalidOperationException($"第 71 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 71 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch72()
{
    var bandPixels = new byte[80 * 60];
    for (int row = 10; row <= 19; row++)
    {
        for (int col = 10; col <= 19; col++)
            bandPixels[row * 80 + col] = 40;
        for (int col = 20; col <= 29; col++)
            bandPixels[row * 80 + col] = 180;
    }
    for (int row = 30; row <= 39; row++)
        for (int col = 10; col <= 19; col++)
            bandPixels[row * 80 + col] = 200;
    for (int row = 30; row <= 39; row++)
        for (int col = 40; col <= 59; col++)
            bandPixels[row * 80 + col] = 20;
    for (int row = 30; row <= 31; row++)
        for (int col = 40; col <= 41; col++)
            bandPixels[row * 80 + col] = 255;
    ImageBuffer bandPic = ImageBuffer.Gray(80, 60, bandPixels);
    Region blockA = Operators.Union(Operators.Rectangle(bandPic, 10, 10, 19, 19), Operators.Rectangle(bandPic, 10, 20, 19, 29));
    Region blockB = Operators.Rectangle(bandPic, 30, 10, 39, 19);
    Region blockC = Operators.Rectangle(bandPic, 30, 40, 39, 59);
    Region[] bandParts = { blockA, blockB, blockC };

    Region[] peak = Operators.PeakRegion(bandParts, bandPic);
    if (peak.Length != 3 || peak[0].Area != 100 || peak[2].Area != 4)
        throw new InvalidOperationException("peak_region 不對");
    var peakCenter = Operators.AreaCenterOf(peak[2])[0];
    ExpectGaugeNear("peak_region 列", peakCenter.Row, 30.5, 1e-12);
    ExpectGaugeNear("peak_region 行", peakCenter.Column, 40.5, 1e-12);
    Region[] flat = Operators.SelectUniform(bandParts, bandPic, 0);
    if (flat.Length != 1 || flat[0].Area != 100)
        throw new InvalidOperationException("select_uniform 不對");

    double[] mode = Operators.GrayMode(bandParts, bandPic);
    double[] modeCount = Operators.ModeCount(bandParts, bandPic);
    double[] modeRatio = Operators.ModeRatio(bandParts, bandPic);
    var second = Operators.SecondMode(bandParts, bandPic);
    double[] gap = Operators.ModeGap(bandParts, bandPic);
    if (mode[0] != 40 || mode[1] != 200 || mode[2] != 20)
        throw new InvalidOperationException("gray_mode 不對");
    if (modeCount[0] != 100 || modeCount[1] != 100 || modeCount[2] != 196)
        throw new InvalidOperationException("mode_count 不對");
    ExpectGaugeNear("mode_ratio 半邊", modeRatio[0], 0.5, 1e-12);
    if (modeRatio[1] != 1)
        throw new InvalidOperationException("mode_ratio 全同應是 1");
    ExpectGaugeNear("mode_ratio 小點", modeRatio[2], 0.98, 1e-12);
    if (second.Gray[0] != 180 || second.Gray[1] != 200 || second.Gray[2] != 255)
        throw new InvalidOperationException("second_mode 灰階不對");
    if (second.Count[0] != 100 || second.Count[1] != 0 || second.Count[2] != 4)
        throw new InvalidOperationException("second_mode 個數不對");
    if (gap[0] != 140 || gap[1] != 0 || gap[2] != 235)
        throw new InvalidOperationException("mode_gap 不對");
    Region[] main = Operators.ModeRegion(bandParts, bandPic);
    if (main.Length != 3 || main[0].Area != 100 || main[2].Area != 196)
        throw new InvalidOperationException("mode_region 不對");
    Region[] modeKept = Operators.SelectMode(bandParts, bandPic, 150, 255);
    Region[] modeSwap = Operators.SelectMode(bandParts, bandPic, 255, 150);
    if (modeKept.Length != 1 || modeKept[0].Area != 100 || modeSwap.Length != 1)
        throw new InvalidOperationException("select_mode 不對");
    Region[] mixed = Operators.SelectMixed(bandParts, bandPic, 10);
    if (mixed.Length != 1 || mixed[0].Area != 200)
        throw new InvalidOperationException("select_mixed 不對");

    ImageBuffer flatPic = ImageBuffer.Gray(8, 8, FlatGray(33));
    Region flatBox = Operators.Rectangle(flatPic, 2, 2, 5, 5);
    if (Operators.PeakRegion(flatBox, flatPic)[0].Area != 16 || Operators.SelectUniform(flatBox, flatPic, 0).Length != 1)
        throw new InvalidOperationException("常數物件的峰值與均勻不對");
    if (Operators.GrayMode(flatBox, flatPic)[0] != 33 || Operators.SecondMode(flatBox, flatPic).Count[0] != 0 || Operators.ModeGap(flatBox, flatPic)[0] != 0)
        throw new InvalidOperationException("常數物件的眾數不對");
    if (Operators.SecondMode(flatBox, flatPic).Gray[0] != 33)
        throw new InvalidOperationException("只有一種灰階時 second_mode 應回傳那一個");

    ImageBuffer pixPic = ImageBuffer.Gray(8, 8, PixelGray(3, 3, 200));
    Region pix = Operators.Rectangle(pixPic, 3, 3, 3, 3);
    if (Operators.PeakRegion(pix, pixPic)[0].Area != 1 || Operators.GrayMode(pix, pixPic)[0] != 200)
        throw new InvalidOperationException("單像素峰值或眾數不對");
    if (Operators.SecondMode(pix, pixPic).Gray[0] != 200 || Operators.SecondMode(pix, pixPic).Count[0] != 0)
        throw new InvalidOperationException("單像素 second_mode 不對");

    var tiePixels = new byte[100];
    for (int row = 2; row <= 5; row++)
    {
        for (int col = 2; col <= 5; col++)
            tiePixels[row * 10 + col] = 10;
        for (int col = 6; col <= 9; col++)
            tiePixels[row * 10 + col] = 20;
    }
    ImageBuffer tiePic = ImageBuffer.Gray(10, 10, tiePixels);
    Region tie = Operators.Rectangle(tiePic, 2, 2, 5, 9);
    if (Operators.GrayMode(tie, tiePic)[0] != 10 || Operators.SecondMode(tie, tiePic).Gray[0] != 20 || Operators.ModeGap(tie, tiePic)[0] != 10)
        throw new InvalidOperationException("眾數同分應留較暗的");
    if (Operators.SelectMixed(tie, tiePic, 16).Length != 1 || Operators.SelectMixed(tie, tiePic, 16 + 2e-9).Length != 0)
        throw new InvalidOperationException("select_mixed 1e-9 不對");
    if (Operators.SelectMixed(tie, tiePic, 0).Length != 1)
        throw new InvalidOperationException("select_mixed 0 應全部留下");

    var threePixels = new byte[36];
    for (int col = 0; col <= 1; col++)
    {
        threePixels[0 * 6 + col] = 30;
        threePixels[1 * 6 + col] = 30;
        threePixels[0 * 6 + col + 2] = 10;
        threePixels[1 * 6 + col + 2] = 10;
        threePixels[0 * 6 + col + 4] = 20;
        threePixels[1 * 6 + col + 4] = 20;
    }
    ImageBuffer threePic = ImageBuffer.Gray(6, 6, threePixels);
    Region three = Operators.Rectangle(threePic, 0, 0, 1, 5);
    if (Operators.GrayMode(three, threePic)[0] != 10 || Operators.SecondMode(three, threePic).Gray[0] != 20)
        throw new InvalidOperationException("三種同分應留較暗再其次");

    var spanPixels = new byte[64];
    for (int row = 2; row <= 5; row++)
        for (int col = 2; col <= 5; col++)
            spanPixels[row * 8 + col] = 40;
    spanPixels[2 * 8 + 2] = 50;
    ImageBuffer spanPic = ImageBuffer.Gray(8, 8, spanPixels);
    Region spanBox = Operators.Rectangle(spanPic, 2, 2, 5, 5);
    if (Operators.SelectUniform(spanBox, spanPic, 10).Length != 1 || Operators.SelectUniform(spanBox, spanPic, 9).Length != 0)
        throw new InvalidOperationException("select_uniform 跨距不對");
    if (Operators.SelectUniform(spanBox, spanPic, 10 + 1e-9).Length != 1)
        throw new InvalidOperationException("select_uniform 應含 1e-9");

    ExpectGaugeThrow(() => Operators.PeakRegion(Array.Empty<Region>(), bandPic), "空");
    ExpectGaugeThrow(() => Operators.SelectUniform(Array.Empty<Region>(), bandPic, -1), "空");
    ExpectGaugeThrow(() => Operators.SelectMixed(Array.Empty<Region>(), bandPic, -1), "空");
    ExpectGaugeThrow(() => Operators.SelectUniform(bandParts, bandPic, -1), "MaxSpan");
    ExpectGaugeThrow(() => Operators.SelectMixed(bandParts, bandPic, -1), "MinCount");
    ExpectGaugeThrow(() => Operators.GrayMode(blockA, ImageBuffer.Gray(20, 10, new byte[200])), "尺寸");
    ExpectGaugeThrow(() => Operators.PeakRegion(new Region(80, 60, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()), bandPic), "空");

    double[] nativeMode = mode;
    double[] nativeCount = modeCount;
    double[] nativeRatio = modeRatio;
    double worst = 0;
    NativeCore.UseNative = false;
    try
    {
        worst = Math.Max(worst, FeatureDiff(nativeMode, Operators.GrayMode(bandParts, bandPic)));
        worst = Math.Max(worst, FeatureDiff(nativeCount, Operators.ModeCount(bandParts, bandPic)));
        worst = Math.Max(worst, FeatureDiff(nativeRatio, Operators.ModeRatio(bandParts, bandPic)));
        var managedSecond = Operators.SecondMode(bandParts, bandPic);
        worst = Math.Max(worst, FeatureDiff(second.Gray, managedSecond.Gray));
        worst = Math.Max(worst, FeatureDiff(second.Count, managedSecond.Count));
        worst = Math.Max(worst, FeatureDiff(gap, Operators.ModeGap(bandParts, bandPic)));
        if (Operators.PeakRegion(bandParts, bandPic)[2].Area != 4)
            throw new InvalidOperationException("C# 後備的峰值面積不同");
        if (Operators.ModeRegion(bandParts, bandPic)[0].Area != 100)
            throw new InvalidOperationException("C# 後備的眾數面積不同");
        if (Operators.SelectUniform(bandParts, bandPic, 0).Length != 1)
            throw new InvalidOperationException("C# 後備的均勻篩選不同");
    }
    finally
    {
        NativeCore.UseNative = true;
    }
    if (worst > 0)
        throw new InvalidOperationException($"第 72 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 72 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch73()
{
    var wide = new Region(80, 60, Enumerable.Range(10, 5).ToArray(), Enumerable.Repeat(10, 5).ToArray(), Enumerable.Repeat(20, 5).ToArray());
    var tall = new Region(80, 60, Enumerable.Range(10, 20).ToArray(), Enumerable.Repeat(50, 20).ToArray(), Enumerable.Repeat(5, 20).ToArray());
    var box = new Region(80, 60, Enumerable.Range(40, 10).ToArray(), Enumerable.Repeat(10, 10).ToArray(), Enumerable.Repeat(10, 10).ToArray());
    var tilt = new Region(
        80, 60,
        new[] { 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39 },
        new[] { 51, 50, 50, 49, 49, 48, 48, 49, 51, 53, 55, 56, 58, 60, 62, 63, 65, 67, 69 },
        new[] { 1, 4, 6, 9, 10, 13, 15, 16, 15, 15, 15, 16, 15, 13, 10, 9, 6, 4, 1 });
    Region[] parts = { wide, tall, box, tilt };

    double[] phi = Operators.MajorPhi(parts);
    ExpectGaugeNear("橫條長軸角", phi[0], 0, 1e-12);
    ExpectGaugeNear("直條長軸角", phi[1], Math.PI / 2, 1e-12);
    ExpectGaugeNear("方塊長軸角", phi[2], 0, 1e-12);
    ExpectGaugeNear("斜條長軸角", phi[3], 0.517887199575716, 1e-12);
    double[] major = Operators.MajorLength(parts);
    ExpectGaugeNear("橫條長", major[0], 20, 1e-12);
    ExpectGaugeNear("直條長", major[1], 20, 1e-12);
    ExpectGaugeNear("方塊長", major[2], 10, 1e-12);
    ExpectGaugeNear("斜條長", major[3], 26.298069033812887, 1e-9);
    double[] minor = Operators.MinorLength(parts);
    ExpectGaugeNear("橫條厚", minor[0], 5, 1e-12);
    ExpectGaugeNear("斜條厚", minor[3], 8.456131597523353, 1e-9);
    double[] ratio = Operators.MajorRatio(parts);
    ExpectGaugeNear("橫條倍數", ratio[0], 4, 1e-12);
    ExpectGaugeNear("方塊倍數", ratio[2], 1, 1e-12);
    ExpectGaugeNear("斜條倍數", ratio[3], 3.109940843578536, 1e-9);
    var ends = Operators.AxisEnds(parts);
    if (ends.Row1[0] != 12 || ends.Column1[0] != 10 || ends.Row2[0] != 12 || ends.Column2[0] != 29)
        throw new InvalidOperationException("橫條端點不對");
    if (ends.Row1[1] != 10 || ends.Column1[1] != 52 || ends.Row2[1] != 29 || ends.Column2[1] != 52)
        throw new InvalidOperationException("直條端點不對");
    if (ends.Row1[3] != 22 || ends.Column1[3] != 50 || ends.Row2[3] != 38 || ends.Column2[3] != 70)
        throw new InvalidOperationException("斜條端點不對");
    Region[] spine = Operators.AxisRegion(parts);
    if (spine[0].Area != 20)
        throw new InvalidOperationException("橫條長軸面積不對");
    var spineCenter = Operators.AreaCenterOf(spine[0])[0];
    ExpectGaugeNear("橫條長軸列", spineCenter.Row, 12, 1e-12);
    ExpectGaugeNear("橫條長軸行", spineCenter.Column, 19.5, 1e-12);
    if (Operators.SelectAxis(parts, "horizontal", 15).Length != 2)
        throw new InvalidOperationException("select_axis horizontal 不對");
    if (Operators.SelectAxis(parts, "HORIZONTAL", 15).Length != 2)
        throw new InvalidOperationException("select_axis 大小寫不對");
    Region[] upright = Operators.SelectAxis(parts, "vertical", 15);
    if (upright.Length != 1 || upright[0].Area != 100)
        throw new InvalidOperationException("select_axis vertical 不對");
    Region[] slant = Operators.SelectAxis(parts, "diagonal", 15);
    if (slant.Length != 1 || slant[0].Area != 193)
        throw new InvalidOperationException("select_axis diagonal 不對");
    if (Operators.SelectAxis(parts, "horizontal", 30).Length != 3)
        throw new InvalidOperationException("select_axis 30 度不對");
    if (Operators.SelectAxis(parts, "horizontal", 0).Length != 2)
        throw new InvalidOperationException("select_axis 0 度不對");
    Region[] keptLong = Operators.SelectLong(parts, 2);
    if (keptLong.Length != 3 || keptLong[2].Area != 193)
        throw new InvalidOperationException("select_long 不對");
    if (Operators.SelectLong(parts, 4).Length != 2 || Operators.SelectLong(parts, 4 + 1e-9).Length != 2)
        throw new InvalidOperationException("select_long 應含 1e-9");
    if (Operators.SelectLong(parts, 4 + 2e-9).Length != 0)
        throw new InvalidOperationException("select_long 超過 1e-9 應去掉");
    if (Operators.SelectLong(parts, 0).Length != 4)
        throw new InvalidOperationException("select_long 0 應全部留下");

    var pixel = new Region(8, 8, new[] { 3 }, new[] { 3 }, new[] { 1 });
    ExpectGaugeNear("單像素角", Operators.MajorPhi(pixel)[0], 0, 1e-12);
    ExpectGaugeNear("單像素長", Operators.MajorLength(pixel)[0], 1, 1e-12);
    ExpectGaugeNear("單像素厚", Operators.MinorLength(pixel)[0], 1, 1e-12);
    ExpectGaugeNear("單像素倍數", Operators.MajorRatio(pixel)[0], 1, 1e-12);
    var pixelEnds = Operators.AxisEnds(pixel);
    if (pixelEnds.Row1[0] != 3 || pixelEnds.Column1[0] != 3 || pixelEnds.Row2[0] != 3 || pixelEnds.Column2[0] != 3)
        throw new InvalidOperationException("單像素端點不對");
    if (Operators.AxisRegion(pixel)[0].Area != 1)
        throw new InvalidOperationException("單像素長軸應留下自己");

    var square = new Region(20, 20, Enumerable.Range(4, 10).ToArray(), Enumerable.Repeat(4, 10).ToArray(), Enumerable.Repeat(10, 10).ToArray());
    ExpectGaugeNear("正方形角", Operators.MajorPhi(square)[0], 0, 1e-12);
    ExpectGaugeNear("正方形長", Operators.MajorLength(square)[0], 10, 1e-12);
    ExpectGaugeNear("正方形厚", Operators.MinorLength(square)[0], 10, 1e-12);
    var squareEnds = Operators.AxisEnds(square);
    if (squareEnds.Row1[0] != 8 || squareEnds.Column1[0] != 4 || squareEnds.Row2[0] != 8 || squareEnds.Column2[0] != 13)
        throw new InvalidOperationException("正方形端點不對");
    if (Operators.AxisRegion(square)[0].Area != 20)
        throw new InvalidOperationException("正方形長軸應留下中間兩列");

    var line = new Region(12, 8, new[] { 2 }, new[] { 1 }, new[] { 10 });
    ExpectGaugeNear("橫線長", Operators.MajorLength(line)[0], 10, 1e-12);
    ExpectGaugeNear("橫線厚", Operators.MinorLength(line)[0], 1, 1e-12);
    ExpectGaugeNear("橫線倍數", Operators.MajorRatio(line)[0], 10, 1e-12);
    var lineEnds = Operators.AxisEnds(line);
    if (lineEnds.Row1[0] != 2 || lineEnds.Column1[0] != 1 || lineEnds.Row2[0] != 2 || lineEnds.Column2[0] != 10)
        throw new InvalidOperationException("橫線端點不對");

    var block = new Region(8, 8, new[] { 1, 2 }, new[] { 1, 1 }, new[] { 2, 2 });
    var central = Operators.MomentsRegionCentral(block);
    ExpectGaugeNear("2×2 Mu20", central.Mu20[0], 1, 1e-12);
    ExpectGaugeNear("2×2 Mu02", central.Mu02[0], 1, 1e-12);
    ExpectGaugeNear("2×2 Mu11", central.Mu11[0], 0, 1e-12);
    var invar = Operators.MomentsRegion2ndInvar(block);
    ExpectGaugeNear("2×2 I1", invar.I1[0], 2, 1e-12);
    ExpectGaugeNear("2×2 I2", invar.I2[0], 0, 1e-12);
    var pixelCentral = Operators.MomentsRegionCentral(pixel);
    if (pixelCentral.Mu20[0] != 0 || pixelCentral.Mu02[0] != 0 || pixelCentral.Mu11[0] != 0)
        throw new InvalidOperationException("單像素中央矩應是 0");
    var pixelInvar = Operators.MomentsRegion2ndInvar(pixel);
    if (pixelInvar.I1[0] != 0 || pixelInvar.I2[0] != 0)
        throw new InvalidOperationException("單像素不變矩應是 0");
    var empty = new Region(8, 8, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    var skipped = Operators.MomentsRegionCentral(new[] { empty, pixel });
    if (skipped.Mu20.Length != 1 || skipped.Mu20[0] != 0)
        throw new InvalidOperationException("空物件的中央矩應略過");
    var keptEmpty = Operators.MomentsRegion2ndInvar(new[] { empty, pixel });
    if (keptEmpty.I1.Length != 2 || keptEmpty.I1[0] != 0 || keptEmpty.I2[0] != 0)
        throw new InvalidOperationException("空物件的不變矩應是 0");
    if (Operators.MomentsRegionCentral(Array.Empty<Region>()).Mu20.Length != 0)
        throw new InvalidOperationException("沒有物件時中央矩應是空的");
    if (Operators.MomentsRegion2ndInvar(Array.Empty<Region>()).I1.Length != 0)
        throw new InvalidOperationException("沒有物件時不變矩應是空的");
    if (Operators.MomentsRegionCentral(empty).Mu20.Length != 0)
        throw new InvalidOperationException("只有空物件時中央矩應是空的");
    if (Operators.MomentsRegion2ndInvar(empty).I1[0] != 0)
        throw new InvalidOperationException("只有空物件時不變矩應是 0");

    ExpectGaugeThrow(() => Operators.MajorPhi(Array.Empty<Region>()), "區域是空的");
    ExpectGaugeThrow(() => Operators.AxisEnds(empty), "空");
    ExpectGaugeThrow(() => Operators.SelectAxis(Array.Empty<Region>(), "nope", 15), "Direction");
    ExpectGaugeThrow(() => Operators.SelectAxis(Array.Empty<Region>(), "horizontal", -1), "Tolerance");
    ExpectGaugeThrow(() => Operators.SelectLong(Array.Empty<Region>(), -1), "MinRatio");
    ExpectGaugeThrow(() => Operators.SelectAxis(parts, "nope", 15), "Direction");
    ExpectGaugeThrow(() => Operators.SelectAxis(parts, "horizontal", -1), "Tolerance");
    ExpectGaugeThrow(() => Operators.SelectLong(parts, -1), "MinRatio");

    double[] nativePhi = phi;
    double[] nativeMajor = major;
    double[] nativeMinor = minor;
    double[] nativeRatio = ratio;
    var nativeEnds = ends;
    var nativeCentral = central;
    var nativeInvar = invar;
    double worst = 0;
    NativeCore.UseNative = false;
    try
    {
        worst = Math.Max(worst, FeatureDiff(nativePhi, Operators.MajorPhi(parts)));
        worst = Math.Max(worst, FeatureDiff(nativeMajor, Operators.MajorLength(parts)));
        worst = Math.Max(worst, FeatureDiff(nativeMinor, Operators.MinorLength(parts)));
        worst = Math.Max(worst, FeatureDiff(nativeRatio, Operators.MajorRatio(parts)));
        var managedEnds = Operators.AxisEnds(parts);
        worst = Math.Max(worst, FeatureDiff(nativeEnds.Row1, managedEnds.Row1));
        worst = Math.Max(worst, FeatureDiff(nativeEnds.Column1, managedEnds.Column1));
        worst = Math.Max(worst, FeatureDiff(nativeEnds.Row2, managedEnds.Row2));
        worst = Math.Max(worst, FeatureDiff(nativeEnds.Column2, managedEnds.Column2));
        if (Operators.AxisRegion(parts)[0].Area != 20)
            throw new InvalidOperationException("C# 後備的長軸面積不同");
        if (Operators.SelectAxis(parts, "horizontal", 15).Length != 2)
            throw new InvalidOperationException("C# 後備的方向篩選不同");
        if (Operators.SelectLong(parts, 2).Length != 3)
            throw new InvalidOperationException("C# 後備的細長篩選不同");
        var managedCentral = Operators.MomentsRegionCentral(block);
        worst = Math.Max(worst, FeatureDiff(nativeCentral.Mu20, managedCentral.Mu20));
        worst = Math.Max(worst, FeatureDiff(nativeCentral.Mu02, managedCentral.Mu02));
        worst = Math.Max(worst, FeatureDiff(nativeCentral.Mu11, managedCentral.Mu11));
        var managedInvar = Operators.MomentsRegion2ndInvar(block);
        worst = Math.Max(worst, FeatureDiff(nativeInvar.I1, managedInvar.I1));
        worst = Math.Max(worst, FeatureDiff(nativeInvar.I2, managedInvar.I2));
        ExpectGaugeNear("C# 後備斜條角", Operators.MajorPhi(tilt)[0], 0.517887199575716, 1e-12);
    }
    finally
    {
        NativeCore.UseNative = true;
    }
    if (worst > 0)
        throw new InvalidOperationException($"第 73 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 73 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch74()
{
    var pixels = new byte[32 * 24];
    for (int row = 0; row < 24; row++)
    {
        for (int col = 0; col < 32; col++)
            pixels[row * 32 + col] = (byte)(col < 16 ? 20 : 220);
    }
    var image = ImageBuffer.Gray(32, 24, pixels);
    ImageBuffer absAmp = Operators.SobelAmp(image, "sum_abs", 3);
    ImageBuffer sqrtAmp = Operators.SobelAmp(image, "SUM_SQRT", 3);
    ImageBuffer oddAbs = Operators.SobelAmp(image, "x", 5);
    if (absAmp.Pixels[12 * 32 + 16] < 200)
        throw new InvalidOperationException("sum_abs 在階梯邊緣應接近飽和");
    if (sqrtAmp.Pixels[12 * 32 + 2] != 0 || oddAbs.Pixels[2 * 32 + 2] != 0)
        throw new InvalidOperationException("平坦區的 Sobel 振幅應是 0");
    ExpectGaugeThrow(() => Operators.SobelAmp(image, "sum_abs", 4), "Size 必須是正奇數");
    ExpectGaugeThrow(() => Operators.SobelAmp(image, "sum_abs", 0), "Size 必須是正奇數");
    ExpectGaugeThrow(() => Operators.SobelAmp(image, "sum_abs", 33), "The kernel size must be odd and not larger than 31");

    var box = new Region(40, 40, Enumerable.Range(10, 20).ToArray(), Enumerable.Repeat(10, 20).ToArray(), Enumerable.Repeat(20, 20).ToArray());
    EdgePoint[][] border = Operators.GenContourRegionXld(box, "border");
    EdgePoint[][] holes = Operators.GenContourRegionXld(box, "BORDER_HOLES");
    EdgePoint[][] center = Operators.GenContourRegionXld(box, "center");
    if (border.Length != 1 || border[0].Length != 76 || border[0][0].Row != 10 || border[0][0].Column != 10)
        throw new InvalidOperationException("border 外輪廓不對");
    if (border[0][0].Row == border[0][^1].Row && border[0][0].Column == border[0][^1].Column)
        throw new InvalidOperationException("border 不應把起點再寫一次");
    if (holes.Length != 1)
        throw new InvalidOperationException("沒有孔的方塊 border_holes 應只有外輪廓");
    double centerMinRow = center[0].Min(point => point.Row);
    double centerMaxRow = center[0].Max(point => point.Row);
    double centerMinCol = center[0].Min(point => point.Column);
    double centerMaxCol = center[0].Max(point => point.Column);
    ExpectGaugeNear("center 最小列", centerMinRow, 9.5, 1e-12);
    ExpectGaugeNear("center 最大列", centerMaxRow, 29.5, 1e-12);
    ExpectGaugeNear("center 最小行", centerMinCol, 9.5, 1e-12);
    ExpectGaugeNear("center 最大行", centerMaxCol, 29.5, 1e-12);
    if (center[0][0].Row != center[0][^1].Row || center[0][0].Column != center[0][^1].Column)
        throw new InvalidOperationException("center 應閉合");

    var frameRows = new List<int>();
    var frameCols = new List<int>();
    var frameLens = new List<int>();
    for (int row = 10; row <= 29; row++)
    {
        if (row < 15 || row > 24)
        {
            frameRows.Add(row);
            frameCols.Add(10);
            frameLens.Add(20);
        }
        else
        {
            frameRows.Add(row);
            frameCols.Add(10);
            frameLens.Add(5);
            frameRows.Add(row);
            frameCols.Add(25);
            frameLens.Add(5);
        }
    }
    var frame = new Region(40, 40, frameRows.ToArray(), frameCols.ToArray(), frameLens.ToArray());
    if (Operators.GenContourRegionXld(frame, "border").Length != 1)
        throw new InvalidOperationException("border 不應畫孔");
    if (Operators.GenContourRegionXld(frame, "border_holes").Length != 2)
        throw new InvalidOperationException("border_holes 應畫外框和孔");
    EdgePoint[][] frameCenter = Operators.GenContourRegionXld(frame, "center");
    if (frameCenter.Length != 1)
        throw new InvalidOperationException("center 不應畫孔");
    ExpectGaugeNear("有孔 center 最小行", frameCenter[0].Min(point => point.Column), 9.5, 1e-12);
    ExpectGaugeNear("有孔 center 最大行", frameCenter[0].Max(point => point.Column), 29.5, 1e-12);

    var empty = new Region(8, 8, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    if (Operators.GenContourRegionXld(empty, "border").Length != 0 || Operators.GenContourRegionXld(empty, "center").Length != 0)
        throw new InvalidOperationException("空區域不應產生輪廓");
    var pixel = new Region(8, 8, new[] { 3 }, new[] { 3 }, new[] { 1 });
    if (Operators.GenContourRegionXld(pixel, "border").Length != 0 || Operators.GenContourRegionXld(pixel, "border_holes").Length != 0)
        throw new InvalidOperationException("單像素 border 不應產生輪廓");
    EdgePoint[][] pixelCenter = Operators.GenContourRegionXld(pixel, "center");
    if (pixelCenter.Length != 1 || pixelCenter[0].Length < 5)
        throw new InvalidOperationException("單像素 center 應留下閉合圈");
    ExpectGaugeThrow(() => Operators.GenContourRegionXld(box, "outer"), "Mode 只能是 border、border_holes 或 center");

    EdgePoint[][] polygon = Operators.GenContourPolygonXld(new[] { 10.0, 10, 40 }, new[] { 10.0, 40, 40 });
    if (polygon.Length != 1 || polygon[0].Length != 3 || polygon[0][1].Column != 40)
        throw new InvalidOperationException("多邊形輪廓點不對");
    EdgePoint[][] repeated = Operators.GenContourPolygonXld(new[] { 12.0 }, new[] { 1.0, 2, 3 });
    if (repeated[0].Length != 3 || repeated[0][2].Row != 12)
        throw new InvalidOperationException("長度 1 的列座標應重複");
    ExpectGaugeThrow(() => Operators.GenContourPolygonXld(new[] { 1.0 }, new[] { 2.0 }), "至少要兩個點");
    ExpectGaugeThrow(() => Operators.GenContourPolygonXld(new[] { 1.0, 2 }, new[] { 3.0, 4, 5 }), "Row 與 Column 的長度不同");

    var read = Operators.GetContourXld(polygon);
    if (read.Row.Length != 3 || read.Row[0] != 10 || read.Col[1] != 40)
        throw new InvalidOperationException("get_contour_xld 座標不對");
    ExpectGaugeThrow(() => Operators.GetContourXld(Array.Empty<EdgePoint[]>()), "目前有 0 條");
    ExpectGaugeThrow(() => Operators.GetContourXld(new[] { polygon[0], polygon[0] }), "目前有 2 條");

    var diagonal = Operators.GenContourPolygonXld(new[] { 0.0, 20 }, new[] { 0.0, 20 });
    ContourLineFit line = Operators.FitLineContourXld(diagonal);
    var ends = new HashSet<(double, double)>
    {
        (Math.Round(line.RowBegin[0], 1), Math.Round(line.ColBegin[0], 1)),
        (Math.Round(line.RowEnd[0], 1), Math.Round(line.ColEnd[0], 1))
    };
    if (!ends.SetEquals(new[] { (0.0, 0.0), (20.0, 20.0) }))
        throw new InvalidOperationException("直線擬合端點不對");
    ExpectGaugeThrow(() => Operators.FitLineContourXld(new[] { new[] { new EdgePoint(1, 1) } }), "沒有可以擬合直線的輪廓");

    var arc = Operators.GenContourPolygonXld(new[] { 60.0, 100, 140, 100 }, new[] { 100.0, 140, 100, 60 });
    ContourCircleFit circle = Operators.FitCircleContourXld(arc);
    ExpectGaugeNear("圓心列", circle.Row[0], 100, 1);
    ExpectGaugeNear("圓心行", circle.Column[0], 100, 1);
    ExpectGaugeNear("圓半徑", circle.Radius[0], 40, 1);
    if (circle.Circles[0].Length != 73)
        throw new InvalidOperationException("圓應取樣 73 點");
    ExpectGaugeThrow(() => Operators.FitCircleContourXld(diagonal), "沒有可以擬合圓的輪廓");

    var ellipsePts = new EdgePoint[36];
    for (int i = 0; i < 36; i++)
    {
        double angle = 2.0 * Math.PI * i / 36.0;
        ellipsePts[i] = new EdgePoint(80 + 18 * Math.Sin(angle), 90 + 40 * Math.Cos(angle));
    }
    ContourEllipseFit ellipse = Operators.FitEllipseContourXld(new[] { ellipsePts });
    ExpectGaugeNear("橢圓列", ellipse.Row[0], 80, 0.05);
    ExpectGaugeNear("橢圓行", ellipse.Column[0], 90, 0.05);
    ExpectGaugeNear("橢圓長軸", ellipse.Radius1[0], 40, 0.2);
    ExpectGaugeNear("橢圓短軸", ellipse.Radius2[0], 18, 0.2);
    if (ellipse.Ellipses[0].Length != 73)
        throw new InvalidOperationException("橢圓應取樣 73 點");
    ExpectGaugeThrow(() => Operators.FitEllipseContourXld(diagonal), "沒有可以擬合橢圓的輪廓");

    var rectPts = Operators.GenContourPolygonXld(new[] { 10.0, 10, 40, 40, 10 }, new[] { 10.0, 40, 40, 10, 10 });
    ContourRectangleFit rectangle = Operators.FitRectangle2ContourXld(rectPts);
    ExpectGaugeNear("矩形列", rectangle.Row[0], 25, 1e-4);
    ExpectGaugeNear("矩形行", rectangle.Column[0], 25, 1e-4);
    ExpectGaugeNear("矩形半長", rectangle.Length1[0], 15, 1e-4);
    ExpectGaugeNear("矩形半寬", rectangle.Length2[0], 15, 1e-4);
    if (rectangle.Rectangles[0].Length != 5)
        throw new InvalidOperationException("矩形應取樣 5 點");
    ExpectGaugeThrow(() => Operators.FitRectangle2ContourXld(new[] { new[] { new EdgePoint(1, 1), new EdgePoint(2, 2) } }), "沒有可以擬合矩形的輪廓");

    var gap = new[]
    {
        new[] { new EdgePoint(0, 0), new EdgePoint(0, 10) },
        new[] { new EdgePoint(0, 14), new EdgePoint(0, 24) }
    };
    EdgePoint[][] joined = Operators.UnionAdjacentContoursXld(gap, 8, 0.5);
    if (joined.Length != 1 || Math.Abs(joined[0][0].Column - 0) > 0.1 || Math.Abs(joined[0][^1].Column - 24) > 0.1)
        throw new InvalidOperationException("靠近的斷線應接成一條");
    var bent = new[]
    {
        new[] { new EdgePoint(0, 0), new EdgePoint(0, 10) },
        new[] { new EdgePoint(0, 12), new EdgePoint(10, 12) }
    };
    if (Operators.UnionCollinearContoursXld(bent, 8, 0.3).Length != 2)
        throw new InvalidOperationException("轉折的斷線不應共線合併");
    EdgePoint[][] closedKeep = Operators.UnionAdjacentContoursXld(rectPts, 10, 0.5);
    if (closedKeep.Length != 1 || closedKeep[0].Length != rectPts[0].Length)
        throw new InvalidOperationException("閉合輪廓應原樣留下");
    var reversed = new[]
    {
        new[] { new EdgePoint(0, 10), new EdgePoint(0, 0) },
        new[] { new EdgePoint(0, 14), new EdgePoint(0, 24) }
    };
    EdgePoint[][] flipped = Operators.UnionAdjacentContoursXld(reversed, 8, 0.5);
    if (flipped.Length != 1)
        throw new InvalidOperationException("方向相反的斷線也應能接上");
    if (Operators.UnionAdjacentContoursXld(Array.Empty<EdgePoint[]>(), 10, 0.5).Length != 0)
        throw new InvalidOperationException("空輸入合併後應是空的");
    if (Operators.UnionCollinearContoursXld(Array.Empty<EdgePoint[]>(), 30, 0.26).Length != 0)
        throw new InvalidOperationException("空輸入共線合併後應是空的");

    double worst = 0;
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    try
    {
        worst = Math.Max(worst, PixelDiff(absAmp, Operators.SobelAmp(image, "sum_abs", 3)));
        worst = Math.Max(worst, PixelDiff(sqrtAmp, Operators.SobelAmp(image, "sum_sqrt", 3)));
        worst = Math.Max(worst, PixelDiff(oddAbs, Operators.SobelAmp(image, "sum_abs", 5)));
        NativeCore.UseNative = true;
        ImageBuffer size1Native = Operators.SobelAmp(image, "sum_abs", 1);
        ImageBuffer size13Native = Operators.SobelAmp(image, "sum_sqrt", 13);
        NativeCore.UseNative = false;
        worst = Math.Max(worst, PixelDiff(size1Native, Operators.SobelAmp(image, "sum_abs", 1)));
        worst = Math.Max(worst, PixelDiff(size13Native, Operators.SobelAmp(image, "sum_sqrt", 13)));
        worst = Math.Max(worst, ContourDiff(border, Operators.GenContourRegionXld(box, "border")));
        worst = Math.Max(worst, ContourDiff(holes, Operators.GenContourRegionXld(box, "border_holes")));
        worst = Math.Max(worst, ContourDiff(center, Operators.GenContourRegionXld(box, "center")));
        NativeCore.UseNative = true;
        EdgePoint[][] nativeHoles = Operators.GenContourRegionXld(frame, "border_holes");
        EdgePoint[][] nativePixel = Operators.GenContourRegionXld(pixel, "center");
        NativeCore.UseNative = false;
        worst = Math.Max(worst, ContourDiff(nativeHoles, Operators.GenContourRegionXld(frame, "border_holes")));
        worst = Math.Max(worst, ContourDiff(nativePixel, Operators.GenContourRegionXld(pixel, "center")));
        ContourEllipseFit managedEllipse = Operators.FitEllipseContourXld(new[] { ellipsePts });
        worst = Math.Max(worst, ProfileDiff(ellipse.Row[0], managedEllipse.Row[0]));
        worst = Math.Max(worst, ProfileDiff(ellipse.Column[0], managedEllipse.Column[0]));
        worst = Math.Max(worst, ProfileDiff(ellipse.Phi[0], managedEllipse.Phi[0]));
        worst = Math.Max(worst, ProfileDiff(ellipse.Radius1[0], managedEllipse.Radius1[0]));
        worst = Math.Max(worst, ProfileDiff(ellipse.Radius2[0], managedEllipse.Radius2[0]));
        var outlier = ellipsePts.Concat(new[] { new EdgePoint(80, 160) }).ToArray();
        NativeCore.UseNative = true;
        ContourEllipseFit nativeOutlier = Operators.FitEllipseContourXld(new[] { outlier });
        ContourRectangleFit nativeRect = Operators.FitRectangle2ContourXld(rectPts);
        EdgePoint[][] nativeJoin = Operators.UnionAdjacentContoursXld(gap, 8, 0.5);
        EdgePoint[][] nativeBent = Operators.UnionCollinearContoursXld(bent, 8, 0.3);
        NativeCore.UseNative = false;
        ContourEllipseFit managedOutlier = Operators.FitEllipseContourXld(new[] { outlier });
        worst = Math.Max(worst, ProfileDiff(nativeOutlier.Row[0], managedOutlier.Row[0]));
        worst = Math.Max(worst, ProfileDiff(nativeOutlier.Column[0], managedOutlier.Column[0]));
        worst = Math.Max(worst, ProfileDiff(nativeOutlier.Phi[0], managedOutlier.Phi[0]));
        worst = Math.Max(worst, ProfileDiff(nativeOutlier.Radius1[0], managedOutlier.Radius1[0]));
        worst = Math.Max(worst, ProfileDiff(nativeOutlier.Radius2[0], managedOutlier.Radius2[0]));
        ContourRectangleFit managedRect = Operators.FitRectangle2ContourXld(rectPts);
        worst = Math.Max(worst, ProfileDiff(nativeRect.Row[0], managedRect.Row[0]));
        worst = Math.Max(worst, ProfileDiff(nativeRect.Column[0], managedRect.Column[0]));
        worst = Math.Max(worst, ProfileDiff(nativeRect.Phi[0], managedRect.Phi[0]));
        worst = Math.Max(worst, ProfileDiff(nativeRect.Length1[0], managedRect.Length1[0]));
        worst = Math.Max(worst, ProfileDiff(nativeRect.Length2[0], managedRect.Length2[0]));
        worst = Math.Max(worst, ContourDiff(nativeJoin, Operators.UnionAdjacentContoursXld(gap, 8, 0.5)));
        worst = Math.Max(worst, ContourDiff(nativeBent, Operators.UnionCollinearContoursXld(bent, 8, 0.3)));
        worst = Math.Max(worst, ContourDiff(flipped, Operators.UnionAdjacentContoursXld(reversed, 8, 0.5)));
    }
    finally
    {
        NativeCore.UseNative = previous;
    }
    if (worst > 0)
        throw new InvalidOperationException($"第 74 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 74 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch75()
{
    var box = new[]
    {
        new[]
        {
            new EdgePoint(10, 10), new EdgePoint(10, 40), new EdgePoint(40, 40), new EdgePoint(40, 10), new EdgePoint(10, 10)
        }
    };
    var diag = new[] { new[] { new EdgePoint(0, 0), new EdgePoint(20, 20) } };
    EdgePoint[][] sides = Operators.SegmentContoursXld(box, "lines", 1);
    if (sides.Length != 4 || sides[0].Length != 2)
        throw new InvalidOperationException("方框 lines 應切成 4 段");
    EdgePoint[][] corners = Operators.SegmentContoursXld(box, "ANGLE", 0.5);
    if (corners.Length != 4)
        throw new InvalidOperationException("方框 angle 應切成 4 段");
    ExpectGaugeThrow(() => Operators.SegmentContoursXld(box, "circles", 1), "Mode 只能是 lines 或 angle");
    EdgePoint[][] kept = Operators.SelectContoursXld(sides, "contour_length", 20, 40);
    if (kept.Length != 4)
        throw new InvalidOperationException("長度 30 的邊應全部留下");
    EdgePoint[][] smooth = Operators.SmoothContoursXld(box, 5);
    if (smooth.Length != 1 || smooth[0].Length != box[0].Length)
        throw new InvalidOperationException("平滑後應維持閉合點數");
    EdgePoint[][] closed = Operators.CloseContoursXld(diag);
    if (closed[0].Length != 3 || closed[0][0].Row != closed[0][^1].Row || closed[0][0].Column != closed[0][^1].Column)
        throw new InvalidOperationException("對角線閉合後應回到起點");
    EdgePoint[][] again = Operators.CloseContoursXld(box);
    if (again[0].Length != box[0].Length)
        throw new InvalidOperationException("已閉合輪廓不應再加點");
    var mixed = new[]
    {
        new[] { new EdgePoint(30, 5), new EdgePoint(30, 8) },
        new[] { new EdgePoint(10, 20), new EdgePoint(12, 22) },
        new[] { new EdgePoint(10, 4), new EdgePoint(11, 6) }
    };
    EdgePoint[][] sorted = Operators.SortContoursXld(mixed, "character", "true", "row");
    if (sorted[0][0].Row != 10 || sorted[0][0].Column != 4 || sorted[2][0].Row != 30)
        throw new InvalidOperationException("character 應先列後行");
    EdgePoint[][] sortedDesc = Operators.SortContoursXld(mixed, "upper_left", "false", "column");
    if (sortedDesc[0][0].Column != 20)
        throw new InvalidOperationException("column 由大到小應先留下較右的輪廓");
    Region[] filled = Operators.GenRegionContourXld(box, "filled");
    Region[] margin = Operators.GenRegionContourXld(box, "margin");
    if (filled.Length != 1 || margin.Length != 1)
        throw new InvalidOperationException("方框應轉成一個區域");
    if (Operators.AreaCenterOf(filled)[0].Area <= Operators.AreaCenterOf(margin)[0].Area)
        throw new InvalidOperationException("filled 面積應大於 margin");
    ExpectGaugeThrow(() => Operators.GenRegionContourXld(box, "both"), "Mode 只能是 filled 或 margin");
    double[] length = Operators.LengthXld(diag);
    ExpectGaugeNear("對角線長度", length[0], 20 * Math.Sqrt(2), 1e-12);
    ContourAreaCenter center = Operators.AreaCenterXld(box);
    ExpectGaugeNear("方框面積", center.Area[0], 900, 1e-9);
    ExpectGaugeNear("方框中心列", center.Row[0], 25, 1e-9);
    ExpectGaugeNear("方框中心行", center.Column[0], 25, 1e-9);
    EdgePoint[][] cross = Operators.GenCrossContourXld(new[] { 10.0 }, new[] { 20.0 }, 16, 0);
    if (cross.Length != 2 || cross[0][0].Column != 12 || cross[0][1].Column != 28 || cross[1][0].Row != 2 || cross[1][1].Row != 18)
        throw new InvalidOperationException("十字端點不對");
    var pixels = new byte[32 * 24];
    for (int row = 0; row < 24; row++)
    {
        for (int col = 0; col < 32; col++)
            pixels[row * 32 + col] = (byte)(col < 16 ? 20 : 220);
    }
    var image = ImageBuffer.Gray(32, 24, pixels);
    SobelDirResult dir = Operators.SobelDir(image, "sum_sqrt", 3);
    if (dir.Amplitude.Pixels[12 * 32 + 2] != 0 || dir.Direction.Pixels[12 * 32 + 2] != 128)
        throw new InvalidOperationException("平坦區振幅應是 0，方向應是 128");
    if (dir.Direction.Pixels[12 * 32 + 16] < 120 || dir.Direction.Pixels[12 * 32 + 16] > 136)
        throw new InvalidOperationException("向右變亮的邊緣方向應接近 128");
    ExpectGaugeThrow(() => Operators.SobelDir(image, "sum_abs", 4), "Size 必須是正奇數");
    ExpectGaugeThrow(() => Operators.SobelDir(image, "other", 3), "FilterType 只能是 sum_abs 或 sum_sqrt");
    ExpectGaugeThrow(() => Operators.SobelDir(image, "sum_abs", 33), "The kernel size must be odd and not larger than 31");

    bool previous = NativeCore.UseNative;
    double worst = 0;
    try
    {
        NativeCore.UseNative = true;
        EdgePoint[][] nativeSides = Operators.SegmentContoursXld(box, "lines", 1);
        EdgePoint[][] nativeAngle = Operators.SegmentContoursXld(box, "angle", 0.5);
        EdgePoint[][] nativeKept = Operators.SelectContoursXld(sides, "ra", 0, 100);
        EdgePoint[][] nativeSmooth = Operators.SmoothContoursXld(box, 4);
        EdgePoint[][] nativeClosed = Operators.CloseContoursXld(diag);
        EdgePoint[][] nativeSorted = Operators.SortContoursXld(mixed, "character", "desc", "row");
        Region[] nativeFilled = Operators.GenRegionContourXld(box, "filled");
        Region[] nativeMargin = Operators.GenRegionContourXld(box, "MARGIN");
        double[] nativeLength = Operators.LengthXld(new[] { box[0], diag[0] });
        ContourAreaCenter nativeCenter = Operators.AreaCenterXld(new[] { box[0], diag[0] });
        EdgePoint[][] nativeCross = Operators.GenCrossContourXld(new[] { 10.0, 4.0 }, new[] { 20.0, 8.0 }, 16, 0.3);
        SobelDirResult nativeDir = Operators.SobelDir(image, "sum_abs", 5);
        NativeCore.UseNative = false;
        worst = Math.Max(worst, ContourDiff(nativeSides, Operators.SegmentContoursXld(box, "lines", 1)));
        worst = Math.Max(worst, ContourDiff(nativeAngle, Operators.SegmentContoursXld(box, "angle", 0.5)));
        worst = Math.Max(worst, ContourDiff(nativeKept, Operators.SelectContoursXld(sides, "ra", 0, 100)));
        worst = Math.Max(worst, ContourDiff(nativeSmooth, Operators.SmoothContoursXld(box, 4)));
        worst = Math.Max(worst, ContourDiff(nativeClosed, Operators.CloseContoursXld(diag)));
        worst = Math.Max(worst, ContourDiff(nativeSorted, Operators.SortContoursXld(mixed, "character", "desc", "row")));
        worst = Math.Max(worst, ContourRegionDiff(nativeFilled, Operators.GenRegionContourXld(box, "filled")));
        worst = Math.Max(worst, ContourRegionDiff(nativeMargin, Operators.GenRegionContourXld(box, "MARGIN")));
        worst = Math.Max(worst, FeatureDiff(nativeLength, Operators.LengthXld(new[] { box[0], diag[0] })));
        ContourAreaCenter managedCenter = Operators.AreaCenterXld(new[] { box[0], diag[0] });
        worst = Math.Max(worst, FeatureDiff(nativeCenter.Area, managedCenter.Area));
        worst = Math.Max(worst, FeatureDiff(nativeCenter.Row, managedCenter.Row));
        worst = Math.Max(worst, FeatureDiff(nativeCenter.Column, managedCenter.Column));
        worst = Math.Max(worst, ContourDiff(nativeCross, Operators.GenCrossContourXld(new[] { 10.0, 4.0 }, new[] { 20.0, 8.0 }, 16, 0.3)));
        SobelDirResult managedDir = Operators.SobelDir(image, "sum_abs", 5);
        worst = Math.Max(worst, PixelDiff(nativeDir.Amplitude, managedDir.Amplitude));
        worst = Math.Max(worst, PixelDiff(nativeDir.Direction, managedDir.Direction));
    }
    finally
    {
        NativeCore.UseNative = previous;
    }
    if (worst > 0)
        throw new InvalidOperationException($"第 75 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 75 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch76()
{
    var pixels = new byte[32 * 24];
    for (int row = 0; row < 24; row++)
    {
        for (int col = 0; col < 32; col++)
            pixels[row * 32 + col] = (byte)(col < 16 ? 30 : 210);
    }
    var image = ImageBuffer.Gray(32, 24, pixels);
    SobelDirResult sobelNone = Operators.EdgesImage(image, "sobel", 1, "none", 10, 30);
    if (sobelNone.Amplitude.Pixels[12 * 32 + 2] != 0)
        throw new InvalidOperationException("平坦處即使 none 也應接近 0");
    SobelDirResult canny = Operators.EdgesImage(image, "'canny'", 1, "nms", 10, 40);
    int cannyCount = 0;
    for (int i = 0; i < canny.Amplitude.Pixels.Length; i++)
    {
        if (canny.Amplitude.Pixels[i] != 0)
            cannyCount++;
    }
    if (cannyCount < 4)
        throw new InvalidOperationException("canny 應在階梯處找到邊緣");
    ExpectGaugeThrow(() => Operators.EdgesImage(image, "deriche", 1, "nms", 10, 30), "Filter 只能是 canny 或 sobel");
    ExpectGaugeThrow(() => Operators.EdgesImage(image, "sobel", 0, "nms", 10, 30), "Alpha 必須大於 0");
    ExpectGaugeThrow(() => Operators.EdgesImage(image, "sobel", 1, "nms", 30, 10), "High 不能小於 Low");
    ExpectGaugeThrow(() => Operators.EdgesImage(image, "sobel", 1, "other", 10, 30), "NMS 只能是 nms 或 none");

    var edgeMask = new byte[32 * 24];
    for (int row = 8; row < 16; row++)
        edgeMask[row * 32 + 16] = 255;
    Region seeds = Operators.Threshold(ImageBuffer.Gray(32, 24, edgeMask), 255, 255);
    Region closed = Operators.CloseEdges(seeds, image, 20);
    if (closed.Area < 1)
        throw new InvalidOperationException("高梯度邊緣應能補上");
    Region none = Operators.CloseEdges(Operators.Threshold(ImageBuffer.Gray(32, 24, new byte[32 * 24]), 255, 255), image, 20);
    if (none.Area != 0)
        throw new InvalidOperationException("沒有種子時應是空區域");
    ExpectGaugeThrow(() => Operators.CloseEdges(seeds, image, -1), "MinAmplitude 不能是負的");

    var block = new byte[16 * 16];
    for (int row = 3; row < 9; row++)
    {
        for (int col = 4; col < 11; col++)
            block[row * 16 + col] = 255;
    }
    EdgePoint[][] hull = Operators.GetRegionConvex(Operators.Threshold(ImageBuffer.Gray(16, 16, block), 255, 255));
    if (hull.Length != 1 || hull[0].Length != 4)
        throw new InvalidOperationException("矩形凸包應有 4 個頂點");
    var one = new byte[64];
    one[9] = 255;
    EdgePoint[][] tiny = Operators.GetRegionConvex(Operators.Threshold(ImageBuffer.Gray(8, 8, one), 255, 255));
    if (tiny.Length != 0)
        throw new InvalidOperationException("單點區域不應有凸包");

    var line = new[]
    {
        new[]
        {
            new EdgePoint(0, 0), new EdgePoint(0, 4), new EdgePoint(0, 8), new EdgePoint(0, 12), new EdgePoint(0, 16)
        }
    };
    EdgePoint[][] clipped = Operators.ClipContoursXld(line, -1, 3, 1, 13);
    if (clipped.Length != 1 || clipped[0].Length != 3 || clipped[0][0].Column != 4 || clipped[0][2].Column != 12)
        throw new InvalidOperationException("裁切應留下閉區間內的連續點");
    EdgePoint[][] split = Operators.ClipContoursXld(new[]
    {
        new[] { new EdgePoint(0, 0), new EdgePoint(0, 2), new EdgePoint(0, 4), new EdgePoint(5, 4), new EdgePoint(0, 6), new EdgePoint(0, 8) }
    }, -1, -1, 1, 20);
    if (split.Length != 2)
        throw new InvalidOperationException("外側點應把輪廓切成兩段");
    ExpectGaugeThrow(() => Operators.ClipContoursXld(line, 2, 0, 1, 4), "矩形的右下角必須在左上角的右下方");

    var box = new[]
    {
        new[]
        {
            new EdgePoint(10, 10), new EdgePoint(10, 40), new EdgePoint(40, 40), new EdgePoint(40, 10), new EdgePoint(10, 10)
        }
    };
    EdgePoint[][] polygons = Operators.GenPolygonsXld(box, "douglas", 1);
    if (polygons.Length != 1 || polygons[0].Length < 4)
        throw new InvalidOperationException("矩形近似後應仍是多邊形");
    ExpectGaugeThrow(() => Operators.GenPolygonsXld(box, "other", 1), "Type 只能是 ramer 或 douglas");
    ExpectGaugeThrow(() => Operators.GenPolygonsXld(box, "ramer", -0.1), "Alpha 不能是負的");

    EdgePoint[][] shifted = Operators.AffineTransContourXld(line, new[] { 1.0, 0.0, 2.0, 0.0, 1.0, 3.0 });
    ExpectGaugeNear("平移後列", shifted[0][0].Row, 2, 1e-12);
    ExpectGaugeNear("平移後行", shifted[0][0].Column, 3, 1e-12);
    ExpectGaugeThrow(() => Operators.AffineTransContourXld(line, new[] { 1.0, 0.0 }), "HomMat2D 需要 6 個數");

    EdgePoint[][] circle = Operators.GenCircleContourXld(10, 20, 8, 0, 0, "positive", 1);
    if (circle.Length != 1 || circle[0].Length < 3)
        throw new InvalidOperationException("整圓應有多個點");
    ExpectGaugeNear("圓起點行", circle[0][0].Column, 28, 1e-9);
    ExpectGaugeNear("圓起點列", circle[0][0].Row, 10, 1e-9);
    ExpectGaugeNear("圓終點行", circle[0][^1].Column, circle[0][0].Column, 1e-9);
    EdgePoint[][] reversed = Operators.GenCircleContourXld(10, 20, 8, 0, 0, "negative", 1);
    ExpectGaugeNear("反向圓起點", reversed[0][0].Column, circle[0][^1].Column, 1e-9);
    ExpectGaugeThrow(() => Operators.GenCircleContourXld(0, 0, 0, 0, 1, "positive", 1), "半徑必須大於 0");
    ExpectGaugeThrow(() => Operators.GenCircleContourXld(0, 0, 2, 0, 1, "side", 1), "PointOrder 只能是 positive 或 negative");
    ExpectGaugeThrow(() => Operators.GenEllipseContourXld(0, 0, 0, 4, 2, 0, 1, "positive", 0), "Resolution 必須大於 0");

    EdgePoint[][] rect = Operators.GenRectangle2ContourXld(10, 20, 0, 4, 2);
    if (rect[0].Length != 5 || rect[0][0].Column != 24 || rect[0][0].Row != 12 || rect[0][4].Column != rect[0][0].Column)
        throw new InvalidOperationException("矩形應是閉合的五個點");
    ExpectGaugeThrow(() => Operators.GenRectangle2ContourXld(0, 0, 0, -1, 2), "長度不能是負的");

    EdgePoint[][] parallel = Operators.GenParallelContourXld(line, "contour_normal", 2);
    ExpectGaugeNear("右側平移列", parallel[0][2].Row, 2, 1e-9);
    ExpectGaugeNear("右側平移行", parallel[0][2].Column, 8, 1e-9);
    EdgePoint[][] fitted = Operators.GenParallelContourXld(line, "regression_normal", -2);
    ExpectGaugeNear("負距離列", fitted[0][2].Row, -2, 1e-6);
    ExpectGaugeThrow(() => Operators.GenParallelContourXld(line, "other", 1), "Mode 只能是 contour_normal 或 regression_normal");
    ExpectGaugeThrow(() => Operators.GenParallelContourXld(new[] { new[] { new EdgePoint(0, 0) } }, "contour_normal", 1), "沒有可以平移的輪廓");

    bool previous = NativeCore.UseNative;
    double worst = 0;
    try
    {
        NativeCore.UseNative = true;
        SobelDirResult nativeNone = Operators.EdgesImage(image, "sobel", 1, "none", 10, 30);
        SobelDirResult nativeNms = Operators.EdgesImage(image, "sobel", 1, "nms", 8, 24);
        SobelDirResult nativeCanny = Operators.EdgesImage(image, "canny", 1.2, "none", 10, 40);
        Region nativeClosed = Operators.CloseEdges(seeds, image, 15);
        EdgePoint[][] nativeHull = Operators.GetRegionConvex(Operators.Threshold(ImageBuffer.Gray(16, 16, block), 255, 255));
        EdgePoint[][] nativeClip = Operators.ClipContoursXld(line, -1, 3, 1, 13);
        EdgePoint[][] nativePoly = Operators.GenPolygonsXld(box, "ramer", 1.5);
        EdgePoint[][] nativeAff = Operators.AffineTransContourXld(line, new[] { 1.0, 0.1, 2.0, -0.2, 1.0, 3.0 });
        EdgePoint[][] nativeCircle = Operators.GenCircleContourXld(10, 20, 8, 0.2, 1.4, "negative", 0.7);
        EdgePoint[][] nativeEllipse = Operators.GenEllipseContourXld(12, 18, 0.3, 9, 4, 0, 0, "positive", 1);
        EdgePoint[][] nativeRect = Operators.GenRectangle2ContourXld(10, 20, 0.4, 6, 3);
        EdgePoint[][] nativeParallel = Operators.GenParallelContourXld(line, "contour_normal", 2);
        EdgePoint[][] nativeReg = Operators.GenParallelContourXld(box, "regression_normal", 1.5);
        NativeCore.UseNative = false;
        worst = Math.Max(worst, PixelDiff(nativeNone.Amplitude, Operators.EdgesImage(image, "sobel", 1, "none", 10, 30).Amplitude));
        worst = Math.Max(worst, PixelDiff(nativeNone.Direction, Operators.EdgesImage(image, "sobel", 1, "none", 10, 30).Direction));
        worst = Math.Max(worst, PixelDiff(nativeNms.Amplitude, Operators.EdgesImage(image, "sobel", 1, "nms", 8, 24).Amplitude));
        worst = Math.Max(worst, PixelDiff(nativeCanny.Amplitude, Operators.EdgesImage(image, "canny", 1.2, "none", 10, 40).Amplitude));
        worst = Math.Max(worst, PixelDiff(nativeCanny.Direction, Operators.EdgesImage(image, "canny", 1.2, "none", 10, 40).Direction));
        Region managedClosed = Operators.CloseEdges(seeds, image, 15);
        if (nativeClosed.Area != managedClosed.Area)
            throw new InvalidOperationException("原生與 C# 的補邊面積不同");
        worst = Math.Max(worst, ContourDiff(nativeHull, Operators.GetRegionConvex(Operators.Threshold(ImageBuffer.Gray(16, 16, block), 255, 255))));
        worst = Math.Max(worst, ContourDiff(nativeClip, Operators.ClipContoursXld(line, -1, 3, 1, 13)));
        worst = Math.Max(worst, ContourDiff(nativePoly, Operators.GenPolygonsXld(box, "ramer", 1.5)));
        worst = Math.Max(worst, ContourDiff(nativeAff, Operators.AffineTransContourXld(line, new[] { 1.0, 0.1, 2.0, -0.2, 1.0, 3.0 })));
        worst = Math.Max(worst, ContourDiff(nativeCircle, Operators.GenCircleContourXld(10, 20, 8, 0.2, 1.4, "negative", 0.7)));
        worst = Math.Max(worst, ContourDiff(nativeEllipse, Operators.GenEllipseContourXld(12, 18, 0.3, 9, 4, 0, 0, "positive", 1)));
        worst = Math.Max(worst, ContourDiff(nativeRect, Operators.GenRectangle2ContourXld(10, 20, 0.4, 6, 3)));
        worst = Math.Max(worst, ContourDiff(nativeParallel, Operators.GenParallelContourXld(line, "contour_normal", 2)));
        worst = Math.Max(worst, ContourDiff(nativeReg, Operators.GenParallelContourXld(box, "regression_normal", 1.5)));
    }
    finally
    {
        NativeCore.UseNative = previous;
    }
    if (worst > 0)
        throw new InvalidOperationException($"第 76 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 76 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch77()
{
    var contour = new[]
    {
        new[] { new EdgePoint(2.25, 1.5), new EdgePoint(2, 4), new EdgePoint(5.5, 1) }
    };
    ContourBox[] boxes = Operators.SmallestRectangle1Xld(contour);
    ExpectGaugeNear("外接框上", boxes[0].Row1, 2, 1e-12);
    ExpectGaugeNear("外接框右", boxes[0].Column2, 4, 1e-12);
    ExpectGaugeThrow(() => Operators.SmallestRectangle1Xld(Array.Empty<EdgePoint[]>()), "沒有輪廓");
    ExpectGaugeThrow(() => Operators.SmallestRectangle1Xld(new[] { Array.Empty<EdgePoint>() }), "輪廓是空的");

    EnclosingCircle[] circles = Operators.SmallestCircleXld(new[] { new[] { new EdgePoint(4, 3) } });
    ExpectGaugeNear("單點圓半徑", circles[0].Radius, 9.999999747378752e-05, 1e-12);
    var wave = new EdgePoint[17];
    for (int i = 0; i < 17; i++)
        wave[i] = new EdgePoint(Math.Sin(i) * 3 + 4, i * 0.37);
    var many = new[] { wave };
    EnclosingCircle[] waved = Operators.SmallestCircleXld(many);
    if (!(waved[0].Radius > 3))
        throw new InvalidOperationException("多點外接圓半徑太小");

    EdgePoint[][] arrow = Operators.GenArrowContourXld(5, 5, 5, 25, 6, 3);
    if (arrow.Length != 3 || arrow[0].Length != 2 || arrow[0][1].Column != 25)
        throw new InvalidOperationException("箭頭應有三條兩點輪廓");
    ExpectGaugeThrow(() => Operators.GenArrowContourXld(1, 1, 1, 1, 4, 2), "箭頭的兩點不能重合");

    var left = new[] { new[] { new EdgePoint(0, 0), new EdgePoint(0, 10) } };
    var right = new[] { new[] { new EdgePoint(2, 3), new EdgePoint(8, 3) } };
    ContourDistance gap = Operators.DistanceCc(left, right, "point_to_segment");
    ExpectGaugeNear("輪廓最近距離", gap.Min, 2, 1e-12);
    ContourDistance same = Operators.DistanceCc(left, left, "'point_to_point'");
    ExpectGaugeNear("重合輪廓距離", same.Min, 0, 1e-12);
    ExpectGaugeThrow(() => Operators.DistanceCc(left, right, "other"), "Mode 只能是 point_to_point 或 point_to_segment");

    var canvas = ImageBuffer.Gray(16, 12, Enumerable.Repeat((byte)10, 16 * 12).ToArray());
    ImageBuffer painted = Operators.PaintXld(new[] { new[] { new EdgePoint(2, 1), new EdgePoint(2, 6) } }, canvas, 200.5);
    if (painted.Pixels[2 * 16 + 1] != 200 || canvas.Pixels[2 * 16 + 1] != 10)
        throw new InvalidOperationException("畫輪廓應產生新影像，且 200.5 收成 200");
    ExpectGaugeThrow(() => Operators.PaintXld(contour, canvas, new[] { 1.0, 2.0 }), "灰階圖只能填一個灰階");

    EdgePoint[][] moved = Operators.ProjectiveTransContourXld(contour, new[] { 1.0, 0.0, 2.0, 0.0, 1.0, 3.0 });
    ExpectGaugeNear("投影後列", moved[0][0].Row, 4.25, 1e-12);
    ExpectGaugeNear("投影後行", moved[0][0].Column, 4.5, 1e-12);
    ExpectGaugeThrow(() => Operators.ProjectiveTransContourXld(new[] { new[] { new EdgePoint(0, 0) } }, new[] { 1.0, 0.0, 0.0, 0.0, 1.0, 0.0 }), "沒有可以轉換的輪廓");
    ExpectGaugeThrow(() => Operators.ProjectiveTransContourXld(contour, new[] { 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0 }), "投影後的權重是 0");

    var lineMask = new byte[16 * 20];
    for (int col = 3; col < 16; col++)
        lineMask[8 * 20 + col] = 255;
    EdgePoint[][] skeleton = Operators.GenContoursSkeletonXld(Operators.Threshold(ImageBuffer.Gray(20, 16, lineMask), 255, 255));
    if (skeleton.Length != 1 || skeleton[0].Length < 2)
        throw new InvalidOperationException("細線骨架應連成輪廓");
    var one = new byte[64];
    one[3 * 8 + 3] = 255;
    ExpectGaugeThrow(() => Operators.GenContoursSkeletonXld(Operators.Threshold(ImageBuffer.Gray(8, 8, one), 255, 255)), "骨架沒有可連成線的點");

    var ridge = new byte[32 * 40];
    for (int i = 0; i < ridge.Length; i++)
        ridge[i] = 30;
    for (int col = 4; col < 34; col++)
        ridge[8 * 40 + col] = 220;
    var ridgeImage = ImageBuffer.Gray(40, 32, ridge);
    EdgePoint[][] lines = Operators.LinesGauss(ridgeImage, 1.2, 1, 5, "light");
    if (lines.Length < 1)
        throw new InvalidOperationException("亮線應抽出輪廓");
    EdgePoint[][] none = Operators.LinesGauss(ImageBuffer.Gray(12, 12, Enumerable.Repeat((byte)40, 144).ToArray()), 1, 1, 2, "both");
    if (none.Length != 0)
        throw new InvalidOperationException("平坦影像不應有脊線");
    ExpectGaugeThrow(() => Operators.LinesGauss(ridgeImage, 0, 1, 2, "light"), "Sigma 必須大於 0");
    ExpectGaugeThrow(() => Operators.LinesGauss(ridgeImage, 1, 5, 1, "light"), "High 不能小於 Low");
    ExpectGaugeThrow(() => Operators.LinesGauss(ridgeImage, 1, 1, 2, "other"), "LightDark 只能是 light、dark 或 both");

    ImageBuffer response = Operators.RidgeResponse(ridgeImage, 1.2, "light");
    int lit = 0;
    for (int i = 0; i < response.Pixels.Length; i++)
    {
        if (response.Pixels[i] != 0)
            lit++;
    }
    if (lit < 4)
        throw new InvalidOperationException("脊線中心應有強度");
    Region[] regions = Operators.RidgeRegion(ridgeImage, 1.2, 8, "light");
    if (regions.Length < 1 || regions[0].Area < 1)
        throw new InvalidOperationException("脊線中心應成為區域");
    ExpectGaugeThrow(() => Operators.RidgeRegion(ridgeImage, 1, -1, "light"), "MinStrength 不能是負的");

    bool previous = NativeCore.UseNative;
    double worst = 0;
    try
    {
        NativeCore.UseNative = true;
        ContourBox[] nativeBox = Operators.SmallestRectangle1Xld(contour);
        EnclosingCircle[] nativeCircle = Operators.SmallestCircleXld(many);
        EdgePoint[][] nativeArrow = Operators.GenArrowContourXld(2, 3, 8, 1, 20, -1);
        ContourDistance nativeGap = Operators.DistanceCc(left, right, "point_to_segment");
        ImageBuffer nativePaint = Operators.PaintXld(contour, canvas, 180);
        EdgePoint[][] nativeProj = Operators.ProjectiveTransContourXld(contour, new[] { 1.0, 0.02, 0.5, -0.01, 1.0, 1.5, 0.001, -0.002, 1.0 });
        EdgePoint[][] nativeSkel = Operators.GenContoursSkeletonXld(Operators.Threshold(ImageBuffer.Gray(20, 16, lineMask), 255, 255));
        EdgePoint[][] nativeLines = Operators.LinesGauss(ridgeImage, 1.2, 1, 5, "light");
        ImageBuffer nativeResponse = Operators.RidgeResponse(ridgeImage, 1.2, "light");
        Region[] nativeRegion = Operators.RidgeRegion(ridgeImage, 1.2, 8, "light");
        NativeCore.UseNative = false;
        ContourBox[] managedBox = Operators.SmallestRectangle1Xld(contour);
        worst = Math.Max(worst, ProfileDiff(nativeBox[0].Row1, managedBox[0].Row1));
        worst = Math.Max(worst, ProfileDiff(nativeBox[0].Column2, managedBox[0].Column2));
        EnclosingCircle[] managedCircle = Operators.SmallestCircleXld(many);
        worst = Math.Max(worst, ProfileDiff(nativeCircle[0].Row, managedCircle[0].Row));
        worst = Math.Max(worst, ProfileDiff(nativeCircle[0].Column, managedCircle[0].Column));
        worst = Math.Max(worst, ProfileDiff(nativeCircle[0].Radius, managedCircle[0].Radius));
        worst = Math.Max(worst, ContourDiff(nativeArrow, Operators.GenArrowContourXld(2, 3, 8, 1, 20, -1)));
        ContourDistance managedGap = Operators.DistanceCc(left, right, "point_to_segment");
        worst = Math.Max(worst, ProfileDiff(nativeGap.Min, managedGap.Min));
        worst = Math.Max(worst, ProfileDiff(nativeGap.Max, managedGap.Max));
        worst = Math.Max(worst, PixelDiff(nativePaint, Operators.PaintXld(contour, canvas, 180)));
        worst = Math.Max(worst, ContourDiff(nativeProj, Operators.ProjectiveTransContourXld(contour, new[] { 1.0, 0.02, 0.5, -0.01, 1.0, 1.5, 0.001, -0.002, 1.0 })));
        worst = Math.Max(worst, ContourDiff(nativeSkel, Operators.GenContoursSkeletonXld(Operators.Threshold(ImageBuffer.Gray(20, 16, lineMask), 255, 255))));
        worst = Math.Max(worst, ContourDiff(nativeLines, Operators.LinesGauss(ridgeImage, 1.2, 1, 5, "light")));
        worst = Math.Max(worst, PixelDiff(nativeResponse, Operators.RidgeResponse(ridgeImage, 1.2, "light")));
        worst = Math.Max(worst, ContourRegionDiff(nativeRegion, Operators.RidgeRegion(ridgeImage, 1.2, 8, "light")));
    }
    finally
    {
        NativeCore.UseNative = previous;
    }
    if (worst > 0)
        throw new InvalidOperationException($"第 77 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 77 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double CompareBatch78()
{
    var flat = ImageBuffer.Gray(16, 16, Enumerable.Repeat((byte)40, 16 * 16).ToArray());
    ContourLineFacts flatRidge = Operators.RidgeStats(flat, 1, 8, "dark");
    if (flatRidge.Count != 0 || flatRidge.Length != 0 || flatRidge.Phi != 0 || flatRidge.Row != 0 || flatRidge.Column != 0)
        throw new InvalidOperationException("平坦影像的脊線統計應全是 0");
    ExpectGaugeThrow(() => Operators.RidgeStats(flat, 1, -1, "dark"), "MinStrength 不能是負的");
    ExpectGaugeThrow(() => Operators.RidgeStats(flat, 0, 8, "dark"), "Sigma 必須大於 0");

    var ridge = new byte[32 * 40];
    for (int i = 0; i < ridge.Length; i++)
        ridge[i] = 30;
    for (int col = 4; col < 34; col++)
        ridge[8 * 40 + col] = 220;
    var ridgeImage = ImageBuffer.Gray(40, 32, ridge);
    ContourLineFacts ridgeFacts = Operators.RidgeStats(ridgeImage, 1.2, 5, "light");
    if (ridgeFacts.Count < 1 || !(ridgeFacts.Length > 10))
        throw new InvalidOperationException("亮線應有脊線統計");

    ImageBuffer edgeResponse = Operators.EdgeResponse(flat, 1);
    if (edgeResponse.Pixels.Any(value => value != 0))
        throw new InvalidOperationException("平坦影像不應有邊緣強度");
    ExpectGaugeThrow(() => Operators.EdgeResponse(flat, 0), "Alpha 必須大於 0");
    ExpectGaugeThrow(() => Operators.EdgeRegion(flat, 1, -1), "MinAmplitude 不能是負的");
    ExpectGaugeThrow(() => Operators.EdgeStats(flat, 1, -1), "MinAmplitude 不能是負的");
    ExpectGaugeThrow(() => Operators.EdgesZernike(flat, 6, 30), "Size 要是 5 以上的奇數");
    ExpectGaugeThrow(() => Operators.EdgesZernike(flat, 7, 0), "MinAmp 要大於 0");
    ZernikeEdges flatZernike = Operators.EdgesZernike(flat, 7, 30);
    if (flatZernike.Contours.Length != 0 || flatZernike.Rows.Length != 0)
        throw new InvalidOperationException("平坦影像不應有 Zernike 邊緣");

    var step = new byte[60 * 80];
    for (int row = 0; row < 60; row++)
    {
        for (int col = 0; col < 80; col++)
            step[row * 80 + col] = col < 40 ? (byte)40 : (byte)200;
    }
    var stepImage = ImageBuffer.Gray(80, 60, step);
    Region[] edges = Operators.EdgeRegion(stepImage, 1, 20);
    if (edges.Length < 1)
        throw new InvalidOperationException("階躍應留下邊緣區域");
    ContourLineFacts edgeFacts = Operators.EdgeStats(stepImage, 1, 20);
    if (edgeFacts.Count < 1 || Math.Abs(edgeFacts.Phi - Math.PI / 2) > 0.05)
        throw new InvalidOperationException("垂直邊緣的方向應接近 1.5708");
    ImageBuffer response = Operators.EdgeResponse(stepImage, 1);
    if (response.Pixels[30 * 80 + 40] == 0)
        throw new InvalidOperationException("階躍邊緣應有強度");
    ZernikeEdges zernike = Operators.EdgesZernike(stepImage, 7, 30);
    if (zernike.Contours.Length < 1 || zernike.Columns.Length < 8)
        throw new InvalidOperationException("階躍應留下 Zernike 邊緣");
    ImageBuffer hard = Operators.ReadImage(SampleFile("hard_zernike.png"));
    ZernikeEdges hardEdges = Operators.EdgesZernike(hard, 7, 30);
    if (hardEdges.Contours.Length != 17)
        throw new InvalidOperationException($"雜訊階躍應有 17 條 Zernike 輪廓，得到 {hardEdges.Contours.Length}");
    ExpectGaugeNear("OpenCV 標號第 8 條列", hardEdges.Contours[7][0].Row, 81.7921758908863, 1e-9);
    ExpectGaugeNear("OpenCV 標號第 8 條行", hardEdges.Contours[7][0].Column, 8.874159416218944, 1e-9);
    ExpectGaugeNear("OpenCV 標號第 9 條列", hardEdges.Contours[8][0].Row, 79.7642298685735, 1e-9);
    ExpectGaugeNear("OpenCV 標號第 9 條行", hardEdges.Contours[8][0].Column, 24.556082892965136, 1e-9);

    var rect = new[]
    {
        new[] { new EdgePoint(10, 10), new EdgePoint(10, 30), new EdgePoint(20, 30), new EdgePoint(20, 10), new EdgePoint(10, 10) }
    };
    ContourRectangle2[] boxes = Operators.SmallestRectangle2Xld(rect);
    ExpectGaugeNear("旋轉矩形半長", boxes[0].Length1, 10, 0.05);
    ExpectGaugeNear("旋轉矩形半寬", boxes[0].Length2, 5, 0.05);
    ExpectGaugeThrow(() => Operators.SmallestRectangle2Xld(Array.Empty<EdgePoint[]>()), "沒有輪廓");
    ExpectGaugeThrow(() => Operators.SmallestRectangle2Xld(new[] { new[] { new EdgePoint(0, 0), new EdgePoint(1, 1) } }), "旋轉矩形至少要 3 個點");

    var spike = new[]
    {
        new[] { new EdgePoint(10, 0), new EdgePoint(10, 10), new EdgePoint(10, 20), new EdgePoint(10, 30), new EdgePoint(22, 15) }
    };
    EdgePoint[][] gauss = Operators.RegressContoursXld(spike, "gauss", 0);
    ExpectGaugeNear("高斯擬合列", gauss[0][0].Row, 10, 1e-6);
    ExpectGaugeNear("高斯擬合列尾", gauss[0][1].Row, 10, 1e-6);
    EdgePoint[][] plain = Operators.RegressContoursXld(spike, "'no'", 0);
    if (Math.Abs(plain[0][0].Row - 10) < 0.5)
        throw new InvalidOperationException("未加權擬合應被飛點抬起");
    ExpectGaugeThrow(() => Operators.RegressContoursXld(spike, "other", 0), "Mode 只能是 no、drop 或 gauss");
    ExpectGaugeThrow(() => Operators.RegressContoursXld(spike, "no", -1), "Iterations 不能是負的");
    ExpectGaugeThrow(() => Operators.RegressContoursXld(new[] { new[] { new EdgePoint(1, 1) } }, "no", 0), "點太少，不能擬合直線");

    double[] phi = Operators.OrientationXld(new[] { new[] { new EdgePoint(5, 0), new EdgePoint(5, 10), new EdgePoint(5, 20) } });
    ExpectGaugeNear("水平輪廓方向", phi[0], 0, 1e-9);
    ExpectGaugeThrow(() => Operators.OrientationXld(new[] { new[] { new EdgePoint(1, 1), new EdgePoint(1, 1) } }), "點都重疊，沒有方向");

    ContourEllipseAxis[] axes = Operators.EllipticAxisXld(rect);
    if (!(axes[0].Ra > axes[0].Rb) || axes[0].Ra <= 0)
        throw new InvalidOperationException("橢圓長軸應大於短軸");
    ExpectGaugeThrow(() => Operators.EllipticAxisXld(new[] { new[] { new EdgePoint(1, 1) } }), "點太少，不能估計橢圓");

    EdgePoint[][] rounded = Operators.GenContourPolygonRoundedXld(new[] { 0.0, 0.0, 20.0 }, new[] { 0.0, 20.0, 20.0 }, 5, 1);
    if (rounded.Length != 1 || rounded[0].Length < 4)
        throw new InvalidOperationException("圓角折線應多於原來的三點");
    EdgePoint[][] sharp = Operators.GenContourPolygonRoundedXld(new[] { 0.0, 0.0, 20.0 }, new[] { 0.0, 20.0, 20.0 }, 0, 1);
    if (sharp[0].Length != 3)
        throw new InvalidOperationException("半徑 0 應保留原折線");
    ExpectGaugeThrow(() => Operators.GenContourPolygonRoundedXld(new[] { 0.0 }, new[] { 0.0, 1.0 }, 5, 1), "Row 和 Col 的長度要相同，而且至少兩個點");
    ExpectGaugeThrow(() => Operators.GenContourPolygonRoundedXld(new[] { 0.0, 1.0 }, new[] { 0.0, 1.0 }, -1, 1), "半徑不能是負的，Sampling 要大於 0");

    bool previous = NativeCore.UseNative;
    double worst = 0;
    try
    {
        NativeCore.UseNative = true;
        ContourLineFacts nativeRidge = Operators.RidgeStats(ridgeImage, 1.2, 5, "light");
        ImageBuffer nativeEdgeResponse = Operators.EdgeResponse(stepImage, 1);
        Region[] nativeEdgeRegion = Operators.EdgeRegion(stepImage, 1, 20);
        ContourLineFacts nativeEdgeStats = Operators.EdgeStats(stepImage, 1, 20);
        ZernikeEdges nativeZernike = Operators.EdgesZernike(stepImage, 7, 30);
        ContourRectangle2[] nativeBox = Operators.SmallestRectangle2Xld(rect);
        EdgePoint[][] nativeGauss = Operators.RegressContoursXld(spike, "gauss", 0);
        EdgePoint[][] nativeDrop = Operators.RegressContoursXld(spike, "drop", 2);
        double[] nativePhi = Operators.OrientationXld(rect);
        ContourEllipseAxis[] nativeAxes = Operators.EllipticAxisXld(rect);
        EdgePoint[][] nativeRound = Operators.GenContourPolygonRoundedXld(new[] { 0.0, 0.0, 20.0 }, new[] { 0.0, 20.0, 20.0 }, 5, 1);
        NativeCore.UseNative = false;
        ContourLineFacts managedRidge = Operators.RidgeStats(ridgeImage, 1.2, 5, "light");
        worst = Math.Max(worst, ProfileDiff(nativeRidge.Count, managedRidge.Count));
        worst = Math.Max(worst, ProfileDiff(nativeRidge.Length, managedRidge.Length));
        worst = Math.Max(worst, ProfileDiff(nativeRidge.Phi, managedRidge.Phi));
        worst = Math.Max(worst, ProfileDiff(nativeRidge.Row, managedRidge.Row));
        worst = Math.Max(worst, ProfileDiff(nativeRidge.Column, managedRidge.Column));
        worst = Math.Max(worst, PixelDiff(nativeEdgeResponse, Operators.EdgeResponse(stepImage, 1)));
        worst = Math.Max(worst, ContourRegionDiff(nativeEdgeRegion, Operators.EdgeRegion(stepImage, 1, 20)));
        ContourLineFacts managedEdge = Operators.EdgeStats(stepImage, 1, 20);
        worst = Math.Max(worst, ProfileDiff(nativeEdgeStats.Length, managedEdge.Length));
        worst = Math.Max(worst, ProfileDiff(nativeEdgeStats.Phi, managedEdge.Phi));
        worst = Math.Max(worst, ProfileDiff(nativeEdgeStats.Row, managedEdge.Row));
        worst = Math.Max(worst, ProfileDiff(nativeEdgeStats.Column, managedEdge.Column));
        ZernikeEdges managedZernike = Operators.EdgesZernike(stepImage, 7, 30);
        worst = Math.Max(worst, ContourDiff(nativeZernike.Contours, managedZernike.Contours));
        ContourRectangle2[] managedBox = Operators.SmallestRectangle2Xld(rect);
        worst = Math.Max(worst, ProfileDiff(nativeBox[0].Row, managedBox[0].Row));
        worst = Math.Max(worst, ProfileDiff(nativeBox[0].Phi, managedBox[0].Phi));
        worst = Math.Max(worst, ProfileDiff(nativeBox[0].Length1, managedBox[0].Length1));
        worst = Math.Max(worst, ContourDiff(nativeGauss, Operators.RegressContoursXld(spike, "gauss", 0)));
        worst = Math.Max(worst, ContourDiff(nativeDrop, Operators.RegressContoursXld(spike, "drop", 2)));
        double[] managedPhi = Operators.OrientationXld(rect);
        worst = Math.Max(worst, ProfileDiff(nativePhi[0], managedPhi[0]));
        ContourEllipseAxis[] managedAxes = Operators.EllipticAxisXld(rect);
        worst = Math.Max(worst, ProfileDiff(nativeAxes[0].Ra, managedAxes[0].Ra));
        worst = Math.Max(worst, ProfileDiff(nativeAxes[0].Rb, managedAxes[0].Rb));
        worst = Math.Max(worst, ProfileDiff(nativeAxes[0].Phi, managedAxes[0].Phi));
        worst = Math.Max(worst, ContourDiff(nativeRound, Operators.GenContourPolygonRoundedXld(new[] { 0.0, 0.0, 20.0 }, new[] { 0.0, 20.0, 20.0 }, 5, 1)));
    }
    finally
    {
        NativeCore.UseNative = previous;
    }
    if (worst > 0)
        throw new InvalidOperationException($"第 78 批原生與 C# 差 {worst}");
    Console.WriteLine($"第 78 批原生與 C# 最大差 {worst:0.0e+0}");
    return worst;
}

static double ContourRegionDiff(Region[] left, Region[] right)
{
    if (left.Length != right.Length)
        throw new InvalidOperationException("原生與 C# 的區域個數不同");
    double worst = 0;
    for (int i = 0; i < left.Length; i++)
    {
        if (left[i].Width != right[i].Width || left[i].Height != right[i].Height)
            throw new InvalidOperationException("原生與 C# 的區域尺寸不同");
        var a = Operators.AreaCenterOf(left[i])[0];
        var b = Operators.AreaCenterOf(right[i])[0];
        worst = Math.Max(worst, ProfileDiff(a.Area, b.Area));
        worst = Math.Max(worst, ProfileDiff(a.Row, b.Row));
        worst = Math.Max(worst, ProfileDiff(a.Column, b.Column));
    }
    return worst;
}

static double ContourDiff(EdgePoint[][] left, EdgePoint[][] right)
{
    if (left.Length != right.Length)
        throw new InvalidOperationException("原生與 C# 的輪廓條數不同");
    double worst = 0;
    for (int chain = 0; chain < left.Length; chain++)
    {
        if (left[chain].Length != right[chain].Length)
            throw new InvalidOperationException("原生與 C# 的輪廓點數不同");
        for (int i = 0; i < left[chain].Length; i++)
        {
            worst = Math.Max(worst, ProfileDiff(left[chain][i].Row, right[chain][i].Row));
            worst = Math.Max(worst, ProfileDiff(left[chain][i].Column, right[chain][i].Column));
        }
    }
    return worst;
}

static byte[] FlatGray(byte value)
{
    var pixels = new byte[64];
    for (int i = 0; i < pixels.Length; i++)
        pixels[i] = value;
    return pixels;
}

static byte[] PixelGray(int row, int col, byte value)
{
    var pixels = new byte[64];
    pixels[row * 8 + col] = value;
    return pixels;
}

static double FeatureDiff(double[] left, double[] right)
{
    if (left.Length != right.Length)
        throw new InvalidOperationException("原生與 C# 的特徵長度不同");
    double worst = 0;
    for (int i = 0; i < left.Length; i++)
        worst = Math.Max(worst, ProfileDiff(left[i], right[i]));
    return worst;
}

static double PoseDiff(double[] left, double[] right)
{
    double worst = 0;
    for (int i = 0; i < 7; i++)
        worst = Math.Max(worst, ProfileDiff(left[i], right[i]));
    return worst;
}

static double Point3Diff(AffinePoint3d left, AffinePoint3d right)
{
    if (left.Qx.Length != right.Qx.Length)
        throw new InvalidOperationException("原生與 C# 的三維點數不同");
    double worst = 0;
    for (int i = 0; i < left.Qx.Length; i++)
    {
        worst = Math.Max(worst, ProfileDiff(left.Qx[i], right.Qx[i]));
        worst = Math.Max(worst, ProfileDiff(left.Qy[i], right.Qy[i]));
        worst = Math.Max(worst, ProfileDiff(left.Qz[i], right.Qz[i]));
    }
    return worst;
}

static double PixelDiff(ImageBuffer left, ImageBuffer right)
{
    if (left.Width != right.Width || left.Height != right.Height || left.Pixels.Length != right.Pixels.Length)
        throw new InvalidOperationException("原生與 C# 的影像尺寸不同");
    double worst = 0;
    for (int i = 0; i < left.Pixels.Length; i++)
        worst = Math.Max(worst, Math.Abs(left.Pixels[i] - right.Pixels[i]));
    return worst;
}

static double CompareGaugeNativeManaged(ImageBuffer image, ImageBuffer stepImage, Region near)
{
    bool previous = NativeCore.UseNative;
    NativeCore.UseNative = false;
    var managedPoint = Operators.GaugePoint(image, 110, 80, 110, 220, 1, 8, "all", "first");
    var managedLine = Operators.GaugeLine(image, 200, 380, 200, 480, 12);
    var managedCircle = Operators.GaugeCircle(image, 110, 150, 42, 12);
    var managedRect = Operators.GaugeRectangle(image, 244.5, 429.5, 0, 70, 45, 12);
    var managedWedge = Operators.GaugeWedge(image, 340, 170, 24, 58, 0.35, 1.8, 10);
    var managedPoly = Operators.GaugePolygon(image, new[] { 200.0, 200, 290, 290 }, new[] { 360.0, 500, 500, 360 }, 12);
    var managedStep = Operators.GaugePoint(stepImage, 15, 40, 15, 160);
    double managedPp = Operators.DistancePp(0, 0, 3, 4);
    double managedPl = Operators.DistancePl(20, 0, 0, 10, 50, 10);
    double managedPs = Operators.DistancePs(0, 0, 0, 10, 0, 20);
    double managedLr = Operators.DistanceLr(new[] { near }, 0, 0, 0, 10)[0];
    double managedSr = Operators.DistanceSr(new[] { near }, 0, 0, 0, 3)[0];
    var sampleContour = new[] { new[] { new EdgePoint(2, 4), new EdgePoint(2, 6) } };
    double managedLc = Operators.DistanceLc(sampleContour, 0, 0, 0, 10)[0];
    double managedSc = Operators.DistanceSc(sampleContour, 0, 0, 0, 10)[0];
    double managedSs = Operators.DistanceSs(0, 0, 0, 10, 5, 0, 5, 10);
    var managedFoot = Operators.ProjectionPl(5, 4, 0, 0, 0, 10);
    double managedPc = Operators.DistancePc(110, 160, 110, 150, 42);
    double managedAngle = Operators.AngleLl(0, 0, 0, 10, 0, 0, 10, 10);
    var managedHit = Operators.IntersectionLl(0, 10, 50, 10, 20, 0, 20, 40);
    double managedLx = Operators.AngleLx(0, 10, 0, 0);
    double managedPhi = Operators.LineOrientation(0, 0, 10, 10);
    var managedPlace = Operators.LinePosition(0, 0, 0, 10);
    var managedCross = Operators.IntersectionSegments(0, 0, 10, 10, 0, 10, 10, 0);
    var managedLines = Operators.IntersectionLines(0, 0, 0, 80, 0, 20, 40, 20);
    var managedSegLine = Operators.IntersectionSegmentLine(10, 0, 10, 40, 0, 20, 40, 20);
    var managedLineCircle = Operators.IntersectionLineCircle(0, -10, 0, 10, 0, 0, 5);
    double managedSl = Operators.DistanceSl(0, 0, 0, 10, 5, 0, 5, 20);
    var managedCircles = Operators.IntersectionCircles(0, 0, 5, 0, 6, 5);
    var managedSegCircle = Operators.IntersectionSegmentCircle(0, 0, 0, 10, 0, 0, 5);
    var managedStep40 = new byte[40 * 80];
    Array.Fill(managedStep40, (byte)20);
    for (int row = 0; row < 40; row++)
        for (int col = 40; col < 80; col++)
            managedStep40[row * 80 + col] = 200;
    var managedMeasureImage = ImageBuffer.Gray(80, 40, managedStep40);
    var managedHandle = Operators.GenMeasureRectangle2(20, 40, 0, 20, 1, 80, 40, "bilinear");
    var managedPos = Operators.MeasurePos(managedMeasureImage, managedHandle, 1, 8, "all", "all");
    var managedNearest = Operators.MeasurePos(managedMeasureImage, Operators.GenMeasureRectangle2(20, 40, 0, 20, 0, 80, 40, "nearest_neighbor"), 1, 8, "all", "all");
    var managedBicubic = Operators.MeasurePos(managedMeasureImage, Operators.GenMeasureRectangle2(20, 40, 0, 20, 1, 80, 40, "bicubic"), 1, 8, "all", "all");
    var managedPairBytes = new byte[80 * 200];
    Array.Fill(managedPairBytes, (byte)30);
    for (int row = 0; row < 80; row++)
    {
        for (int col = 40; col < 70; col++)
            managedPairBytes[row * 200 + col] = 200;
        for (int col = 110; col < 150; col++)
            managedPairBytes[row * 200 + col] = 200;
    }
    var managedPairImage = ImageBuffer.Gray(200, 80, managedPairBytes);
    var managedPairs = Operators.MeasurePairs(managedPairImage, Operators.GenMeasureRectangle2(40, 100, 0, 90, 2, 200, 80, "bilinear"), 1, 20, "all", "all");
    var managedMetroBytes = new byte[80 * 200];
    Array.Fill(managedMetroBytes, (byte)30);
    for (int row = 40; row < 80; row++)
        for (int col = 0; col < 200; col++)
            managedMetroBytes[row * 200 + col] = 190;
    var managedMetroImage = ImageBuffer.Gray(200, 80, managedMetroBytes);
    var managedMetro = Operators.CreateMetrologyModel();
    Operators.SetMetrologyModelImageSize(managedMetro, 200, 80);
    Operators.AddMetrologyObjectLineMeasure(managedMetro, 40, 30, 40, 160, 12, 2, 1, 20, "", "");
    Operators.ApplyMetrologyModel(managedMetroImage, managedMetro);
    var managedLineParam = Operators.GetMetrologyObjectResult(managedMetro, "0", "all", "result_type", "all_param");
    var managedRampBytes = new byte[60 * 80];
    for (int pixel = 0; pixel < managedRampBytes.Length; pixel++)
        managedRampBytes[pixel] = (byte)(pixel % 80);
    var managedRamp = ImageBuffer.Gray(80, 60, managedRampBytes);
    double[] managedProfile = Operators.MeasureProjection(managedRamp, Operators.GenMeasureRectangle2(30, 40, 0, 10, 0, 80, 60, "bilinear"));
    var managedThresh = Operators.MeasureThresh(managedRamp, Operators.GenMeasureRectangle2(30, 40, 0, 10, 0, 80, 60, "bilinear"), 0, 40, "all");
    double[] managedArcProfile = Operators.MeasureProjection(managedRamp, Operators.GenMeasureArc(30, 40, 10, 0, Math.PI, 0, 80, 60, "bilinear"));
    var managedArcStepBytes = new byte[60 * 80];
    for (int pixel = 0; pixel < managedArcStepBytes.Length; pixel++)
        managedArcStepBytes[pixel] = (byte)(pixel % 80 >= 40 ? 200 : 20);
    var managedArcStep = ImageBuffer.Gray(80, 60, managedArcStepBytes);
    var managedArcPos = Operators.MeasurePos(managedArcStep, Operators.GenMeasureArc(30, 40, 10, 0, Math.PI, 0, 80, 60, "bilinear"), 1, 8, "all", "all");
    var managedArcPairs = Operators.MeasurePairs(managedArcStep, Operators.GenMeasureArc(30, 40, 10, 0, Math.PI, 0, 80, 60, "bilinear"), 1, 8, "all", "all");
    var managedCurve = Operators.CreateFunct1DPairs(new[] { 0.0, 2.0 }, new[] { 10.0, 30.0 });
    double[] managedFunct = Operators.GetYValueFunct1D(managedCurve, new[] { -1.0, 1.0, 3.0 }, "mirror");
    double[] managedZeros = Operators.ZeroCrossingsFunct1D(Operators.CreateFunct1DPairs(new[] { 0.0, 1.0, 2.0, 3.0, 4.0 }, new[] { 0.0, 0.0, 1.0, -1.0, 0.0 }));
    var managedContour = Operators.GetMetrologyObjectResultContour(managedMetro, "0", "all", 2);
    double managedIntegral = Operators.IntegrateFunct1D(managedCurve, 0, 2);
    var managedSlope = Operators.DerivateFunct1D(managedCurve, "first");
    var managedAbs = Operators.AbsFunct1D(Operators.CreateFunct1DPairs(new[] { 0.0, 2.0 }, new[] { -1.0, 1.0 }));
    var managedBox = new Region(40, 30, new[] { 8, 9, 10 }, new[] { 6, 6, 6 }, new[] { 5, 5, 5 });
    var managedPr = Operators.DistancePr(managedBox, new[] { 0.0, 9.0 }, new[] { 0.0, 7.0 });
    var managedRr = Operators.DistanceRr(managedBox, new Region(40, 30, new[] { 8, 9, 10 }, new[] { 20, 20, 20 }, new[] { 4, 4, 4 }));
    var managedHits = Operators.IntersectionLineContourXld(new[] { new[] { new EdgePoint(0, 0), new EdgePoint(10, 10), new EdgePoint(0, 20) } }, 5, -5, 5, 25);
    NativeCore.UseNative = true;
    var nativePoint = Operators.GaugePoint(image, 110, 80, 110, 220, 1, 8, "all", "first");
    var nativeLine = Operators.GaugeLine(image, 200, 380, 200, 480, 12);
    var nativeCircle = Operators.GaugeCircle(image, 110, 150, 42, 12);
    var nativeRect = Operators.GaugeRectangle(image, 244.5, 429.5, 0, 70, 45, 12);
    var nativeWedge = Operators.GaugeWedge(image, 340, 170, 24, 58, 0.35, 1.8, 10);
    var nativePoly = Operators.GaugePolygon(image, new[] { 200.0, 200, 290, 290 }, new[] { 360.0, 500, 500, 360 }, 12);
    var nativeStep = Operators.GaugePoint(stepImage, 15, 40, 15, 160);
    double nativePp = Operators.DistancePp(0, 0, 3, 4);
    double nativePl = Operators.DistancePl(20, 0, 0, 10, 50, 10);
    double nativePs = Operators.DistancePs(0, 0, 0, 10, 0, 20);
    double nativeLr = Operators.DistanceLr(new[] { near }, 0, 0, 0, 10)[0];
    double nativeSr = Operators.DistanceSr(new[] { near }, 0, 0, 0, 3)[0];
    double nativeLc = Operators.DistanceLc(sampleContour, 0, 0, 0, 10)[0];
    double nativeSc = Operators.DistanceSc(sampleContour, 0, 0, 0, 10)[0];
    double nativeSs = Operators.DistanceSs(0, 0, 0, 10, 5, 0, 5, 10);
    var nativeFoot = Operators.ProjectionPl(5, 4, 0, 0, 0, 10);
    double nativePc = Operators.DistancePc(110, 160, 110, 150, 42);
    double nativeAngle = Operators.AngleLl(0, 0, 0, 10, 0, 0, 10, 10);
    var nativeHit = Operators.IntersectionLl(0, 10, 50, 10, 20, 0, 20, 40);
    double nativeLx = Operators.AngleLx(0, 10, 0, 0);
    double nativePhi = Operators.LineOrientation(0, 0, 10, 10);
    var nativePlace = Operators.LinePosition(0, 0, 0, 10);
    var nativeCross = Operators.IntersectionSegments(0, 0, 10, 10, 0, 10, 10, 0);
    var nativeLines = Operators.IntersectionLines(0, 0, 0, 80, 0, 20, 40, 20);
    var nativeSegLine = Operators.IntersectionSegmentLine(10, 0, 10, 40, 0, 20, 40, 20);
    var nativeLineCircle = Operators.IntersectionLineCircle(0, -10, 0, 10, 0, 0, 5);
    double nativeSl = Operators.DistanceSl(0, 0, 0, 10, 5, 0, 5, 20);
    var nativeCircles = Operators.IntersectionCircles(0, 0, 5, 0, 6, 5);
    var nativeSegCircle = Operators.IntersectionSegmentCircle(0, 0, 0, 10, 0, 0, 5);
    var nativeHandle = Operators.GenMeasureRectangle2(20, 40, 0, 20, 1, 80, 40, "bilinear");
    var nativePos = Operators.MeasurePos(managedMeasureImage, nativeHandle, 1, 8, "all", "all");
    var nativeNearest = Operators.MeasurePos(managedMeasureImage, Operators.GenMeasureRectangle2(20, 40, 0, 20, 0, 80, 40, "nearest_neighbor"), 1, 8, "all", "all");
    var nativeBicubic = Operators.MeasurePos(managedMeasureImage, Operators.GenMeasureRectangle2(20, 40, 0, 20, 1, 80, 40, "bicubic"), 1, 8, "all", "all");
    var nativePairs = Operators.MeasurePairs(managedPairImage, Operators.GenMeasureRectangle2(40, 100, 0, 90, 2, 200, 80, "bilinear"), 1, 20, "all", "all");
    var nativeMetro = Operators.CreateMetrologyModel();
    Operators.SetMetrologyModelImageSize(nativeMetro, 200, 80);
    Operators.AddMetrologyObjectLineMeasure(nativeMetro, 40, 30, 40, 160, 12, 2, 1, 20, "", "");
    Operators.ApplyMetrologyModel(managedMetroImage, nativeMetro);
    var nativeLineParam = Operators.GetMetrologyObjectResult(nativeMetro, "0", "all", "result_type", "all_param");
    double[] nativeProfile = Operators.MeasureProjection(managedRamp, Operators.GenMeasureRectangle2(30, 40, 0, 10, 0, 80, 60, "bilinear"));
    var nativeThresh = Operators.MeasureThresh(managedRamp, Operators.GenMeasureRectangle2(30, 40, 0, 10, 0, 80, 60, "bilinear"), 0, 40, "all");
    double[] nativeArcProfile = Operators.MeasureProjection(managedRamp, Operators.GenMeasureArc(30, 40, 10, 0, Math.PI, 0, 80, 60, "bilinear"));
    var nativeArcPos = Operators.MeasurePos(managedArcStep, Operators.GenMeasureArc(30, 40, 10, 0, Math.PI, 0, 80, 60, "bilinear"), 1, 8, "all", "all");
    var nativeArcPairs = Operators.MeasurePairs(managedArcStep, Operators.GenMeasureArc(30, 40, 10, 0, Math.PI, 0, 80, 60, "bilinear"), 1, 8, "all", "all");
    var nativeCurve = Operators.CreateFunct1DPairs(new[] { 0.0, 2.0 }, new[] { 10.0, 30.0 });
    double[] nativeFunct = Operators.GetYValueFunct1D(nativeCurve, new[] { -1.0, 1.0, 3.0 }, "mirror");
    double[] nativeZeros = Operators.ZeroCrossingsFunct1D(Operators.CreateFunct1DPairs(new[] { 0.0, 1.0, 2.0, 3.0, 4.0 }, new[] { 0.0, 0.0, 1.0, -1.0, 0.0 }));
    var nativeContour = Operators.GetMetrologyObjectResultContour(nativeMetro, "0", "all", 2);
    double nativeIntegral = Operators.IntegrateFunct1D(nativeCurve, 0, 2);
    var nativeSlope = Operators.DerivateFunct1D(nativeCurve, "first");
    var nativeAbs = Operators.AbsFunct1D(Operators.CreateFunct1DPairs(new[] { 0.0, 2.0 }, new[] { -1.0, 1.0 }));
    var nativeBox = new Region(40, 30, new[] { 8, 9, 10 }, new[] { 6, 6, 6 }, new[] { 5, 5, 5 });
    var nativePr = Operators.DistancePr(nativeBox, new[] { 0.0, 9.0 }, new[] { 0.0, 7.0 });
    var nativeRr = Operators.DistanceRr(nativeBox, new Region(40, 30, new[] { 8, 9, 10 }, new[] { 20, 20, 20 }, new[] { 4, 4, 4 }));
    var nativeHits = Operators.IntersectionLineContourXld(new[] { new[] { new EdgePoint(0, 0), new EdgePoint(10, 10), new EdgePoint(0, 20) } }, 5, -5, 5, 25);
    NativeCore.UseNative = previous;
    double worst = 0;
    worst = Math.Max(worst, Math.Abs(nativePoint.Hits[0].Column - managedPoint.Hits[0].Column));
    worst = Math.Max(worst, Math.Abs(nativePoint.Hits[0].Amplitude - managedPoint.Hits[0].Amplitude));
    worst = Math.Max(worst, Math.Abs(nativeLine.Row1 - managedLine.Row1));
    worst = Math.Max(worst, Math.Abs(nativeLine.Angle - managedLine.Angle));
    worst = Math.Max(worst, Math.Abs(nativeCircle.Row - managedCircle.Row));
    worst = Math.Max(worst, Math.Abs(nativeCircle.Radius - managedCircle.Radius));
    worst = Math.Max(worst, Math.Abs(nativeRect.Row - managedRect.Row));
    worst = Math.Max(worst, Math.Abs(nativeRect.Length1 - managedRect.Length1));
    worst = Math.Max(worst, Math.Abs(nativeWedge.Row - managedWedge.Row));
    worst = Math.Max(worst, Math.Abs(nativeWedge.AngleExtent - managedWedge.AngleExtent));
    worst = Math.Max(worst, Math.Abs(nativePoly.Rows[0] - managedPoly.Rows[0]));
    worst = Math.Max(worst, Math.Abs(nativeStep.Hits[0].Column - managedStep.Hits[0].Column));
    worst = Math.Max(worst, Math.Abs(nativePp - managedPp));
    worst = Math.Max(worst, Math.Abs(nativePl - managedPl));
    worst = Math.Max(worst, Math.Abs(nativePs - managedPs));
    worst = Math.Max(worst, Math.Abs(nativeLr - managedLr));
    worst = Math.Max(worst, Math.Abs(nativeSr - managedSr));
    worst = Math.Max(worst, Math.Abs(nativeLc - managedLc));
    worst = Math.Max(worst, Math.Abs(nativeSc - managedSc));
    worst = Math.Max(worst, Math.Abs(nativeSs - managedSs));
    worst = Math.Max(worst, Math.Abs(nativeFoot.Row - managedFoot.Row));
    worst = Math.Max(worst, Math.Abs(nativeFoot.Column - managedFoot.Column));
    worst = Math.Max(worst, Math.Abs(nativePc - managedPc));
    worst = Math.Max(worst, Math.Abs(nativeAngle - managedAngle));
    worst = Math.Max(worst, Math.Abs(nativeHit.Row - managedHit.Row));
    worst = Math.Max(worst, Math.Abs(nativeHit.Column - managedHit.Column));
    worst = Math.Max(worst, Math.Abs(nativeLx - managedLx));
    worst = Math.Max(worst, Math.Abs(nativePhi - managedPhi));
    worst = Math.Max(worst, Math.Abs(nativePlace.RowCenter - managedPlace.RowCenter));
    worst = Math.Max(worst, Math.Abs(nativePlace.Length - managedPlace.Length));
    worst = Math.Max(worst, Math.Abs(nativePlace.Phi - managedPlace.Phi));
    worst = Math.Max(worst, Math.Abs(nativeCross.Row - managedCross.Row));
    worst = Math.Max(worst, Math.Abs(nativeCross.Column - managedCross.Column));
    worst = Math.Max(worst, Math.Abs(nativeLines.Column - managedLines.Column));
    worst = Math.Max(worst, Math.Abs(nativeSegLine.Column - managedSegLine.Column));
    worst = Math.Max(worst, Math.Abs(nativeLineCircle.Columns[0] - managedLineCircle.Columns[0]));
    worst = Math.Max(worst, Math.Abs(nativeLineCircle.Columns[1] - managedLineCircle.Columns[1]));
    worst = Math.Max(worst, Math.Abs(nativeSl - managedSl));
    worst = Math.Max(worst, Math.Abs(nativeCircles.Rows[0] - managedCircles.Rows[0]));
    worst = Math.Max(worst, Math.Abs(nativeCircles.Rows[1] - managedCircles.Rows[1]));
    worst = Math.Max(worst, Math.Abs(nativeSegCircle.Columns[0] - managedSegCircle.Columns[0]));
    if (nativePos.Rows.Length != managedPos.Rows.Length || nativeNearest.Rows.Length != managedNearest.Rows.Length || nativeBicubic.Rows.Length != managedBicubic.Rows.Length)
        throw new InvalidOperationException("原生與 C# 的 measure_pos 邊緣數不同");
    worst = Math.Max(worst, Math.Abs(nativePos.Columns[0] - managedPos.Columns[0]));
    worst = Math.Max(worst, Math.Abs(nativePos.Amplitudes[0] - managedPos.Amplitudes[0]));
    worst = Math.Max(worst, Math.Abs(nativeNearest.Columns[0] - managedNearest.Columns[0]));
    worst = Math.Max(worst, Math.Abs(nativeNearest.Amplitudes[0] - managedNearest.Amplitudes[0]));
    worst = Math.Max(worst, Math.Abs(nativeBicubic.Columns[0] - managedBicubic.Columns[0]));
    worst = Math.Max(worst, Math.Abs(nativeBicubic.Amplitudes[0] - managedBicubic.Amplitudes[0]));
    if (nativePairs.RowFirst.Length != managedPairs.RowFirst.Length || nativeLineParam.Length != managedLineParam.Length || nativeContour[0].Length != managedContour[0].Length)
        throw new InvalidOperationException("原生與 C# 的成對量測或計量結果長度不同");
    for (int i = 0; i < nativePairs.RowFirst.Length; i++)
    {
        worst = Math.Max(worst, Math.Abs(nativePairs.ColumnFirst[i] - managedPairs.ColumnFirst[i]));
        worst = Math.Max(worst, Math.Abs(nativePairs.IntraDistance[i] - managedPairs.IntraDistance[i]));
        worst = Math.Max(worst, Math.Abs(nativePairs.InterDistance[i] - managedPairs.InterDistance[i]));
    }
    for (int i = 0; i < nativeLineParam.Length; i++)
        worst = Math.Max(worst, Math.Abs(nativeLineParam[i] - managedLineParam[i]));
    worst = Math.Max(worst, Math.Abs(nativeContour[0][0].Row - managedContour[0][0].Row));
    worst = Math.Max(worst, Math.Abs(nativeContour[0][^1].Column - managedContour[0][^1].Column));
    if (nativeProfile.Length != managedProfile.Length || nativeArcProfile.Length != managedArcProfile.Length || nativeThresh.Rows.Length != managedThresh.Rows.Length || nativeArcPos.Rows.Length != managedArcPos.Rows.Length || nativeArcPairs.RowFirst.Length != managedArcPairs.RowFirst.Length || nativeFunct.Length != managedFunct.Length || nativeZeros.Length != managedZeros.Length)
        throw new InvalidOperationException("原生與 C# 的剖面、門檻、圓弧或函數長度不同");
    for (int i = 0; i < nativeProfile.Length; i++)
        worst = Math.Max(worst, ProfileDiff(nativeProfile[i], managedProfile[i]));
    for (int i = 0; i < nativeArcProfile.Length; i++)
        worst = Math.Max(worst, ProfileDiff(nativeArcProfile[i], managedArcProfile[i]));
    for (int i = 0; i < nativeThresh.Rows.Length; i++)
    {
        worst = Math.Max(worst, Math.Abs(nativeThresh.Rows[i] - managedThresh.Rows[i]));
        worst = Math.Max(worst, Math.Abs(nativeThresh.Columns[i] - managedThresh.Columns[i]));
        worst = Math.Max(worst, Math.Abs(nativeThresh.Distances[i] - managedThresh.Distances[i]));
    }
    for (int i = 0; i < nativeArcPos.Rows.Length; i++)
    {
        worst = Math.Max(worst, Math.Abs(nativeArcPos.Rows[i] - managedArcPos.Rows[i]));
        worst = Math.Max(worst, Math.Abs(nativeArcPos.Columns[i] - managedArcPos.Columns[i]));
        worst = Math.Max(worst, Math.Abs(nativeArcPos.Amplitudes[i] - managedArcPos.Amplitudes[i]));
    }
    for (int i = 0; i < nativeArcPairs.RowFirst.Length; i++)
    {
        worst = Math.Max(worst, Math.Abs(nativeArcPairs.ColumnFirst[i] - managedArcPairs.ColumnFirst[i]));
        worst = Math.Max(worst, Math.Abs(nativeArcPairs.IntraDistance[i] - managedArcPairs.IntraDistance[i]));
    }
    for (int i = 0; i < nativeFunct.Length; i++)
        worst = Math.Max(worst, Math.Abs(nativeFunct[i] - managedFunct[i]));
    for (int i = 0; i < nativeZeros.Length; i++)
        worst = Math.Max(worst, Math.Abs(nativeZeros[i] - managedZeros[i]));
    worst = Math.Max(worst, Math.Abs(nativeIntegral - managedIntegral));
    worst = Math.Max(worst, Math.Abs(nativeSlope.Y[0] - managedSlope.Y[0]));
    if (nativeAbs.X.Length != managedAbs.X.Length || nativePr.Min.Length != managedPr.Min.Length || nativeHits.Rows.Length != managedHits.Rows.Length)
        throw new InvalidOperationException("原生與 C# 的函數、距離或交點長度不同");
    for (int i = 0; i < nativeAbs.X.Length; i++)
        worst = Math.Max(worst, Math.Abs(nativeAbs.X[i] - managedAbs.X[i]));
    for (int i = 0; i < nativePr.Min.Length; i++)
    {
        worst = Math.Max(worst, Math.Abs(nativePr.Min[i] - managedPr.Min[i]));
        worst = Math.Max(worst, Math.Abs(nativePr.Max[i] - managedPr.Max[i]));
    }
    worst = Math.Max(worst, Math.Abs(nativeRr.Min - managedRr.Min));
    worst = Math.Max(worst, Math.Abs(nativeRr.Max - managedRr.Max));
    for (int i = 0; i < nativeHits.Rows.Length; i++)
    {
        worst = Math.Max(worst, Math.Abs(nativeHits.Rows[i] - managedHits.Rows[i]));
        worst = Math.Max(worst, Math.Abs(nativeHits.Columns[i] - managedHits.Columns[i]));
    }
    if (nativeLine.Used != managedLine.Used || nativeCircle.Used != managedCircle.Used || nativeRect.Used != managedRect.Used || nativeWedge.Used != managedWedge.Used || nativePoly.Used != managedPoly.Used)
        throw new InvalidOperationException("原生與 C# 的擬合點數不同");
    if (worst > 1e-8)
        throw new InvalidOperationException($"量測原生與 C# 差 {worst}");
    return worst;
}

static double ProfileDiff(double left, double right)
{
    if (double.IsNaN(left) && double.IsNaN(right))
        return 0;
    return Math.Abs(left - right);
}

static void ExpectGaugeNear(string name, double actual, double expected, double tol)
{
    if (Math.Abs(actual - expected) > tol)
        throw new InvalidOperationException($"{name} 得到 {actual}，預期 {expected} ± {tol}");
}

static void ExpectGaugeThrow(Action action, string part)
{
    try
    {
        action();
    }
    catch (Exception ex) when (ex is InvalidOperationException or ArgumentException or ArgumentOutOfRangeException)
    {
        if (ex.Message.Contains(part, StringComparison.Ordinal))
            return;
        throw new InvalidOperationException($"錯誤訊息沒有「{part}」：{ex.Message}");
    }
    throw new InvalidOperationException("應該失敗：" + part);
}

sealed class CompareFile
{
    public Case[]? Cases { get; set; }
    public Op[]? Ops { get; set; }
}

sealed class Op
{
    [JsonPropertyName("op")]
    public string? Kind { get; set; }
    public string? Name { get; set; }
    public string? Mode { get; set; }
    public string? Feature { get; set; }
    public int Width { get; set; }
    public int Height { get; set; }
    public int Channels { get; set; }
    public double Distance { get; set; }
    public int KernelWidth { get; set; }
    public int KernelHeight { get; set; }
    public int Row { get; set; }
    public int Column { get; set; }
    public int Row1 { get; set; }
    public int Column1 { get; set; }
    public int Row2 { get; set; }
    public int Column2 { get; set; }
    public double Minimum { get; set; }
    public double Maximum { get; set; }
    public string? Pixels { get; set; }
    public int[][]? Runs { get; set; }
    public int[][]? Second { get; set; }
    public string? Display { get; set; }
    public int Min { get; set; }
    public int Max { get; set; }
    public int Gray { get; set; }
    public int[][]? Left { get; set; }
    public int[][]? Right { get; set; }
    public int[][]? Out { get; set; }
    public int[][][]? Objects { get; set; }
    public int[][][]? Components { get; set; }
    public int[]? Kept { get; set; }
    public int[]? Values { get; set; }
    public int[][]? Rects { get; set; }
    public double[]? Means { get; set; }
    public double[]? Deviations { get; set; }
}

sealed class Case
{
    public string? Path { get; set; }
    public int Width { get; set; }
    public int Height { get; set; }
    public int Channels { get; set; }
    public string? Pixels { get; set; }
    public int Min { get; set; }
    public int Max { get; set; }
    public int[][]? Threshold { get; set; }
    public int[][][]? Components { get; set; }
    public int Count { get; set; }
    public double[][]? Centers { get; set; }
}

// OpenCV 5 calcOpticalFlowFarneback 量化結果，參數與 optical_flow_mg 相同。
static class OpticalFlowRefs
{
    public const string Spot = "FBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU";
    public const string SpotMoved = "FBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU";
    public const string SpotWarp = "AAAAABQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NwUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3NzcFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQUFBQU3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFNzc3Nzc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBTc3Nzc3Nzc3Nzc3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU3BQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUAAAAABQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQAAAAAFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFAAAAAAUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU";
    public const string SpotMoveRow = "gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA";
    public const string SpotMoveCol = "gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGCgoKCgoKCgoKCgoKCgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGCg4ODhISEhISEhISEhISEhISEhISEhISEg4ODgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIOAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIOBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICCg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISDgoCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISDgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgoCAgICAgICAgICAgICAgICAgICAgICAgICAgICAg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISDgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgICAgICAg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIKAgICAgICAgICAgICAgICAgICAgICAgICAgIOEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIOAgICAgICAgICAgICAgICAgICAgICAgICBhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIGAgICAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgoCAgICAgICAgICAgICAgICAgICAgICAg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISCgICAgICAgICAgICAgICAgICAgICAgICDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIOAgICAgICAgICAgICAgICAgICAgICAgIOEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4CAgICAgICAgICAgICAgICAgICAgICBhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgICAgICAgICAgICAgICAgICAgICAgIGEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIGAgICAgICAgICAgICAgICAgICAgICChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgYCAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIGAgICAgICAgICAgICAgICAgICAgICChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgYCAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISCgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIKAgICAgICAgICAgICAgICAgICAgICChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgoCAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISCgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIKAgICAgICAgICAgICAgICAgICAgICChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgoCAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISCgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIGAgICAgICAgICAgICAgICAgICAgICChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgYCAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIGAgICAgICAgICAgICAgICAgICAgICChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgYCAgICAgICAgICAgICAgICAgICAgIGEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgYSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhICAgICAgICAgICAgICAgICAgICAgICAg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISDgICAgICAgICAgICAgICAgICAgICAgICDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIOAgICAgICAgICAgICAgICAgICAgICAgIOEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgoCAgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISCgICAgICAgICAgICAgICAgICAgICAgICBhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIGAgICAgICAgICAgICAgICAgICAgICAgICDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISDgICAgICAgICAgICAgICAgICAgICAgICAgICDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgoCAgICAgICAgICAgICAgICAgICAgICAgICAgIGEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgICAgICAgIOEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISCgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYOEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4GAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgoOEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4KAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4GAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIOAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgoODg4SEhISEhISEhISEhISEhISEhISEhIODg4KBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYKCgoKCgoKCgoKCgoKBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA";
    public const string SpotWarpRow = "gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYKBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGCgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYKBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYKBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICCgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH5+f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf35/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAfn+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/fn5/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/fn+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA";
    public const string SpotWarpCol = "gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGCgoKCgoKCgoKCgoKCgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGCg4ODhISEhISEhISEhISEhISEhISEhISEg4ODgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGDg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIOAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgoOEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIOBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGCgoKDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISDgoCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgoODhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgoOEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISDgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgoODhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIKDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgoCAgICAgICAgICAgICAgICAgICAgICAgICAgICBg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISDgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgICAgICBgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIKAgICAgICAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIOAgICAgICAgICAgICAgICAgICAgICAgICBhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIGAgICAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgoCAgICAgICAgICAgICAgICAgICAgICAg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISCgICAgICAgICAgICAgICAgICAgICAgICDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIOAgICAgICAgICAgICAgICAgICAgICAgIOEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4CAgICAgICAgICAgICAgICAgICAgICBhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgICAgICAgICAgICAgICAgICAgICAgIGEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIGAgICAgICAgICAgICAgICAgICAgICChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgYCAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIGAgICAgICAgICAgICAgICAgICAgICChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgYCAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISCgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIKAgICAgICAgICAgICAgICAgICAgICChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgoCAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISCgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIKAgICAgICAgICAgICAgICAgICAgICChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgoCAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISCgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIGAgICAgICAgICAgICAgICAgICAgICChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgYCAgICAgICAgICAgICAgICAgICAgIKEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIGAgICAgICAgICAgICAgICAgICAgICChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgYCAgICAgICAgICAgICAgICAgICAgIGEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgYSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhICAgICAgICAgICAgICAgICAgICAgICAg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISDgICAgICAgICAgICAgICAgICAgICAgICDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIOAgICAgICAgICAgICAgICAgICAgICAgIOEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgoCAgICAgICAgICAgICAgICAgICAgICAgoSEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISCgICAgICAgICAgICAgICAgICAgICAgICBhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIGAgICAgICAgICAgICAgICAgICAgICAgICChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISDgICAgICAgICAgICAgICAgICAgICAgICAgIGChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEgoCAgICAgICAgICAgICAgICAgICAgICAgICAgIGDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgICAgICAgYOEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgoOEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISCgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgoODhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYKDhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4GAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYOEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgoODhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgoKDg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4KAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGChISEhISEhISEhISEhISEhISEhISEhISEhISEhISEhISEg4GAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGDg4SEhISEhISEhISEhISEhISEhISEhISEhISEhISEhIOAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgoODg4SEhISEhISEhISEhISEhISEhISEhIODg4KBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYKCgoKCgoKCgoKCgoKBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA";
    public const string SpotWarpScaleRow = "gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA";
    public const string SpotWarpScaleCol = "gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgYGBgYGBgYGBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoCAgICAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICAgICAgICAgICAgICAgICCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICAgIKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoCAgICAgICAgICAgICAgICAgICAgICAgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgICAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKAgICAgICAgICAgICAgICAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICAgICAgICAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICAgICAgICAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICAgICAgICAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICAgICAgICAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICAgICAgICAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKAgICAgICAgICAgICAgICAgICAgICAgIKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoCAgICAgICAgICAgICAgICAgICAgICAgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgICAgICAgICAgICAgICAgICAgICAgICCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICAgICAgICAgICAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoCAgICAgICAgICAgICAgICAgICAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICAgICAgICAgICAgICAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYGBgYGBgYGBgYGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA";
    public const string Pyramid = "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";
    public const string PyramidRot = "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";
    public const string PyrHRow = "gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgYGBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgYGBgYGBgoKAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgYGBgYGBgX9/f39/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/f39/f3+AgH+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/f39/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBf39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYB/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYCAgH9/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgICAgICAgIB/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgYGBf39/f39/f39/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYGBgYGBgYF/f39/f39/f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgYGBgYGBgX9/f39/f39/f39/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/f39/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/f39/f4CAgH+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/f39/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39/f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/f39/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH5/f39/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAfn9/f39/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB+f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIF/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGAgH+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgYGBgYCAgICAgICAgIB/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgICAgICAgICAgH9/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA";
    public const string PyrHCol = "gYGBgYGBgYKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICBgoKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYKCgoKCgoKBgICAgICAgICAgICAgICAgICAgICAgICAgICBgoKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICAgIGBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgIGBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYKCgoKCgoKBgICAgICAgICAgICAgICAgICAgIGBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoKBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgoKCgoKCgoGAgICAgICAgICAgICAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYKCgoKCgoKCgYCAgICAgICAgICAgICAgYGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIKCgoKCgoKCgoKCgoKBgICAgICAgICAgICAgYGCgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICAgICAgICAgICBgYGAgICAgICAgICAgICAgoKCgoODg4ODg4OCgoGAgICAgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYCAgICAgICAgICAgIGBgoKCgoCAgICAgICAgICAgICDg4ODg4ODg4ODg4OCgYCAgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoKBgICAgICAgICAgIGCg4ODg4KCgoGBgYGBgYGBgYGBgYODg4ODg4ODg4ODgoKBgICAgICAgYKCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KCgYCAgICAgICAgIGCg4ODg4ODg4KCgoKCgoKCgoKCgoKCg4ODg4ODg4ODg4OCgoGAgICBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgoKBgICAgICAgIGCgoODg4ODg4ODg4KCgoKCgoKCgoKCgoKDg4ODg4ODg4ODgoKDgoKBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYCAgICAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KCgoODg4ODg4ODg4ODhISDgoKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4GAgICAgICAgIKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCg4ODg4ODg4OEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgICAgICAgYGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KDg4ODg4OEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoSEhISEhISEhISEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGBgICAgICAgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OChISEhISEhISEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KAgICAgICBgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KEhYWEhISEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoWFhYSEhISEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYGAgICAgICCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OChYWFhISEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoCAgICAgIGBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KFhYWEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYCAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoWFhISEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgYCAgICAgIKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OChYWEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgICAgICAgYGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KFhYSEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoWFhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGBgICAgICAgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OChYWEhISEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KAgICAgICBgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KFhYSEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4WFhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYGAgICAgICCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODhYWEhISEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoCAgICAgIGBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OFhYSEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYCAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4WFhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgYCAgICAgIKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODhYWEhISEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgICAgICAgYGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OFhYSEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4WEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGBgICAgICAgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgoKChYSEhISEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KAgICAgICBgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICFhISEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoKBgICAgIWEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYGAgICAgICCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgoKBgICAgICAhISEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoCAgICAgIGBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgYGAgICAgICAgICEhISEhISEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYCAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoKAgICAgICAgICAgISEhISEhISEhISDg4ODg4ODg4ODg4ODg4ODg4KBgYCAgICAgIKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICAgICAgICAhISEhISEhISEhISDg4ODg4ODg4ODg4ODg4OCgICAgICAgYGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYGAgICAgICAgICAgICAgICFhISEhISEhISEhISDg4ODg4ODg4ODg4KBgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoCAgICAgICAgICAgICAgICAgIWFhYWEhISEhISEhISDg4ODg4ODgoGBgICAgICAgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYCAgICAgICAgICAgICAgICAgIGBhYWFhYWFhYWEhISEhIODg4ODg4KAgICAgICBgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgYCAgICAgIKCgoGBgYGBgYGBgYGBgYGFhYWFhYWFhYWFhYSEg4ODgoGAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgICAgICAgYGCg4OCgoKCgoKCgoKCgoKCgoaGhoWFhYWFhYWFhISDgYGAgICAgICCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgICAgICAgYKDg4ODg4OCgoKCgoKCgoKCgoKChoaGhoWFhYWFhYWEhIKAgICAgIGBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGBgICAgICAgoODg4ODg4ODg4ODg4ODg4ODg4ODg4OGhYWFhYWFhISEhIODgYCAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KAgICAgICBgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4WFhYWEhISDg4OCgoOCgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODhYWFhYSEhIODhISEhIOCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYGAgICAgICCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OFhYWFhISEhIWFhYSEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoCAgICAgIGBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4WFhYWFhYWFhYWFhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYCAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODhYWFhYaGhYWFhYSEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgYCAgICAgIKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OGhoaGhoaFhYWEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgICAgICAgYGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4aGhoaFhYWFhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODhoaGhYWFhISEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGBgICAgICAgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OGhoWFhYSEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KAgICAgICBgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4aFhYWEhISEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODhYWFhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYGAgICAgICCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OFhYSEhISEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoCAgICAgIGBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4WFhISEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYCAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODhYWEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgYCAgICAgIKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OFhYSEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgICAgICAgYGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4WEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODhYSEhISEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGBgICAgICAgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OFhISEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KAgICAgICBgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4WEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODhYSEhISEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYGAgICAgICCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OFhISEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoCAgICAgIGBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4WEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYCAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OChISEhISEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgYCAgICAgIKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoKCgoGEhISEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgICAgICAgYGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgICAgISEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KCgYCAgICAhISEhISEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGBgICAgICAgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoKCgYCAgICAgICEhISEhISEhIODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KAgICAgICBgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4GBgICAgICAgICAgISEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KCgICAgICAgICAgICAhISEhISEhISEhISEg4ODg4ODg4ODg4ODg4OCgYGAgICAgICCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgICAgICAgICAgICAgICEhISEhISEhISEhISEg4ODg4ODg4ODg4ODgoCAgICAgIGBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGBgICAgICAgICAgICAgICAgISEhISEhISEhISEhISDg4ODg4ODg4OCgYCAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KAgICAgICAgICAgICAgICAgICAhISEhISEhISEhISEhIODg4ODg4KBgYCAgICAgIGCgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICAgIGBgYGBgYGBgYGBgYGEhISEhISEhISEhISEg4ODg4OCgICAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYGAgICAgICBgoKCgoKCgoKCgoKCgoKCgoSEhISEhISEhISEhISDg4OCgYCAgICAgICCgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICBgoODg4OCgoKCgoKCgoKCgoKChISEhISEhISEhISEhIOBgYCAgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICAgIGCg4ODg4ODg4ODg4OCgoKCgoKDhISEhISEhISEhISEgoCAgICAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYGAgICAgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OBgICAgICAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYGAgICAgICAgICAgICCgoODg4ODg4ODg4ODg4ODg4ODgoKCg4ODg4ODg4KCgoGAgICAgICAgICAgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYCAgICAgICAgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4OCgoKCgoKCgoKCg4KCgYCAgICAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KCgYCAgICAgICAgICAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4KCgoKCgoKCgoODg4KBgICAgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgYCAgICAgICAgICAgICAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODgoKCgoKCgoKCgoODgoGAgICAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgYCAgICAgICAgICAgICAgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4OCgoKCgoKCgoKCg4OCgYCAgICAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgICAgICAgICAgICAgICAgICAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4KCgoKCgoKCgoKCg4KBgICAgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KBgICAgICAgICAgICAgICAgICAgICAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODgoKCgoKCgoKCgoKCgoGAgICAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4OCgoKCgoKCgoKCgoKCgYCAgICAgICAgIGCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4OCgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgoODg4ODg4ODg4ODg4ODg4ODg4KCgoKCgoKCgoKCgoKBgICAgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYKDg4ODg4ODg4ODg4ODg4ODg4OD";
    public const string PyrVRow = "gICAgICAgICAgICAgICAgICAgICAgICBgoKCgoODg4ODhISEhISEhISEhISEhISEhISEg4ODgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCg4ODg4ODg4ODg4ODg4OCgoCAgICAgICBgoKCg4ODg4ODhISEhISEhISEg4OAgICAgICAgICAgICAgICAgICAgICAgIGBgoKCg4ODg4OEhISEhISEhISEhISEg4ODg4ODgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKDg4ODg4ODg4ODg4ODg4KBgICAgICAgIGCgoKDg4ODg4OEhISEhISEg4ODg4CAgICAgICAgICAgICAgICAgICAgICAgYGCgoKDg4ODg4OEhISEg4SEhIWEhIODgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKDg4ODg4ODg4ODg4ODgoGAgICAgICAgYKCgoODg4ODg4SEhISEhIODg4ODgICAgICAgICAgICAgICAgICAgICAgICAgYKCgoKDg4ODg4ODhISEhISEhISDgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKDg4ODg4ODg4ODg4OCgYCAgICAgICBgoKCgoODg4ODg4SDg4ODg4ODg4KAgICAgICAgICAgICAgICAgICAgICAgICBgoKCgoKDg4ODg4SEhISDg4ODg4KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoODg4ODg4ODg4ODg4KBgICAgICAgIGCgoKCg4ODg4ODg4ODg4ODg4OCgoCAgICAgICAgICAgICAgICAgICAgICAgIGCgoKCgoKDg4SEhISEg4OCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoODg4ODg4ODg4ODgoGAgICAgICAgYGCgoKDg4ODg4ODg4ODg4ODgoKCgIGBgYGBgYGAgICAgICAgICAgICAgICAgYKCgoKDg4ODhISEhIODgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCg4ODg4ODg4ODg4OCgYCAgICAgICAgYKCgoKDg4ODg4ODg4OCgoKCgoKBgYGBgYGBgYGAgICAgICAgICAgICAgICBgoKCg4ODg4ODg4ODg4KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCg4ODg4ODg4ODgoKBgICAgICAgICBgoKCg4ODg4ODg4ODg4KCgoKCgoGBgYGBgYGBgYGAgICAgICAgICAgICAgYGCg4ODg4ODg4KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKDg4ODg4ODg4OCgoGAgICAgICAgIGCgoODg4ODg4ODg4ODg4KCgoKCgYGBgYGBgYGBgYGAgICAgICAgICAgYKCg4ODg4ODg4KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoODg4ODg4ODg4KBgICAgICAgICBgoODg4ODg4ODg4ODg4KCgoKCgoKBgYGBgYGBgYGBgYGAgICAgICAgYKDg4ODg4ODg4OCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoODg4ODg4OCgoGAgICAgIGCg4ODg4ODg4ODg4OCgoKCgoKCgoKCgoGBgYGBgYGBgYGBgYCAgICBgYKDg4ODg4ODgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCg4ODg4ODg4KCgYCAgIGCg4ODg4ODg4ODg4KCgoKCgoKCgoKCgoKCgYGBgYGBgYGBgYGBgYCBgoODg4ODg4ODg4KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCg4ODg4ODgoKBgIGCg4ODg4ODg4KCgoKCgoKCgoKCgoKCgoKCgoKAgICAgICAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoCAgICAgICAgICAgYGBgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgICAgICBgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgICAgICAgICAgIGBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgYGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoCAgICAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgICAgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgIKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgICAgICAgICCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgICAgICAgICAgIKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICAgICAgICAgICCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgIKCgoKCgoKCgoKCgoKCgoKCgoKCgYGAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgYGBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgICAgICAgIGCgoKCgoKCgoODg4ODg4OCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGBgYGBgYGBgICAgICAgICBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKAgICAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoCAgICAgICAgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgICAgICAgICAgICAgYGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKAgICAgICAgICBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoCAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgICAgICBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgICAgICAgIGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGBgIKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGAgICAgICCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgIKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICAgIKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICAgICAgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICAgIKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICAgICAgICCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgIB/f3+AgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGAgICAgICAgICAgICAgICAgIKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgIB/f35+fn+AgYGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgYGBgYGBgYGBgoKCgoKCgoKCgoKCgoKCgoKCgoGBgICAgICAgICAf39/fn5+f4CBgYGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgIGBgYGBgYGBgYGBgYGCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICAgH9/f39/f39/gIGBgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICAgYGBgYGBgYGBgYGBgYGBgYKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICAgICAgIB/f39/f4CAgIGBgYGBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICBgYGBgYGBgYGBgYGBgYGBgoKCgoKCgoKBgYGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICAgICAgIGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgYGBgYGBgYGBgYGBgYGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgICAgICAgICAgICAgICAgICBgYGBgYGBgYGBgYGBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgICAgICAgICAgICAgICAgICAgIGBgYGBgYGBgYGBgYGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYCAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgYGBgYGBgYGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgYGBgYGBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgYGBgYGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgYGBgYGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgYGBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYGBgYGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgYGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYGB";
    public const string PyrVCol = "gICAgICAgICAgICAgICAgICAgICAgICBgYGBgIB/f39/fn5+fn5+fn5+fn18e3p6ent7fX9/f39/f3+AgICAgICAgICAgICAgICAgICAgICAgH9/f39/f39+fn9/f4CAgICBgYGAgICAgICBgYGBgYCAgICAf39/f39/f39/f3+AgICAgICAgICAgICAgICAgICAgICAgIGBgYGAgH9/f39+fn5+fn5+fn18e3x8fH1+fn5/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/f35+f39/gICAgIGBgICAgICAgIGBgYGBgICAgIB/f39/f39/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgYGBgICAf39/f39+fn5+fn18e3t7fX5+f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39/fn5/f3+AgICAgYGAgICAgICAgYGBgYGAgICAgH9/f39/f39/f39/gICAgICAgICAgICAgICAgICAgICAgICBgYGAgIB/f39/f35+fXx8e3x8fH1+f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/f39+fn9/f4CAgICBgYCAgICAgICBgYGBgYCAgICAf39/f39/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgIGBgYCAgH9/f39+fnx7e3x9fn5+f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/f35+f39/f4CAgIGBgICAgICAgIGBgYGBgICAgICAf39/f39/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgYGBgICAf39/fn18e3t9fn5/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/fn5/f39/gICAgYGAgICAgICAgYGBgYGAgICAgIB/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGAgH9/fn18fHx8fX5/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39+fn5/f3+AgICAgYCAgICAgICBgYGBgICAgICAf39/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICBgIB/fn59fX1+fn5+f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/f35+fn9/f4CAgICAgICAgICAgICBgYGAgH9/f35+fn5+f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgIB/fn5+fn5+f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/fn5+f39/f4CAgICAgICAgICAgIGAgH9+fn5+fn5+fn5/f39/f3+AgICAgICAgICAgICAgICAgICAgICAf39+fn5+fn5+fn9/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/fn5/f39/gICAgICAgICAgIB/f35+fn5+fn5+fn9/f39/f39/gICAgICAgICAgICAgICAgICAgICAf39+fn5+fn5/f39/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39+fn5/f39/gICAgICAgH9+fn19fn5+fn5/f39/f39/f3+AgICAgICAgICAgICAgICAgICAgIB/f35+fn5+fn5/f39/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f35+fn5/f3+AgICAgH9+fn5+fX5+fn9/f39/f39/gICAgICAgICAgICAgICAgICAgICAgIB/fn19fX1+fn5+f39/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/fn5+fn9/f4CAgH9+fn5+fn5+f39/f39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgICAgICBgYGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/fn5+fn6AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGDhYaFgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGDhoiIiIiEgoGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYGBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGChIWHiIiIiIWCgoGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgYGCgoKCgoKAgICAgICAgICAgICAgICAgICAgICAgICAgICBg4WGhoeHh4iHhYOCgoKBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICCgoODg4ODg4ODg4ODg4ODg4CAgICAgICAgICAgICAgICBgICAgICAgIGBg4SEhYWFhoaGhoaFhIODg4KCgYGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGAgICAgICBg4SFhYSEhISEhISEhISEhISEgICAgICAgICAgICAgYGAgICAgICAgICAgYKDhISFhYWFhoaGhoWEg4ODgoKBgYGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGAgICAgICAgIKEhIWFhYWFhYWFhYWFhYWFhYWAgICAgICAgICAgICAgICAgICAgICAgICBg4SEhIWFhYWFhYWFhYSEg4OCgoKBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGCgYGAgICAgICAgICBgoSFhYWFhYWFhYWFhYWFhYWFhYCAgICAgICAgICAgICAgICAgICAgICAgYKDhISEhYWFhYWFhYWFhISDg4OCgoGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGAgICAgICAgICAgIGDhYWFhYWFhYWFhYWFhYWFhYWFgICAgICAgICAgICAgICAgICAgICAgICBgoOEhISFhYWFhYWFhYWEhISDg4KCgoGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYGAgICAgICAgICAgICAgYOFhYWFhYWFhYWFhYWFhYWFhYWAgICAgICAgICAgICAgICAgICAgICAgIGChISEhIWFhYWFhYWFhYSEhIODgoKCgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgoKCgYCAgICAgICAgICAgICAgICBhIWFhYWFhYWFhYWFhYWFhYWFhYCAgICAgICAgICAgICAgICAgICAgICAgYOEhISEhYWFhYWFhYWFhISEhIODgoKBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGCgYCAgICAgICAgICAgICAgICAgIKEhYWFhYaFhYWFhYWFhYWFhYWFgICAgICAgICAgICAgICAgICAgICAgICBg4SEhIWFhYWFhYWFhYWEhISEg4OCgoGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYKCgYCAgICAgICAgICAgICAgICAgICAgoSGhoaGhoaGhoaGhYWFhYWFhYWAgICAgICAgICAgICAgICAgICAgICAgIKDhISEhYWFhYWFhYWFhYSEhISDg4KCgoGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGDg4KBgICAgICAgICAgICAgICAgICAgICAgICChYaGhoaGhoaGhoaGhoaGhoaGhoCAgICAgICAgICAgICAgICAgICAgICBgoOEhISFhYWFhYWFhYWFhISEhIODg4KCgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgoKBgICAgICAgICAgICAgICAgICAgICAgICAgYKFhoaGhoaGhoaGhoaGhoaGhoaGgICAgICAgICAgICAgICAgICAgICAgIGCg4SEhIWFhYWFhYWFhYWEhISEg4ODgoKBgYGAgICAgICAgICAgICAgICAgICAgICAgICBgYGCgoKBgICAgICAgICAgICAgICAgICAgICAgICAgICBg4WGhoaGhoaGhoaGhoaGhoaGhoaAgICAgICAgICAgICAgICAgICAgICAgYKDhISEhYWFhYWFhYWFhYSEhISDg4OCgoGBgYCAgICAgICAgICAgICAgICAgICAgICAgYODgoGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGDhYaGhoaGhoaGhoaGhoaGhoaGhoCAgICAgICAgICAgICAgICAgICAgICBgoOEhISFhYWFhYWFhYWFhISEhIODg4KCgoGBgICAgICAgICAgICAgICAgICAgICBgYGCgoGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYOFhoaGhoaGhoaGhoaGhoaGhoaG";
    public const string RotRow = "gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf4CAgICAgH9/f39/f39/f39/gICAgICAgICBgYGBgYGBgYGBgYGBgYGBgYGBgICAgIGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/gICAgICAgH9/f39/f39/gICAgICAgICAgICBgYGBgYGBgYGBgYGBgYGBgYGAgICAgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/gICAgICAgICAgICAf4CAf3+AgICAgICAgICAgIGBgYGBgYGBgYGBgYGBgYGBgYCAgICBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f3+AgICAgICAgICAgYGBgYGBgYGBgYGBgYGBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgYGBgYGBgYGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYCAgICAgYGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYGBgYGBgYGBgYGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGBgYGBgYGAgICBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgYGBgYGBgYGBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgH9/fn5+fn19fX19fX2AgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgYGBgYGBgYGBgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgYGBgYGBgYGBgYGAgICAgICAgICAgICAgICAgICAgICAgIB/fX19fX19fX19fHx8fICAgICAgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgYGBgYGBgYGBgYGBgYGAgICAgYCAgICAgICAgICAgICAgICAgICAgIGBgYGBgYGBgoKBgYGBgYGBgYCAgICAgICAgICAgICAgICAgICAgICAf318fHx9fX19fX19fX19gICAgICAgICAgICAgICAgICAgICAgIGBgYKCgoKCgYGBgYGBgYGBgYGBgYGBgYCAgICBgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgYGCgoGBgYGBgYGBgYCAgICAgICAgICAgICAgICAgIB/f359fHx8fHx8fX19fX19fX2AgICAgICAgICAgICAgICAgICAgIGBgoKCgoKCgoKBgYGBgYGBgYGBgYGBgYGBgYCAgYGBgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgoKCgoGCgoKCgYGBgYCBgICAgICAgICAgICAgH9+fX19fHx8fHx8fHx8fHx9fX19fYCAgICAgICAgICAgICAgICAgIGBgoKCgoKCgoKCgoKBgYGBgYGBgYGBgYGBgYGBgICBgYGAgICAgICAgICAgICAgICAgICAgIGBgYGBgYKCgoKCgoKCgoKCgYGBgYGAgICAgICAgICAgIB9fHx8fHx8fHx8fHx8fHx8fHx8fX19gICAgICAgICAgICAgICAgYGCgoKDg4KCgoKCgoKCgoGBgYGBgYGBgYGBgYGBgYGAgIGBgYCAgICAgICAgICAgICAgICAgICAgYGBgYGBgoKCgoKCgoKCgoKCgYGBgYCAgICAgICAgH9+fnx8fHx8fHx8fHx8fHx8fHx8fHx8fHyAgICAgICAgICAgICAgYGCgoKCgoKCgoKCgoKCgoKCgoGBgYKCgYGBgYGBgYGBgYCAgYGBgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgoKCgoKCgoKCgoKBgICAgICAgICAf359fX18fHx7fHx8fHx8fHx8fHx8fHx8fHx8fICAgICAgICAgICAgIGBgYGCgoKCgoKCgoKCgoKCgoKCgYGBgoKBgYGBgYGBgYGBgICBgYGAgICAgICAgICAgICAgICAgICAgICBgYGBgYGBgoKCgYKCgoKCgYCAgICAgICAf318fHx9fX18fHx8fHx8fHx8fHx8fHx8fHx8fHx8gICAgICAgICAgIGBgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYGCgoKBgYGBgYGBgYGAgIGBgYCAgICAgICAgICAgICAgICAgICAgIGBgYGBgYGCgoKBgYKCgoKBgICAgICAf399fHx8fHx8fXx8fHx8fHx8fHx8fHx8fHx8fHx8fHyAgICAgICAgIGCgoKDg4ODg4KCgoKCgoKCgoKCgoKCgoKBgoKCgoGBgYGBgYGBgYCAgYGBgICAgICAgICAgICAgICAgICAgICAgYGBgYGBgYKCgoKCgoGAgICAgICAf359fX18fHx8fHx8fHx8fHx8fHx8fHx8fHx8fHx8fHx8fICAgICAgYGCgoKCgoODg4ODgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGBgYGBgYGBgICBgYGAgICAgICAgICAgICAgICAf39/f4CAgYGBgYGBgoOCgYGAgICAgIB/fX19fX19fX18fHx8fH18fHx8fHx8fHx8fHx8fHx8fHx8fHx8gICBgYKDg4ODg4KCg4ODg4OCgoKCgoKCgoKCgoKCgoKCgoGCgoKBgYGBgYGBgYGAgIGBgYCAgICAgICAgICAgICAgIB/f39/f4CAgICAgICBgoGAgICAgIB/f319fH19fX19fX18fHx9fX18fHx8fHx8fHx8fHx8fHx8fHx8fHyBgYKDg4ODg4ODg4ODg4ODg4ODgoODg4OCgoKCgoKCgoKCgYKCgoGBgYGBgYGBgYCAgYGBgYCAgICAgICAgICAgICAgH9/f39/f4CAgICAgICAgICAgIB/fn5+fX19fX19fX19fXx8fH19fXx8fHx8fHx8fHx8fHx8fHx8fHx8fIKCg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4KCgoKCgoKCgoKBgoKCgYGBgYGBgYGBgICAgYGBgICAgICAgICAgICAgICAf39/f39/gICAgICAgICAgH9+fX1+fn5+fX19fX19fX19fX19fX19fHx8fHx8fHx8fHx8fHx8fHx8fHx8g4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoKCgoKCgoKCgoGCgoKBgYGBgYGBgYGAgICBgYGAgICAgICAgICAgICAgICAf39/f3+AgICAgICAgIB/fn19fX1+fn59fX19fX19fX19fX19fX19fHx8fHx8fHx8fHx8fHx8fHx8fHyEhISDg4ODg4ODg4ODg4ODg4ODg4ODg4OCgoKCgoKCgoKCgYKCgoGBgYGBgYGBgYGBgYGBgYCAgICAgICAgICAgICAgICAf39/gICAgICAgH9/fn5+fX19fX19fX19fX19fX19fX19fX19fX18fHx8fHx8fHx8fHx8fHx8fHx8fISEhISDg4OEhIODg4ODg4ODg4ODg4ODg4OCgoKCgoKCgoKBgoKCgYGBgYGBgYGBgYCBgYGBgICAgICAgICAgICAgICAgICAgICAgICAgH5+fn5+fn5+fn19fn5+fn19fX19fX19fX19fX19fXx8fHx8fHx8fHx8fHx8fHx8fHx8hISEhIODg4OEg4ODg4ODg4ODg4ODg4ODg4KCgoKCgoKCgoGCgoKBgYGBgYGBgYGBgYGBgYGBgICAgICAgICAf4CAgICAgICAgICAgH9+fn5+fn5+fn5+fn5+fn5+fX19fX19fX19fX19fX19fHx8fHx8fHx8fHx8fHx8fHx8fHyEhISEhIOEhISDg4ODg4ODg4ODg4ODg4ODgoKCgoKCgoKCgYKCgoKBgYGBgYGBgYGBgYGBgYGBgICAgYGBgIB/gICAgICAgICAf39/f35+fn5+fn5+fn5+fn5+fn59fX19fX19fX19fX19fX18fHx8fHx8fHx8fHx8fHx8fHx8fISEhISEhISEhIODg4ODg4ODg4ODg4ODg4OCgoKCgoKCgoKBgoKCgoGBgYGBgYGBgYGBgYGBgYGAgICAgYGBgYCAgICAgICAf35+f39/f35+fn5+fn5+fn5+fn5+fn59fX19fX19fX19fX19fXx8fHx8fHx8fHx8fHx8fHx8fHx8hISEhIODg4SEg4ODg4ODg4ODg4ODg4ODg4KCgoKCgoKCgoGCgoKCgYGBgYGBgYGBgYGBgYGBgYCAgICBgYGAgICAgICAgH9+fn5+f39/fn5+fn5+fn5+fn5+fn5+fn19fX19fX19fX19fX19fHx8fHx8fHx8fHx8fHx8fHx8fHyEhISEg4ODhISDg4ODg4ODg4ODg4ODg4ODgoKCgoKCgoKCgoKCgoKCgYGBgYGBgYGBgYGBgYGBgYCAgICAgICAgICAf4CAf39+fn5/f39+fn5+fn5+fn5+fn5+fn5+fX19fX19fX19fX19fX18fHx8fHx8fHx8fHx8fHx8fHx8fISEhISDg4OEhIODg4ODg4ODg4ODg4ODg4OCgoKCgoKCgoKCgoKCgoKBgYGBgYGBgYGBgYGBgYGBgICAgICAgIB/f39/f4B/f39/f39/f39+fn5+fn5+fn5+fn5+fn59fX19fX19fX19fX19fXx8fHx8fHx8fHx8fHx8fHx8fHx8hISEhIODg4SEg4ODg4ODg4ODg4ODg4ODg4KCgoKCgoKCgoKCgoKCgoGBgYGBgoGBgYGBgYGBgYCAgICAgICAf39/f39/f39/f39/f39/f39+fn5+fn5+fn5+fn5+fn59fX19fX19fX19fX19fHx8fHx8fHx8fHx8fHx8fHx8fHyEhISEg4ODhISDg4ODg4ODg4ODg4ODg4ODgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgYGBgICAgICAgICAgIB/f39/f39/f39/f39/f39/f35+fn5+fn5+fn5+fn5+fn19fX19fX19fX19fX18fHx8fHx8fHx8fHx8fHx8fHx8fISEhISDg4OEhIODg4ODg4ODg4ODg4ODg4OCgoKCgoKCgoKCgoKCgoKCgYGBgoKCgoKAgICAgICAgH9/f4CAgIB/f39/f39/f39/f39/f39/fn5+f39+fn5+fn5+fn5+fX19fX19fX19fX19fX18fHx8fHx8fHx8fHx8fHx8fHx8hISEhIODg4SEg4ODg4ODg4ODg4ODg4ODg4OCgoKCgoKCgoKCgoKCgoKBgYGBgoKBgICAgICAgIB/f39/gICAgH9/f39/f39/f39/f39/f39+fn5/f39+fn5+fn5+fn59fX19fX19fX19fX19fXx8fHx8fHx8fHx8fHx8fHx7fHyEhISEg4ODhISDg4ODg4ODg4ODg4ODg4ODg4KCgoKDg4KCgoKCgoKCgoKCgYGBgICAgICAgICAgICAf3+AgICAgH9/f39/f39/f39/f39/f39+fn5/f35+fn5+fn5+fn19fX19fX19fX19fX19fHx8fHx8fHx8fHx8fHx8fHt8fISEhISDg4OEhIODg4ODg4ODg4ODg4ODg4ODgoKCgoODgoKCgoKCgoOCgoGBgICAgICAgICAgICBgICAgICAgICAgH9/f39/f39/f39/f39/f35+fn9/fn5+fn5+fn5+fX19fX19fX19fX19fX19fX19fX19fHx8fHx9fXx8fHx8hISEhIODg4SEg4ODg4ODg4ODg4ODg4ODg4ODgoKDg4ODgoKCgoKCgoKAgICAgICAgICAgICAgICAgICAgICAgICAf39/gIB/f39/f39/f39/fn5+f39+fn5+fn5+fn59fX19fX19fX19fX19fX19fX19fX18fHx8fHx9fX19fn+EhISEg4ODhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoKCgoGAgICAgICAgYGBgICAgICAgICAgICAgICAgIB/f3+AgH9/f39/f39/f39+fn5/f35+fn5+fn5+fn19fX19fX19fX19fX19fX19fX19fXx8fHx8fH19fn+AgISEhISDg4OEhISDg4ODg4ODg4ODg4ODg4ODg4KCg4ODg4OCgYCAgICAgICAgIGBgYGBgICAgICAgICAgICAgICAgIB/f4CAgH9/f39/f39/f35+fn9/fn5+fn5+fn5+fX19fn5+fX19fX19fX19fX19fX19fX18fH19fn+AgICAhISEhISDg4SEhISDg4ODg4ODg4ODg4ODg4ODgoKCg4ODgoGAgICAgICBgICAgIGBgYGBgICAgICAgICAgICAgICAgH9/gICAf39/f39/f39/fn5+f39+fn5+fn5+fn59fX19fn19fX19fX19fX19fX19fX19fX5+f3+AgICAgICEhISEhISEhISEhISEhISEhISDg4ODg4ODg4ODgoKCgYCAgICAgIGBgYGBgYCAgYGBgYGAgICAgICAgICAgICAgICAf3+AgIB/f39/f39/f39+fn5/f35+fn5+fn5+fn59fX5+fn19fX19fX19fX18fX19fX1+f4CAgICAgICAgISEhISEhISEhISEhISEhISEhISDg4ODg4OEg4OCgYCAgICAgIGBgYGBgoGBgYGBgYGBgYGAgICBgYCAgICAgICAgIB/f4CAgH9/f39/f39/f35+fn9/fn5+fn5+fn5+fn5+fn5+fn19fX19fn59fX19fX5/f4CAgICAgICAgICAhISEhISEhISEhISEhISEhISEhIODg4ODg4ODgYCAgICAgIGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYCAgICAgICAgH9/gICAf39/f39/f39/fn5+f39+fn5+fn5+fn5+fn5+fn5+fX19fX1+fn5+fn+AgICAgICAgICAgICAgICEhISEhISEhISEhISEhISEhISEhIODg4OCgYCAgICAgYKCgoKBgYGBgYGBgYGBgYGBgYGBgYCBgYGBgICAgICAgICAf3+AgIB/f39/f39/f39+fn5/f35+fn5+fn5+fn5+fn5+fn5+fX19fX5+foCAgICAgICAgIB/f39/f39/f4SEhISEhISEhISEhISEhISEhISEg4GBgICAgICAgYGCgoKCgoKBgYGBgYGBgYGBgYGBgYGBgYGBgYGAgICAgICAgIB/f4CAgH9/f39/f39/f39+fn9/f35+fn5+fn5+fn5+fn5+fn5+fX1+f4CAgIB/f359fX19fX19fX19fX19hISEhISEg4ODg4ODg4SEhISEhIOBgICAgICBgYGBgYKCgoKCgoGBgYGBgoGBgYGBgYGBgYGBgYGBgYGAgICAgICAgH9/gICAf39/f39/f39/f35+f39/fn5+fn5+fn5+fn5+fn5+fn5/f4CAgICAf3x8fHx8fH19fX19fX19fX2Dg4ODg4ODg4ODg4ODhISEg4OBgICAgICBgoKCgoKCgoKCgoKCgoGBgYGCgYGBgYGBgYGBgYGBgYGBgYCAgICAgICAf3+AgIB/f39/f39/f39/f39/f39+fn5+fn5+fn5+fX5+fn5+gICAgIB/f359fHx8fHx8fHx8fHx8fHx8fIODg4ODg4ODg4ODg4ODgoKBgICAgICCgoKCg4ODgoKCgoKCgoKCgoKCgoKCgYGBgYGBgYGBgYGBgYGBgICAgICAgIB/f4CAgH9/f39/f39/f39/f39/f39/fn5+f39/fn5+fn5/gICAgIB/fn19fXx8fHx8fHx8fHx8fHx8fHx8goKCgoKCgoKCgoKCgoGAgICAgIGBgoKCgoKCg4OCgoKCgoKCgoKCgoKCgoKBgYGBgYGBgYGBgYGBgYGAgICAgICAgH9/gICAgH9/f39/f39/f39/f39/f39+fn5+f39/f39/gICAgIB/fXx8fX19fXx8fHx8fHx8fHx8fHx8fHyBgYGBgYGAgICAgICAgICAgIKDg4ODgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgYGBgYGBgYGBgYGBgYCAgICAgICAgH+AgICAf39/f39/f39/f39/f39/f35+fn5/f3+AgICAgIB/f318fHx8fX19fHx8fHx8fHx8fHx8fHx8fICAgICAgICAgICAgICAgYKCg4ODg4ODgoKCgoODgoKCgoKCgoKCgoKCgoKCgoGBgYGBgYGBgYGBgYGBgICAgICAgICAgICAgICAf39/f39/f39/f39/f39/f35/f3+AgICAgIB/fn5+fX18fHx8fX18fHx8fHx8fHx8fHx8fHx8gICAgICAgICAgICBgYKCgoKDg4ODg4ODgoKDg4ODgoKCgoKCgoKCgoKCgoKCgYGBgYGBgYGBgYGBgYGAgICAgICAgICAgICAgIB/f39/f39/f39/f39/f39/f4CAgICAgH9+fX19fX19fX19fX19fX19fXx8fHx8fHx8fHx8fHyAgICAgICAgIGBgoODg4ODg4ODg4ODg4ODg4ODg4OCgoKCgoKCgoKCgoKCgoKBgYGBgYGBgYGBgYGBgYCAgICAgICAgICAgICAgH9/f39/f39/f39/f39/f4CAgICAgH9/fX19fX19fX19fX19fX19fX19fX19fX18fHx8fHx8fICAgICAgIGCg4ODg4SEhIODg4ODg4ODg4ODg4ODg4OCgoKCgoKCgoKCgoKCgoGBgYGBgYGBgYGBgYGBgICAgICAgICAgICAgICAgH9/gICAgIB/f39/f4CAgICAgH9+fn59fX19fX19fX19fX19fX19fX19fX19fX18fHx8fHx8gICAgIGCg4ODg4ODhISEg4ODg4ODg4ODg4ODg4ODg4KCgoKCgoKCgoKCgoKCgYGBgYGBgYGBgYGBgYGAgICAgICAgICAgICAgICAf39/gICAgIB/gICAgICAf359fn5+fn59fX19fX19fX19fX19fX19fX19fX19fXx8fHx8fHyAgYKDhISEhIODg4ODhISDg4ODg4ODg4ODg4ODg4ODgoKCgoKCgoKCgoKCgoKBgYGBgYGBgYGBgYGBgYCAgICAgICAgICAgICAgIB/f39/gICAgICAgICAgH9+fX19fn5+fn19fX19fX19fX19fX19fX19fX19fX19fXx8fHx8fIKDhISEhISEhISDhISEhISDg4ODg4ODg4ODg4ODg4OCgoKCgoKCgoKCgoKCgoGBgYGBgYGBgYGBgYGBgYCAgICAgICAgICAgICAgICAgICAgICAgICAf39/f35+fX19fn5+fX19fX19fX19fX19fX19fX19fX19fX19fHx8fHx8hISEhISEhISEhISEhISEhIODg4ODg4ODg4ODg4ODg4KCgoKCgoKCgoKCgoKCgYGBgYGBgYGBgYGBgYGBgICAgICBgICAgICAgICAgICAgICAgICAf35+fn5/fn5+fn5+fn5+fn19fX19fX19fX19fX19fX19fX19fX18fHx8fHyEhISEhISEhISEhISEhISEg4ODg4ODg4ODg4ODg4ODgoKCgoKCgoKCgoKCgoKBgYGBgYGBgYGBgYGBgYGBgICAgYGBgICAgICAgICAgICAgICAf35+fn5+fn5+fn5+fn5+fn5+fX19fn59fX19fX19fX19fX19fX19fXx8fHx8fIWEhISEhISEhISEhISEhISEg4ODg4SDg4ODg4ODg4OCgoKCgoKCgoKCgoKCgoGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgICAgICAgICAgIB/f39/fn5+fn5+fn5+fn5+fn5+fn59fX1+fn19fX19fX19fX19fX19fX19fHx8fHx8hYSEhISEhISEhISEhISEhISDg4ODhIODg4ODg4ODg4KCgoKCgoKCgoKCgoKCgoGBgYGBgYGBgYGBgYGBgYCAgYGBgYGBgICAgICAgIB/fn9/f39/fn5+fn5+fn5+fn5+fn5+fn59fX5+fn19fX19fX19fX19fX19fX18fHx8fHyFhISEhISEhISEhISEhISEhIODg4OEg4ODg4ODg4ODgoKCgoKCgoKCgoKCgoKCgYGBgYGBgYGBgYGBgYGBgICAgYGBgYCAgICAgIB/f35+fn9/f39/fn5+fn5+fn5+fn5+fn5+fn19fn5+fX19fX19fX19fX19fX19fXx8fHx8fIWEhISEhISEhISEhISEhISEhIODg4SDg4ODg4ODg4OCgoKCgoKCgoKCgoKCgoKCgYKCgoKBgYGBgYGBgYGBgYGBgICAgICAgIB/f39/f35+f39/f39+fn5+fn5+fn5+fn5+fn5+fX1+fn59fX19fX19fX19fX19fX19fHx8fHx8hYSEhISEhISEhISEhISEhISEg4ODhIODg4ODg4ODg4KCgoKCgoKCgoKCgoKCgoKBgoKCgoGBgYGBgYGCgoGAgICAgICAgH9/f39/gH9/f39/f39/f39+fn5/f35+fn5+fn5+fn59fX5+fn19fX19fX19fX19fX19fX18fHx8fHyFhISEhISEhISEhISEhISEhISDg4OEg4ODg4ODg4ODg4KCgoKCgoKCgoKCgoKCgoKCgoKCgoGBgYGBgYKBgICAgICAgIB/f39/f39/f39/f39/f39/f35+fn9/f35+fn5+fn5+fn19fn5+fX19fX19fX19fX19fX19fXx8fHx8fIWEhISEhISEhISEhISEhISEhIODg4SDg4ODg4ODg4ODgoKCgoOCgoKCgoKCgoKCgoKCgoKCgoGBgYGBgICAgICAgICAgH9/f39/f39/f39/f39/f39/fn5+f39/fn5+fn5+fn5+fX1+fn59fX19fX19fX19fX19fX19fHx8fHx8hYWEhISEhISEhISEhISEhISEg4ODhIODg4ODg4ODg4OCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoCAgICAgICAf3+AgICAgH9/f39/f39/f39/f39/f39/fn9/f39+fn5+fn5+fn59fX5+fn19fX19fX19fX19fX19fX18fHx8fHyFhYSEhISEhISEhISEhISEhISDg4OEg4ODg4ODg4ODg4KCgoKDg4KCgoKCgoKCgoGBgoKCgoGAgICAgICAf359fYCAgICAgH9/f39/f39/f39/f39/f39+f39/f35+fn5+fn5+fn19fn5+fX19fX19fX19fX19fX19fXx8fHx8fIWFhISEhISEhISEhISEhISEhIODg4SEg4ODg4ODg4ODg4ODg4ODg4KCgoKCg4OCgoKCgYGAgICAgH9/fn19fX19f4CAgICAf39/f39/f39/f39/f39/f35+f39/fn5+fn5+fn5+fX1+fn59fX19fX19fX19fX19fX19fXx8fH19hYWEhISEhISEhISEhISEhISEg4ODg4ODg4ODg4ODg4ODg4ODg4ODgoKCgoKDg4OCgYGAgICAgH99fX18fX19fX1+f4CAgIB/f39/f39/f39/f39/f39/fn5/f39+fn5+fn5+fn59fX5+fn19fX19fX19fX19fX19fX19fHx8fX2FhYSEhISEhISEhISEhISEhISDg4ODhIODg4ODg4ODg4ODg4ODg4OCgoKCgoKCgoGAgICAgH9/fX18fHx8fH19fX1+f39/f39/f39/f39/f39/f39/f39+fn9/f35+fn5+fn5+fn19fn5+fn19fX19fX19fX19fX19fX18fHx8fYWFhISEhISEhISEhISEhISEhIODg4SEhIODg4ODg4ODg4ODg4ODg4OCgoKCgYCAgICAgH9+fn59fX18fHx8fHx8fX5+fn9/f39/f39/f39/f39/f39/f35+f39/fn5+fn5+fn5+fn19fn5+fX19fX19fX19fX19fX19fXx8fHx9hYWEhISEhISEhISEhISEhISEg4ODhISEg4ODg4ODg4ODg4ODg4ODg4KBgYCAgICAf359fX5+fn59fX19fX19fX19fn5+fn5+fn5/f39/f39/f39/f39/fn5/f39+fn5+fn5+fn5+fn5+fn59fX19fX19fX19fX19fX19fX19fX6FhISEhISEhISEhISEhISEhISEg4OEhISDg4ODg4ODg4ODgoODg4OCgYCAgICAgH9+fX19fX1+fn19fX19fX19fX19fn5+fn5+fn9/f39/f39/f39/f39+fn9/f35+fn5+fn5+fn5+fn5+fn19fX19fX19fX19fX19fX1+fn5/f4WEhISEhISEhISEhISEhISEhISEhISEhISDg4ODg4SEg4OCgoKBgICAgICAf35+fn59fX19fX19fX19fX19fX19fX19fn5+fn5+f39/f39/f39/f39/f35+f39/fn5+fn5+fn5+fn5+fn5+fn19fX19fX19fX19fX19fn5/gICAhYSEhISEhISEhISEhISEhISEhISEhISEhIODg4ODhISEg4GBgICAgICAfn5+fn5+fn59fX19fn59fX19fX19fX19fX1+fn5+fn5/f39/f39/f39/f39/fn5/f39/fn5+fn5+fn5+fn5+fn5+fn19fX5+fn19fX19fn5/gICAgICFhISEhISEhISEhISEhISEhISEhISEhISEhIODg4ODg4OBgICAgICAf35+fX5+fn5+fn59fX5+fn59fX19fX19fX19fX5+fn5+fn9/f39/f39/f39/f39+fn9/f39+fn5+fn5+fn5+fn5+fn5+fX19fn5+fn5+fn+AgICAgICAgIWFhISEhISEhISEhISEhISEhISEhISEhISEhIODg4KBgICAgIB/f39/fn5+fn5+fn5+fn19fn5+fn19fX19fX19fX19fn5+fn5+f39/f39/f39/f39/f39+f39/f35+fn5+fn5+fn5+fn5+fn59fX19fn5+f3+AgICAgICAgICAhYWEhISEhISEhISEhISEhISEhISEhISEhISDgoGAgICAgIB/fn5/f39/fn5+fn5+fn5+fn5+fn5+fn19fX19fX19fX1+fn5+fn5/f39/f39/f39/f39/f39/f39/f35+fn5+fn5+fn5+fn5+fn59fX5+f3+AgICAgICAgICAgICFhYSEhISEhISEhISEhISEhISEg4OEhISEg4GAgICAgICAf35+fn5/f39+fn5+fn5+fn5+fn5+fn5+fX19fX19fX19fX5+fn5+fn9/f39/f39/f39/f39/f39/f39/fn5+fn5+fn5+fn5+fn5+fn5+f4CAgICAgICAgICAgICAgIWFhYSEhISEhISEhISEhYWFhYSEg4ODgoGAgICAgIB/f39/fn5+fn5+fn5+fn5+fn5+fn5+fn5+fn59fX19fX19fX19fn5+fn5+f39/f39/f39/f39/f39/f39/f39+fn5+f39+fn5+fn5+f35/f4CAgIB/f39/f39+fn5+fn5+hISEhISEhISEhISEhISEhIWFhYSBgYCAgICAgICAf39/f39+fn5+fn5+fn5+fn5+fn5+fn5+fn5+fn19fX19fX19fX1+fn5+fn5/f39/f39/f39/f39/f39/f39/f39/f39/f39/fn5+fn+AgICAgH9/f39/fn5+fn5+fn59fX2EhISEhISEhISEhISEhISEhISEgYCAgICAgICAf39/f39/f39+fn5+f35+fn5+fn5+fn5+fn5+fn5+fX19fX19fX19fX5+fn5+fn5/f39/f39/f39/f39/f39/f39/f35+fn9/f39+fX5/gICAgIB/fn5+fX19fX19fX19fX19fYSEhISEhISEhISEhISEhISDgYCAgICAgICAgIB/f39/f39/f35+fn5+fn5+fn5+fn5+fn5+fn5+fn59fX19fX19fX19fn5+fn5+fn9/f39/f39/f39/f39/f39/f39/fn5+fn59fXx9fn+AgH9+fXx8fHx8fHx8fHx8fHx8fHx8hISEhISEhISEhIODg4OCgYCAgICAgICAgICAgH9/f39/f39/fn5+fn5+fn5+fn5+fn5+fn5+fn5+fn19fX19fX19fX1+fn5+fn5+f39/f4CAf39/f39/f39/f39/f39+fX19fX1+fn+AgIB/fn59fHx8fHx8fHx8fHx8fHx8fHyEhISEhIODg4ODgoKCgYCAgICAgICAgICAgICAf39/f39/f39+fn5+fn5+fn5+fn5+fn5+fn5+fn5+fX19fX19fX19fX5+fn5+fn5+f39/gIB/f39/f39/f39/f39/f318fH1+f4CAgICAgH9+fX18fHx8fHx8fHx8fHx8fHx8fIKCgoKCgYGBgYGBgYGAgICAgICAgICAgICAgIB/f39/f39/f39+fn9/f35+fn5+fn5+fn5+fn5+fn59fX19fX19fX19fX5+fn5+fn5+f3+AgICAgICAf39/f39/f39+fX5/f4CAgICAgIB/f319fHx8fHx8fHx8fHx8fHx8fHx8gICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39/f35/f39/fn5+fn5+fn5+fn5+fn5+fn19fX19fX19fX19fn5+fn5+fn5+f4CAgICAgICAf39+fn5+fn9/gICAgICAgICAgH9+fXx8e3t7e3x8fHx8fHx8fHx8fHyAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/f39/f39/f39+fn5+fn5+fn5+fn5+fn5+fX19fX19fX19fX19fX19fX19fX5/gICAgICAgIB/fn5+f3+AgICAgICAgICAgICAf358fHx7e3t7e3t7e3x8fHx8fHx8fICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/f39/f39/f35+fn5+fn5+fn5+fn5+fn5+fX19fX19fX19fX19fX19fX19fX5/f39/f3+Af39+f3+AgICAgICAgICAgICAgIB/fXx8fHt7e3t7e3t7e3x8fHx8fHx8gICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39/f39/f39/fn5+fn5+fn5+fn5+fn5+fn59fX19fX19fX19fX19fX18fHx9fX9/f35+f39/f4CAgICAgICAgICAgICAgICAf359fHt8e3t7e3t7e3t7e3x8fHx8fHyAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/f39/f39/f39/fn5+fn5+fn5+fn5+fn5+fn19fX19fX19fX19fX19fXx8fHx9fn9/f39/gICAgICAgICAgICAgICAgICAgIB/fn18e3x7e3t7e3t7e3t7e3x8fHx8fICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf39/f39/f39/f39/f39+fn5+fn5+fn5+fn5+fn5+fn1+fn5+fX19fX19fX19fXx8fX1+f39/gICAgICAgICAgICAgICAgICAgICAgH9+fHt7e3t7e3t7e3t7e3t7e3x8fHx8gICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39/f39/f39/f35+fn5+fn5+fn5+fn5+fn5+fn5+fn5+fX19fX1+fn59fX1+f3+AgICAgICAgICAgICAgICAgICAgICAgICAf358e3t7e3t7e3t7e3t7e3t7e3x8fHyAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f39/f39/f39/f39/fn5+fn5+fn5+fn5+fn5+fn5+fn5+fn59fX19fX5+fn9/f3+AgICAgICAgICAgICAgICAgICAgICAgICAgIB/fXx7e3t7e3t7e3t7e3t7e3t7fHx8fICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/f39/f39/f39/f39+fn5+fn5+fn5+fn5+fn5+fn5+fn5+fn19fX19fn5/f4CAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH99fHt7e3t7e3t7e3t7e3t7e3t7fHx8";
    public const string RotCol = "gICAgICAgICAf39/f39/f39/f39/f39/gICAgICBgYGBgYGBgYGBgYGAgICAf35+fX19fn5+fn5+fn5+fn19fHx8e3t7e3p6eXl5eXh4eHh4eHh4eHh4eHh4eXl5eXl5en1/gICAgICAgICAgICAgICAgH9/f39/f39/f39/f3+AgICAgICAgIB/f39/f39/f39/f39/f3+AgICAgIGBgYGBgYGBgYGAgIB/f39/fn18fHx9fX5+fn59fX19fXx8fHt7fHt7e3p6eXl5eHh4eHh4eHh4eHh4eHh5eXl5eXl7fn+AgICAgICAgICAgICAgICAgH9/f39/f39/f39/f4CAgICAgICAgH9/f39/f39/f39/f39/f4CAgICAgYGBgYGBgYGAgIB/f39/fn5+fX19fH19fX5+fn19fX19fXx8fHx8fHt7enp5eHh4eHh4eHh4eHh4eHh4eHl5eXl5eXt+f4CAgICAgICAgICAgICAgICAf39/f39/f39/f39/gICAgICAgICAgH9/f39/f39/f39/f3+AgICAgICAgYGBgYGAgH9/fn5+fn5+fn5+fX19fX1+fn5+fn1+fn19fXx8fHx8fHt7enl4eHh4eHh4eHh4eHh4eHh4eXl5eXl5e36AgICAgICAgICAgICAgICAgIB/f39/f39/f39/f3+AgICAgICAgICAf39/f39/f39/f39/f4CAgICAgICBgYGAf39+fn5+fX19fX1+fn59fX19fX19fX19fX19fX19fHx8fHx8e3t6eXh4eHh4eHh4eHh4eHh4eHh5eXl5eXl8foCAgICAgICAgICAgICAgICAgIB/f39/f39/f39/f4CAgICAgICAgIB/f39/f39/f39/f39/gICAgICAgICAgH9+fn5+fn5+fX19fX5+fn19fX19fX59fX19fX19fX18fHx8fHx7e3p5eHh4eHh4eHh4eHh4eHh4eHl5eXl5enx/gICAgICAgICAgICAgICAgIB/f39/f39+fn5+fn5+gICAgICAgICAgIB/f39/f39/f39/f4CAgICAgIB/f39+fn19fX5+fn5+fX19fn5+fn19fX1+fn59fX19fX19fXx8fHx8fHt7enl4eHh4eHh3d3h4eHh4eHh4eXl5eXl6fH+AgICAgICAgICAgICAgICAgH5+fn19fX18fHx8fHyAgICAgICAgICAgH9/f39/f39/f39/gICAgH9/fn5+fn19fXx8fX5+fn19fX19fn19fX19fX5+fn19fX19fX19fHx8fHx8e3t6eXh4eHh4eHd3eHh4d3d3eHh5eXl5eXp9f4CAgICAgICAgICAgICAf35+fX18fHx8fHx8fHx8fICAgICAgICAgICAgH9/f39/f39/f4CAf39+fn19fX5+fn19fX19fX5+fX19fX1+fn19fX19fn5+fX19fX19fX18fHx8fHx7e3p5eHh4eHh4d3d3eHd3d3d4eHl5eXl5e31/gICAgICAgICAgICAf318fH19fX18fHx8fHx8fHx8gICAgICAgICAgICAgH9/f39/f39/f39+fX19fX19fn5+fn19fX1+fn5+fX19fn5+fn19fX1+fn5+fX19fX19fXx8fHx8fHt7enl4eHh4eHd3d3d3d3d3d3d4eHl5eXp7foCAgICAgICAgICAf358e3x9fn5+fX19fX18fHx8fHyAgICAgICAgICAgICAgH9/f39/f39+fX19fX19fH19fn5+fX19fX1+fn19fX19fn59fX19fX1+fn59fX19fX19fHx8fHx8e3t6eXh4eHh4d3d3d3d3d3d3d3h4eXl5enx/gICAgICAgIB/f359fX19fX5+fn5+fX19fX19fX19fYCAgICAgICAgICAgICAgH9/f39+fX19fn5+fX19fX1+fn5+fX19fn5+fn19fX1+fn59fX19fX5+fn19fX19fX18fHx8fHx7e3p5eHh4eHd3dnZ3d3d2dnZ2d3h5eXp7fX+AgICAgICAf35+f39+fn5+fn5+fn5+fn19fX19fX19gICAgICAgICAgICAgIB/f359fXx8fHx+fn5+fX19fX5+fn59fX1+fn5+fX19fX5+fn19fX19fn5+fX19fX19fXx8fHx8fHt7enl4eHh4d3d2dnd3d3Z2dXZ3eHl6e31+gICAgICAf359foCAgH9/fn5+fn5+fn5+fn5+fn19fX2AgICAgICAgICAgICAf39+fn59fX19fX1+fn59fX19fn5+fn19fX5+fn59fX19fn5+fX19fX1+fn59fX19fX19fHx8fHx8e3t6eXh4eHh4d3Z2d3d3dnZ1dXd8f3+AgICAgICAgH9/f35/gICAgH9/f39/f39/fn5+fn5+fn59fYCAgICAgICAgICAgIB/f39/f35+fX19fX5+fn59fX1+fn5+fX19fn5+fn19fX1+fn59fX19fX5+fn19fX19fX18fHx8fHx8e3p5eHl4eHh4d3d3d3d3dnZ2eX+AgICAgICAgICAf39+fn5/f4B/f39/f39/f39+fn5+fn5+fn59gICAgICAgICAgIB/fn5+fn5/f35+fn1+fn5+fn59fn5+fn59fX1+fn5+fX19fX5+fn19fX19fn5+fX19fX19fXx8fHx8fHx7e3l5eXl5eHh3d3d3d3d3d3h7gICAgICAgH+AgICAf39/fn9/gH9/f39/f39/f39+fn5+fn5+fn2AgICAgICAgIB/f359fX19fn5+fn59fX1+fn5+fX19fn5+fn19fX1+fn59fX19fn5+fX19fX1+fn59fX19fX19fXx8fH19fHx7enl5eXl4eHZ2d3d4eHp+f4CAgICAf39+fn+AgICAf39/f3+AgH9/f39/f39/f39+fn5+fn5+foCAgICAgH9/f39/f359fX19fn5+fn59fn5+fn59fX1+fn5+fn19fX5+fn19fX1+fn59fX19fX5+fn19fX1+fn19fX19fX19fXx7enp6enp5d3V3enx+gICAgICAgIB/f35+fn+AgIB/f39/f39/f39/f39/f39/f35+fn5+fn5+gICAgH9+fn1+fn9/fn59fX5+fn5+fn5+fn5+fn59fX5+fn5+fX19fn5+fX19fX5+fn19fX19fn5+fX19fX5+fX19fX1+fn5+fXx7fHx7fHx6eXx/gICAgICAgICAgIB/f35+f3+Af39/f39/f39/f39/f39/f39/fn5+fn5+fn6AgH9/fn59fX1+fn5+fn19fX5+fn5+fX1+fn5+fX19fn5+fn59fX1+fn59fX19fn5+fX19fX1+fn19fX19fX59fX19fX5+fn5+fXx9fX19f3+AgICAgIB/f39/f4CAgIB/f39/f4CAf39/f3+AgH9/f39/f39/f39+fn5+fn5+foB/f39/fn59fX5+fn5+fn1+fn5+fn59fX5+fn5+fX19fn5+fn19fX5+fn19fX1+fn59fX19fX5+fn19fX1+fn59fX19fn9/f35+fX5/f4CAgICAgICAgH9/f35/f4CAgH9/f39/gH9/f39/f4CAf39/f39/f39/f35+fn5+fn5+fn5/f39+fn5+fn5+fn5+fn5+fn5+fn19fn5+fn59fX1+fn5+fX19fn5+fn19fX5+fn59fX19fn59fX19fX1+fX19fX19fn9/fn9/gICAgICAgIB/gICAgH9/f39/gICAf39/f3+AgH9/f39/gIB/f39/f39/f39/f35+f39+fn59fX5+f35+fn5+fn5+fn59fn5+fn5+fX1+fn5+fn19fX5+fn59fX1+fn5+fX19fX5+fn19fX19fn19fX19fX5+fX18fH19fn5/f4CAgICAgH9/fn5/gICAgIB/f3+AgICAf39/gICAgH9/f3+AgIB/f39/f39/f39/fn5/f35+fn19fX5+fn5+fX5+fn5+fn19fn5+fn59fX5+fn5+fX19fn5+fn19fX5+fn59fX1+fn5+fX19fX5+fn19fX1+fn5+fn19fX1/gICAgICAgICAf39+fn5/gICAf39/f3+Af39/f39/gIB/f39/f3+AgH9/f39/f39/f39+f39/f35+fX1+fn5+fn5+fn5+fn5+fn5+fn5+fn19fn5+fn59fX1+fn5+fX19fn5+fn19fX1+fn59fX19fn5+fn19fX5/f35+fn1+gICAgICAgICAgICAf39/f39/gIB/f39/f4CAf39/f3+AgIB/f39/f4CAf39/f39/f39/f39/f39/fn59fX5+fn5+fn5+fn5+fn5+fn5+fn5+fn1+fn5+fn19fX5+fn59fX1+fn5+fX19fX5+fX19fX1+fn59fXx9fX5/f39/gICAgICAf39/f3+AgICAf39/f4CAgIB/f3+AgICAf39/f4CAgH9/f39/gIB/f39/f39/f39/f39/f39/fn59fn5+fn5+fn5+fn5+fn59fn5+fn5+fX5+fn5+fX19fn5+fn19fX5+fn5+fX19fn5+fX19fX5+fn59fXx9fX+AgICAgICAgICAf39/f3+AgIB/f39/f4CAf39/f3+AgH9/f39/gICAf39/f3+AgH9/f39/f39/f39/f39/f39/fn5+fn5+fn5+fn5+fn5+fn1+fn5+fn59fn5+fn59fX1+fn5+fn19fn5+fn59fX5+fn5+fX19fn5+fn5+fX5/gICAgICAf4CBgYCAf39/f4CAgIB/f3+AgICAf39/f4CAgH9/f3+AgIB/f39/f4CAf39/f39/f39/f39/f39/f39+fn5+fn5+fn5+fn5+fn5+fX5+fn5+fn1+fn5+fn19fX5+fn59fX19fn5+fX19fX5+fn59fX19fn5+f3+AgICAgIB/f35+f4CBgYCAf3+AgICAgIB/f4CAgIB/f39/gICAf39/f4CAgH9/f39/gIB/f39/f39/f39/f39/f39/f35+fn5+fn5+fn5+fn5+fn59fn5+fn5+fX5+fn5+fX19fn5+fn59fX5+fn5+fX1+fn5+fn59fX1+f3+AgICAgICAgH9/f35+f4CAgH9/f3+AgIB/f39/gICAgH9/f3+AgIB/f39/gICAf39/f3+AgH9/f39/f39/f39/f39/f39/fn5+fn5+fn5+fn5+fn5+fn1+fn5+fn59fn5+fn5+fX1+fn5+fn59fn5+fn59fX1+f39/fn59foCAgICAgICAgICBgH9/f39/gICAgH9/f4CAgIB/f39/gICAf39/f4CAgH9/f3+AgIB/f39/f4CAf39/f39/f39/f39/f39/f39+fn5+fn5+fn5+fn5+fn5+fX5+fn5+fn19fn5+fn19fX1+fn59fX19fn5+fn19fX1+f39/f4CAgICAgIB/f3+AgIGBgIB/f3+AgICAgH9/gICAgH9/f3+AgIB/f39/gICAf39/f4CAgH9/f39/gIB/f39/f39/f39/f39/f39/f35+fn5+fn5+fn5+fn5+fn59fn5+fn5+fX5+fn5+fn19fn5+fn59fX1+fn5+fn19fX2AgICAgICAgICBgH9/f3+AgICAgH9/f4CAgIB/f3+AgICAf39/f4CAgIB/f3+AgIB/f39/gICAf39/f3+AgH9/f39/f39/f39/f39/f39/fn5+fn5+fn5+fn5+fn5+fn1+fn5+fn5+fX5+fn5+fn5+fn5+fn19fX5+f35+fn1+f4CAgICAgH+AgYGAgH9/f4CAgICAgH+AgICAgH9/f4CAgIB/f39/gICAgH9/f4CAgH9/f3+AgIB/f39/f4CAgH9/f3+AgIB/f39/f4CAgH9+fn5+fn5+fn5+fn5+fn5+fX5+fn5+fn19fn5+fn59fX5+fn5+fX19fX5+fn9/gICAgICAgH9/f3+AgYGAgH9/gICAgICAgICAgICAgH9/gICAgIB/f3+AgICAf39/gICAf39/f3+AgIB/f39/gIB/f39/f4CAgH9/f39/gICAgH5+fn5+fn5+fn5+fn5+fn5+fn5+fn5+fn5+fn5+fn59fn5/f35+fX19fn9/gICAgICAgICAf39/f3+AgICAf39/gICAgH9/f4CAgICAf3+AgICAgH9/f4CAgIB/f3+AgIB/f39/f4CAgH9/f39/f39/f39/f4CAf39+fn9/gICAfn5+fn5+fn5+fn5+fn5+fn5+fn5+fn5+fn5+fn5+fX19fn9/f39+fX6AgICAgICAgICAgYCAf39/f4CAgIB/f3+AgICAgH9/gICAgIB/f3+AgICAf39/gICAgH9/f4CAgH9/f39/gICAf39/f4CAgH9/f3+AgICAf39+fn+AgIB+fn5+fn5+fn5+fn5+fn5+fn1+fn5+fn19fX5+fn59fX19fn9/f3+AgICAgICAf39/gICBgYCAgICAgICAgICAgICAgICAf3+AgICAgH9/f4CAgIB/f3+AgICAf39/gICAgH9/f3+AgIB/f39/gICAf39/f3+AgICAf39/gICAgH5+fn5+fn5+fn5+fn5+fn5+fn5+fn5+fn1+fn5+fn59fX1+gICAgICAgICBgYB/f39/gICAgICAf4CAgICAgH9/gICAgIB/f4CAgICAf39/gICAgH9/f4CAgIB/f39/gICAf39/f3+Af39/f39/gIB/f35+f4CAgICAgICAgICAfn5+fn5+fn5+fn5+fn5+fn5+fn5+fn5+fX1+f39/fn5+fn+AgICAgICAgYGBgYCAf3+AgICAgICAgICAgICAf3+AgICAgH9/gICAgIB/f3+AgICAf39/gICAgH9/f3+AgIB/f39/gICAf39/f4CAgIB/f39/f4CAgICAgICAgIB+fn5+fn5+fn5+fn5+fn5+fn5+fn5+fn59fX1+f39/f4CAgICAgIB/f39/gIGBgICAgICAgICAgICAgICAgIB/f4CAgICAf3+AgICAgH9/f4CAgIB/f3+AgICAf39/f4CAgH9/f3+AgICAf39/gICAgICAf4CAgICAgICAgICAgH5+fn5+fn5+fn5+fn5+fn5+fn5+f39+fn19fX5/f4CAgICAgICAgIB/f3+AgICAgIB/gICAgICAf4CAgICAgH9/gICAgIB/f4CAgICAf39/gICAgH9/f4CAgIB/f39/gIB/f39/f4CAgH9/f35/gICAgICAgICAgICAgICAgICAfn5+fn5+fn5+fn5+fn5+fn59fn5/f39/fn1+gICAgICAgICBgYGBgIB/f4CAgICAgICAgICAgIB/gICAgICAf3+AgICAgH9/gICAgIB/f3+AgICAf39/gICAgH9/f3+AgIB/f39/gICAgH9/fn5/gICAgICAgICAgICAgICAgIB+fn5+fn5+fn5+fn5+fn5+fn19fX9/f39/gICAgICAgH9/f4CBgYGBgICAgICAgICAgICAgICAgICAgICAgIB/f4CAgICAf3+AgICAgH9/f4CAgIB/f3+AgICAgH9/f4CAgH9/f3+AgICAgH9/f4CAgICAgICAgICAgICAgICAgH9/f39/f39/f39/f39+fn5+fX19fn+AgICAgICAgYGAf39/f4CAgYCAgICAgICAgICAgICAgICAgICAgICAgH9/gICAgIB/f4CAgICAf39/gICAgH9/f3+AgIB/f39/gICAf39/f3+AgICAgICAgICAgIGAgICAgH9/f39/f39/f39/f39/f39/f39/f39/f35+fn5/gICAgICAgIGBgYGAgH9/gICAgICAgICAgICAgICAgICAgICAgICAgICAf3+AgICAgH9/gICAgIB/f3+AgICAgH9/gICAgIB/f3+AgICAgH9/f3+AgICAgICAgIKCgoGBgYCAgICAgICAgIB/f39/f39/f39/f39/f39/f39/gICAgICAgIB/gIGBgYCAgICAgIGAgICAgICAgICAgICAgICAgICAgICAgIB/f4CAgICAf3+AgICAgIB/f4CAgICAf3+AgICAgH9/f4CBgYGAgH+AgICAgICAgIGCgoKCgoGBgYGBgYGBgYGBgYGAgICAgICAgICAgIB/f3+AgICAgICBgYCAf39/gIGBgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgH9/gICAgIB/f3+AgICAgH9/f4CAgH9/f3+AgICAf39/f4CBgYGAgICAgICAgYGBgYGCgoKCgoKCgoKCgoKBgYGBgYGAgICAgICAgICAgICAgICAgICAgYGBgYCAgICAgIGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf3+AgICAgIB/f4CAgICAf3+AgICAgH9/f4CAgICAf35/f4CAgICAgICAgoKCgYGBgYKCgoKCgoKCgoKCgoGBgYGAgICAgICAgICAgICAgICAgIB/f3+AgYGBgYCAgICBgYGAgICAgIGBgICAgICAgICAgICAgICAgICAgICAgIB/f4CAgICAgH9/gICAgICAgICAgICAf39/gICBgICAf3+AgICAgICAgIKDg4KCgYGBgYKCgoKCgoKCgoKCgYGBgYCAgICAgICAgICAgICAgIGBgH9/f3+AgYGAgICAgICAgICAgICAgIGAgICAgICAgICAgICAgICAgICAgICAgH9/gICAgICAf3+AgICAgH9/gICAgIB/f39/gICAgICAgICAgICAgICAgYKDg4KCgoGCgoKCgoKCgoKCgoKCgYGBgICAgICAgICAgICAgICBgYGBgIB/f4CAgYCAgICAgICAgICAgICAgYCAgICAgICAgICAgICAgICAgICAgICAgH+AgICAgICAgICAgICAgH+AgIGBgIB/f39/gICAgICAgICBgoGBgYCAgYKCgoKBgYGBgoKCgoKCgoKCgoKCgYGAgICAgICAgICAgICAgICBgYGBgICAgICBgYCAgICAgYGAgICAgIGBgYCAgICAgICAgICAgICAgICAgICAgICAf4CAgICAgICAgICAgICAf4CAgYGBgYB/gICAgICAgICBgoKDgoKBgYGBgoKCgoGBgYGCgoKCgYKCgoKCgoKBgYCAgICAgICAgYGAgIB/gICBgYGAgICAgICAgICAgICBgYCAgICAgIGBgICAgICAgICAgICAgICAgICAgICAgIB/f4CAgICAf39/gICAgH9/f3+BgYGBgICAgICAgIGBgYGCgoODgoKCgYKCgoKCgoGCgoKCgoKCgoKCgoKCgoGBgICAgICAgIGBgYGAgICAgIGBgYCAgICAgYGAgICAgIGBgICAgICAgYGAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAf4CAgICAgH9/f3+AgICAgICAgYKCgoGBgYGCgoKCgoKBgoKCgoKBgYGCgoKCgoKCgoKCgoKCgYGAgICAgH9/gIGBgYGAgICAgYGBgYCAgIGBgYGAgICAgYGBgICAgICBgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIB/f4CBgYGAgH9/gICAgICAgICCg4ODgoKBgYKCgoKCgoKCgoKCgoKBgYKCgoKCgoGBgoKCgoKBgYCAgYCAf39/gIGBgYCAgICAgYCAgICAgIGBgICAgICAgYGAgICAgIGBgICAgICAgICAgICAgICAgICAgICAgICAf4CAgICAgH9/f4CAgICAgICAgICAgYGBgYGCg4OCgoKCgoKCgoKCgoKCgoKCgoGBgoKCgoKCgoGCgoKCgoGBgYGBgYCAgICAgIGBgICAgICBgYCAgICAgYGBgICAgICBgYCAgICAgYGAgICAgICAgICAgICAgYCAgICAgICAgICAgICBgYCAf39/f4CAgICAgICBgoKCgYGBgYKCgoKCgYGCgoKCgoKBgoKCgoKCgYGBgoKCgoKCgYKCgoKCgYGAgYGBgYCAgICBgYGBgICAgYGBgYCAgICBgYGAgICAgIGBgICAgICBgYCAgICAgICAgICAgICAgICAgICAgICAgH+AgIGBgYGAf3+AgICAgICAgYKDg4KCgYGBgoKCgoKCgYKCgoKCgoGBgoKCgoKBgYGCgoKCgoKBgoKCgoKBgYCAgYGBgICAgIGBgYCAgICAgYGAgICAgIGBgYCAgICAgYGAgICAgIGBgICAgICAgICAgICAgICAgIB/gICAgIB/f39/gYGBgYCAgICAgICBgYGBgoODg4KCgoKCgoKCgoKCgoKCgoKCgYKCgoKCgoGBgYKCgoKCgoGCgoKCgoGBgICBgYGAgICAgIGBgICAgICBgYGAgICAgYGBgICAgICBgYCAgICAgYGAgICAgICBgICAgICAgICAgICAgIGBgIB/f39/gICAgICAgIGCg4KCgYGBgoODgoKCgoKCgoKCgoGCgoKCgoKBgYKCgoKCgYGBgoKCgoKCgYKCgoKCgYGAgIGBgYGAgICBgYGBgICAgIGBgYCAgICBgYGAgICAgIGBgICAgICBgYCAgICAgIGAgICAgICBgICAgICAgYGBgIB/gICAgICAgIGBgoODg4KCgYGCgoOCgoKCgoKCgoKCgYKCgoKCgoGBgoKCgoKBgYGCgoKCgoKBgoKCgoKBgYCAgYGBgYCAgIGBgYGAgICAgYGBgICAgIGBgYCAgICAgYGAgICAgIGBgICAgICAgICAgICAgICAgIB/f3+AgYGAgICAgICAgIGBgYGCg4ODgoKCgoKCg4KCgoKCgoKCgoKCgoKCgoKCgoGCgoKCgoGBgYKCgoKCgoGCgoKCgoGBgICBgYGBgICAgYGBgYCAgICBgYGAgICAgYGBgICAgICBgYCAgICAgYGAgICAgICAgICAgICAgYGBgH9/f4CAgICAgICAgIKCgoKBgYGCgoOCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYKCgoKCgYGBgoKCgoKCgYKCgoKCgYGAgIGBgYGAgICBgYGBgICAgIGBgYCAgICBgYGAgICAgIGBgICAgICBgYCAgICAgIGAgICAgICBgYGBgH9/gICAgICAgICCg4ODgoKCgoKCg4KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgoKCgoKBgYGCgoKCgoGBgoKCgoKBgYCAgYGBgYCAgIGBgYGAgICAgYGBgICAgIGBgYCAgICAgYGAgICAgICAgICAgICAgICAgH9/gIGBgYGAgICAgICAgIGBgYODg4ODgoKCgoODg4KCgoKCg4OCgoKCgoKCgoKCgoKCgoKCgoGCgoKCgoGBgYKCgoKCgYGCgoKCgoKBgICBgYGBgICAgYGBgYCAgICBgYGAgICAgYGBgICAgICBgYCAgICAgIGAgICAgICBgYGAgH9/gICAgICAgICAgoSCgYGBgYODg4ODgoKCg4ODgoKCgoKDg4KCgoKCgoKCgoKCgoKCgoKCgYKCgoKCgYGBgoKCgoKBgYKCgoKCgoKAgIGBgYGAgICBgYGBgICAgIGBgYCAgICAgYGBgICAgIGBgYCAgICBgYGAgICAgIGBgYGAgICAgICAgICBg4WHiIOBgYGBgoODg4OCgoKDg4ODgoKCgoODgoKCgoKCgoKCgoKCgoKCgoKBgoKCgoKCgYGCgoKCgoKBgoKCgoKCgYCAgYGBgYCAgIGBgYGAgICAgYGBgICAgICBgYCAgICAgICAgICAgICBgYCAf3+AgYGBgYCAgICAgYKDhYeIiIiJhIKCgYGCg4ODg4KCgoODg4OCgoKCg4ODgoKCgoKCgoKCgoKCgoKCgoGCgoKCgoKBgYKCgoKCgYGCgoKCgoGBgICBgYGBgICAgYGBgYCAgICBgYGBgICAgIGBgYCAgICBgYCAgICAgYGBgYCAf3+AgICAgICAgIKHiYqKiomJiImGg4OCgoKDg4ODgoKCg4ODg4KCgoKDg4OCgoKCgoKCgoKCgoKCgoKCgYKCgoKCgoGBgoKCgoKBgYGCgoKCgYGAgIGBgYGAgICBgYGBgICAgIGBgYGAgICAgYGBgICAgIGBgYCAgICAgYGBgYB/f4CAgICAgYKEiIqKioqKioqKioiGhISEhISEhIODg4KCg4ODgoKCgoODg4KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgoKCgoKCgYCAgYGBgYCAgIGBgYGAgICAgYGBgYCAgICAgYCAgICAgIGBgIB/f4CBgYGBgICAgICBgYSHiIiJioqKioqKioqKiYeGhYWFhYWFhIODg4ODg4OCgoKCg4ODgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgYGBgoKDgoKBgICBgYGBgICAgYGBgYCAgICBgYGBgICAgIGBgYCAgICBgYGBgIB/gICAgICAgICAgoeJiYmIiIiJiYqKioqJiYmJh4eGhoWFhYWEhIODg4ODg4KCgoKDg4OCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKBgoKCgoKBgYGBgYKCgYGAgIGBgYGAgICBgYGBgYCAgIGBgYGBgICAgYGBgYCAgIGBgoGBgYCAgICAgICAgoOIioqKiYmJiYmJioqKiomJiomIh4eGhoaGhYWEhIODg4ODgoKCgoODg4KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoODgoKBgYGBgYGAgICAgYGBgYCAgICBgYGAgICAgIGBgYCAgICBgYGAgH9/gIGCgYGBgICAgICBhIeIiImKioqKiYmJiYmKioqKioqKiomIh4eGhoaGhYSEg4ODg4OCgoKCg4ODgoKCgoKCgoKCgoKCgoKCgoKCgoKDgoKCgoKCg4ODg4KBgYGAgICAgICBgYGBgYCAgYGBgYGAgICAgYGBgICAgIGBgYGAgH9/gIGAgICAgICCh4mJiIiIiImKioqJiYmJiYmJiYmJiYmJiYiHh4aGhoaFhISDg4ODg4KCgoKDg4OCgoKCgoKCgoKCgoKCgoKCgoGCgoKCgoGBgYKDg4OCgoGBgICAgICAgIGBgYGBgYCBgYGBgYGAgIGBgYGBgICAgYGBgYGAgICAgICAgICCg4iKioqJiYmJiYqKiomJiYmJiYmJiYmJiYmJiIeHhoaGhoWEhIODg4ODgoKCgoODg4KCgoKCgoOCgoKCgoKCgoKCgYKCg4OCgoGBgYKCgYGAgICAgICAgICAgYGBgYGBgICBgYGAgICAgIGBgYGAgICAgYGBgYGAgICAgIGDh4iIiYqKioqJiYmJioqKiomJiYmKioqJiYmJiYmIiIeGhoaGhYSEg4ODg4OCgoKCg4ODgoKCgoKCg4KCgoKCgoKCgoKBgoKDg4ODgoKCgYGAgICAgICAgICAgICBgYGBgYGBgYGBgYGBgYCBgYGBgYGAgICAgICAgICAgIGGiImJiYiJiYqKiomJiYmJioqJiYmJiYmKiYmJiYmJiYiIh4aGhoaFhISDg4ODg4KCgoKDg4OCgoKCgoKCgoKCgoKCgoKCgoGBgYODg4OCgoGAgICAgICAgICAgICBgIGBgYGBgYGBgYGBgYGBgICBgoKCgYGAgICAgICAgIGCh4qKiomJiYmJioqKiYmJiYqKiomJiYmJiYqKiYmJiYmJiIiHhoaGhoWEhIODg4ODgoKCgoODg4OCgoKCgoOCgoKCgoKDg4OCgYGBg4OCgYGAgICAgICAgICAgICAgIGAgYGBgYGBgYGBgYGBgICAgICBgoKCgYCAgICAgIKGh4iJiouLioqJiYqKioqKiomJioqKiomJiYmKioqJiYmJiYmIiIeGhoaGhYSEg4ODg4ODgoKCgoODg4KCgoKDg4KCgoKCg4ODg4OCgYKCgYGAgICBgYGBgYGBgoKCgoKCgYGBgYGBgYGBgYGBgYGBgYB/gICBgICAgICAgIGDhYeIiImKiouKiomJiYqKioqJiYmKioqKiYmJiYmKiomJiYmJiYiIh4aGhoaFhISDgoKDg4KCgoKCgoKCgoKCgoKCgoKCgYGCg4ODg4KBgYCAgIGBgYKCgoKCgoODg4ODg4OBgYGBgYGBgoKCgoKCgoGBgYCAgICAgICAgICBhYiJiYmIiYqKioqKiYmKioqKiomJiYqKioqJiYmJiYqKiYmJiYmJiIiHhoaGhoWEhIOCgoODg4KCgoKDg4KCgoKCgoODg4KCgYKEhIOCgYCAgIGCg4SEhISEhISEhIWFhYWFhYGBgYGCgoKCgoKCg4OCgoKCgoGAgICAgIGChYeJiYqJiYmJioqKioqKiYqKioqKiomJioqKiomJiYmJioqJiYmJiYmIiIeGhoaGhYWEg4KCg4ODgoKCg4ODg4KCgoKDhISEhIWFhoeFg4GAgIGDhIaHh4eHh4eHh4eHh4eHh4eHgYGBgYKCgoKCg4ODg4OCgoGAgICAgICAgYOGh4mJiYmJiYmKioqKioqJioqKioqKiYmKioqKiYmJiYmKiomJiYmJiYiIh4aGhoaFhYSDgoKCgoKCgoKCg4ODgoKCgoKEhYaHh4eFg4GAgICAgoOEh4eHh4eHh4eHh4eHh4eHh4eBgYGBgoKCgoKCg4ODgYGAgICAgICAgICChYeIiYmJiYmJiYqKioqKiYmKioqKioqJiYqKioqJiYmJiYqKiYmJiYmJiIiHh4aGhoaFhYSDgoKDgoKCgoODg4ODg4KCg4eIh4aDgoCAgICAgIGCg4SHh4eHh4eHh4eHh4eHh4eHh4GBgYGBgYGBgYGBgYGAgICAgICAgICAgYKFh4iIiYmJiYmJiYqKioqJiYmKioqKiYmJioqKiomJiYmJioqJiYmJiYmJiIiHh4eHhoaFhYOCgoOCgoKCgoOEhISDg4SFhoWCgYCAgICAgICAgYOEhIeHh4eHh4eHh4eHh4eHh4eHgICAgICAgICAgICAgICAgICAgICAgICBg4aHiIiJiYmJiYmJioqKiYmJiYqKioqJiYmKioqKiYmJiYmKiomJiYmJiYmIiIeHh4eHh4aFg4KCgoKBgYGCgoSEhYWFhIOBgICAf39/f39/f4CBg4SEh4eHh4eHh4eHh4eHh4eHh4eAgICAgICAgICAgICAgICAgICAgICAgIGEhoiIiImJiYmJiYmKioqJiYmJioqKiomJiYqKioqJiYmJiYqKiomJiYmKiYmJiIiIiIiIiIeEg4KCgoKCgoKDhIaFg4GAgICAf39/f39/f39/gIKDhISHh4eHh4eHh4eHh4eHh4eHh4CAgICAgICAgICAgICAgICAgICAgICAgYSHiIiIiYmJiYmJiYmKiomJiYmKioqKiYmJioqKiomJiYmJioqJiYmJiYqKiomJiYmKioqJiYeEhISEg4ODg4SEg4GAgICAgIB/f39/f39/f3+AgoSEhIeHh4eHh4eHh4eHh4eHh4eHgICAgICAgICAgICAgICAgICAgICAgICChIeIiIiJiYmJiYmJiYqJiYmJiYqKioqJiYmKioqKiYmJiYmKiomJiYmJioqKiYmJiYqKioqKiYWFhYaFhYSDgoGAgICAgICAf39/f39/f39/f4CChIWFhoeHh4eHh4eHh4eHh4eHh4eAgICAgICAgICAgICAgICAgICAgICAgYKFh4iIiImJiYmJiYmJiYmJiYmJiYqKiomJiYqKioqJiYmJiYqKiYmJiYmKioqJiYmJiouLioqKhoWFhYSCgYCAgICAgICAgIB/f39/f39/f39/gIKEhYWGh4eHh4eHh4eHh4eHh4eGh4CAgICAgICAgICAgICAgICAgICAgICBgoWHiIiIiYmJiYmJiYmJiYmJiYmJioqKiYmJioqKioqJiYmJioqJiYmJiYmKiomJiYmJioqKiomFhIOCgYCAgICAgICAgICAgH9/f39/fn5+fn+Ag4SFhYaHh4eHh4eHh4eHh4eHhoaGgICAgICAgICAgICAgICAgICAgICAgIGChYeIiIiJiYmJiYmJiYmJiYmJiYmKioqJiYmKioqKiomJiYmJiYmJiYmJiYqJiYmIiIiIiYiHhYKBgICAgICAgICAgICAgICAf39/f35+fn5+f4GDhIWFhoeHh4eHh4eHh4eHh4aGhoaAgICAgICAgICAgICAgICAgICAgICAgYOGh4iIiImJiYmJiYmJiYmJiYmJiYqKioqJiYqKioqKiYmJioqKiomJiYmKioqKiYiIiIaFhIKBgICAgICAgICAgICAgICAgIB/f39+fn5+fn5+gYOEhYWGh4eHh4eHh4eHh4eGhoaGhoCAgICAgICAgICAgICAgICAgICAgICBg4aIiIiIiYmJiYmJiYmJiYmJiYmJiYqKioqKioqKioqKiYmKioqKiYmJiYmKioqJiIeGg4KBgICAgICAgICAgICAgICAgICAf39/f35+fn59fX6Bg4SFhYaHh4eHh4eHh4eHhoaGhoaG";
    public const string Tiny = "AAcOFRwjKjE4P0ZNVFtiaXB3foWMk5qhqK+2vcTL0tng5+71/AMKERgfJi00O0JJUFdeZWxzeoGIj5adpKuyuQ==";
    public const string TinyRow = "goKCgoGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgA==";
    public const string TinyCol = "gYGBgYGBgYGBgYGBgYGBgYKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCg4ODg4ODg4ODg4ODg4ODg4ODg4ODgw==";
}
