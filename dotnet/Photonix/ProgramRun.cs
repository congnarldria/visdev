using System.Diagnostics;
using System.Globalization;
using System.IO;
using Vizion;

namespace Photonix;

/// <summary>一行一個敘述。能做的算子呼叫 Vizion.Operators，做不到就停在那一行。</summary>
sealed class ProgramRun
{
    public Dictionary<string, object> Vars { get; } = new(StringComparer.Ordinal);
    public string? ProjectFolder { get; set; }
    public int Pc { get; set; } = 1;
    public bool Done { get; private set; }
    public string? Error { get; private set; }
    public int ErrorLine { get; private set; }
    public bool Cancel { get; set; }
    public int BreakSkip { get; set; }
    public int Steps { get; private set; }
    public Dictionary<int, (double Ms, int Count)> Times { get; } = new();
    public ImageBuffer? Image { get; private set; }
    public Overlay[] Shapes { get; private set; } = [];
    public List<string> Messages { get; } = [];

    public void Reset()
    {
        Vars.Clear();
        Pc = 1;
        Done = false;
        Error = null;
        ErrorLine = 0;
        Cancel = false;
        BreakSkip = 0;
        Steps = 0;
        Times.Clear();
        Image = null;
        Shapes = [];
        Messages.Clear();
    }

    public void MoveTo(int line)
    {
        Error = null;
        ErrorLine = 0;
        Done = false;
        BreakSkip = 0;
        Cancel = false;
        Pc = Math.Max(1, line);
    }

    public Halt Step(string[] lines, bool trace)
    {
        if (Error != null)
            return Halt.Error;
        if (Done)
            return Halt.Done;
        Halt arrived = Arrive(lines, breakpoints: null);
        if (arrived != Halt.None)
            return arrived;
        return ExecuteOne(lines, trace);
    }

    public Halt Run(string[] lines, IReadOnlySet<int> breakpoints, bool trace, int maxSteps)
    {
        int taken = 0;
        while (taken < maxSteps)
        {
            if (Cancel)
                return Halt.Stopped;
            if (Error != null)
                return Halt.Error;
            if (Done)
                return Halt.Done;
            if (Pc >= 1 && Pc <= lines.Length && breakpoints.Contains(Pc) && BreakSkip != Pc)
            {
                BreakSkip = Pc;
                return Halt.Breakpoint;
            }
            Halt arrived = Arrive(lines, breakpoints);
            if (arrived != Halt.None)
                return arrived;
            Halt one = ExecuteOne(lines, trace);
            taken++;
            if (one != Halt.None)
                return one;
        }
        return Halt.Yield;
    }

    Halt Arrive(string[] lines, IReadOnlySet<int>? breakpoints)
    {
        while (Pc <= lines.Length && IsSkippable(lines[Pc - 1]))
        {
            if (breakpoints != null && breakpoints.Contains(Pc) && BreakSkip != Pc)
            {
                BreakSkip = Pc;
                return Halt.Breakpoint;
            }
            Pc++;
        }
        if (Pc > lines.Length)
        {
            Done = true;
            return Halt.Done;
        }
        if (breakpoints != null && breakpoints.Contains(Pc) && BreakSkip != Pc)
        {
            BreakSkip = Pc;
            return Halt.Breakpoint;
        }
        return Halt.None;
    }

    Halt ExecuteOne(string[] lines, bool trace)
    {
        int line = Pc;
        string raw = lines[line - 1];
        var watch = Stopwatch.StartNew();
        try
        {
            if (trace)
                Messages.Add("第 " + line + " 行  " + raw.Trim());
            Execute(raw);
            watch.Stop();
            Note(line, watch.Elapsed.TotalMilliseconds);
            Steps++;
            BreakSkip = 0;
            Pc = line + 1;
            if (Pc > lines.Length)
            {
                Done = true;
                return Halt.Done;
            }
            return Halt.None;
        }
        catch (Exception ex)
        {
            Error = ex.Message;
            ErrorLine = line;
            Pc = line;
            return Halt.Error;
        }
    }

    static bool IsSkippable(string raw)
    {
        string text = raw.Trim();
        return text.Length == 0 || text.StartsWith('*') || text.StartsWith("//");
    }

    void Execute(string raw)
    {
        string text = raw.Trim();
        var assign = System.Text.RegularExpressions.Regex.Match(text, @"^([A-Za-z_]\w*)\s*:=\s*(.+)$");
        if (assign.Success)
        {
            Vars[assign.Groups[1].Value] = Eval(assign.Groups[2].Value.Trim());
            return;
        }
        ParsedCall? call = OperatorCall.ParseLine(text);
        if (call == null)
            throw new InvalidOperationException("看不懂這一行");
        Dispatch(call.Value.Name, call.Value.Args);
    }

    void Dispatch(string name, string[] args)
    {
        string bare = name.Contains('.') ? name.Split('.')[^1] : name;
        switch (bare.ToLowerInvariant())
        {
            case "read_image":
                Need(args, 2);
                var image = Operators.ReadImage(Resolve(Unquote(args[1]), ProjectFolder));
                Set(args[0], image);
                Image = image;
                Shapes = [];
                return;
            case "threshold":
                Need(args, 4);
                var region = Operators.Threshold(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], region);
                Show(region);
                return;
            case "connection":
                Need(args, 2);
                double distance = args.Length > 2 ? Num(args[2]) : 1;
                Region[] parts = Operators.Connection(RegionOf(args[0]), distance);
                Set(args[1], parts);
                Show(parts);
                return;
            case "opencv_connection":
                Need(args, 3);
                double opencvDistance = args.Length > 3 ? Num(args[3]) : 1;
                Region[] opencvParts = Operators.OpencvConnection(RegionOf(args[0]), IntOf(args[2]), opencvDistance);
                Set(args[1], opencvParts);
                Show(opencvParts);
                return;
            case "watersheds":
                Need(args, 3);
                var shed = Operators.Watersheds(ImageOf(args[0]));
                Set(args[1], shed.Basins);
                Set(args[2], shed.Lines);
                Show(shed.Basins);
                return;
            case "watersheds_threshold":
                Need(args, 3);
                Region[] mergedBasins = Operators.WatershedsThreshold(ImageOf(args[0]), Num(args[2]));
                Set(args[1], mergedBasins);
                Show(mergedBasins);
                return;
            case "count_obj":
                Need(args, 2);
                int count = Get(args[0]) is Region[] many ? Operators.Count(many) : Operators.Count(RegionOf(args[0]));
                Set(args[1], (double)count);
                return;
            case "area_center":
                Need(args, 4);
                Operators.AreaCenter[] centers = Get(args[0]) is Region[] list
                    ? Operators.AreaCenterOf(list)
                    : Operators.AreaCenterOf(RegionOf(args[0]));
                Set(args[1], centers.Select(item => (double)item.Area).ToArray());
                Set(args[2], centers.Select(item => item.Row).ToArray());
                Set(args[3], centers.Select(item => item.Column).ToArray());
                return;
            case "smallest_rectangle1":
                Need(args, 5);
                AxisRectangle[] boxes = Get(args[0]) is Region[] regions
                    ? Operators.Bounds(regions)
                    : Operators.Bounds(RegionOf(args[0]));
                Set(args[1], boxes.Select(item => (double)item.Row1).ToArray());
                Set(args[2], boxes.Select(item => (double)item.Column1).ToArray());
                Set(args[3], boxes.Select(item => (double)item.Row2).ToArray());
                Set(args[4], boxes.Select(item => (double)item.Column2).ToArray());
                return;
            case "intensity":
                Need(args, 4);
                Intensity[] stats = Get(args[0]) is Region[] areas
                    ? Operators.IntensityOf(areas, ImageOf(args[1]))
                    : Operators.IntensityOf(RegionOf(args[0]), ImageOf(args[1]));
                Set(args[2], stats.Select(item => item.Mean).ToArray());
                Set(args[3], stats.Select(item => item.Deviation).ToArray());
                return;
            case "mean_image":
                Need(args, 4);
                var mean = Operators.MeanImage(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], mean);
                Image = mean;
                return;
            case "gauss_image":
                Need(args, 3);
                var smooth = Operators.GaussImage(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], smooth);
                Image = smooth;
                return;
            case "rgb1_to_gray":
                Need(args, 2);
                var gray = Operators.Rgb1ToGray(ImageOf(args[0]));
                Set(args[1], gray);
                Image = gray;
                return;
            case "invert_image":
                Need(args, 2);
                var inverted = Operators.InvertImage(ImageOf(args[0]));
                Set(args[1], inverted);
                Image = inverted;
                return;
            case "scale_image":
                Need(args, 4);
                var scaled = Operators.ScaleImage(ImageOf(args[0]), Num(args[2]), Num(args[3]));
                Set(args[1], scaled);
                Image = scaled;
                return;
            case "median_image":
                Need(args, 3);
                var median = Operators.MedianImage(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], median);
                Image = median;
                return;
            case "add_image":
                Need(args, 5);
                var added = Operators.AddImage(ImageOf(args[0]), ImageOf(args[1]), Num(args[3]), Num(args[4]));
                Set(args[2], added);
                Image = added;
                return;
            case "sub_image":
                Need(args, 5);
                var subtracted = Operators.SubImage(ImageOf(args[0]), ImageOf(args[1]), Num(args[3]), Num(args[4]));
                Set(args[2], subtracted);
                Image = subtracted;
                return;
            case "mult_image":
                Need(args, 5);
                var multiplied = Operators.MultImage(ImageOf(args[0]), ImageOf(args[1]), Num(args[3]), Num(args[4]));
                Set(args[2], multiplied);
                Image = multiplied;
                return;
            case "abs_diff_image":
                Need(args, 4);
                var difference = Operators.AbsDiffImage(ImageOf(args[0]), ImageOf(args[1]), Num(args[3]));
                Set(args[2], difference);
                Image = difference;
                return;
            case "min_image":
                Need(args, 3);
                var darker = Operators.MinImage(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], darker);
                Image = darker;
                return;
            case "max_image":
                Need(args, 3);
                var brighter = Operators.MaxImage(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], brighter);
                Image = brighter;
                return;
            case "div_image":
                Need(args, 5);
                var divided = Operators.DivImage(ImageOf(args[0]), ImageOf(args[1]), Num(args[3]), Num(args[4]));
                Set(args[2], divided);
                Image = divided;
                return;
            case "emphasize":
                Need(args, 5);
                var sharp = Operators.Emphasize(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), Num(args[4]));
                Set(args[1], sharp);
                Image = sharp;
                return;
            case "equ_histo_image":
                Need(args, 2);
                var equalized = Operators.EquHistoImage(ImageOf(args[0]));
                Set(args[1], equalized);
                Image = equalized;
                return;
            case "scale_image_max":
                Need(args, 2);
                var stretched = Operators.ScaleImageMax(ImageOf(args[0]));
                Set(args[1], stretched);
                Image = stretched;
                return;
            case "illuminate":
                Need(args, 5);
                var flattened = Operators.Illuminate(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), Num(args[4]));
                Set(args[1], flattened);
                Image = flattened;
                return;
            case "count_channels":
                Need(args, 2);
                Set(args[1], (double)Operators.CountChannels(ImageOf(args[0])));
                return;
            case "access_channel":
                Need(args, 3);
                var channel = Operators.AccessChannel(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], channel);
                Image = channel;
                return;
            case "compose3":
                Need(args, 4);
                var composed = Operators.Compose3(ImageOf(args[0]), ImageOf(args[1]), ImageOf(args[2]));
                Set(args[3], composed);
                Image = composed;
                return;
            case "decompose3":
                Need(args, 4);
                ImageBuffer[] planes = Operators.Decompose3(ImageOf(args[0]));
                Set(args[1], planes[0]);
                Set(args[2], planes[1]);
                Set(args[3], planes[2]);
                return;
            case "trans_from_rgb":
                Need(args, 7);
                ImageBuffer[] converted = Operators.TransFromRgb(ImageOf(args[0]), ImageOf(args[1]), ImageOf(args[2]), ColorName(args[6]));
                Set(args[3], converted[0]);
                Set(args[4], converted[1]);
                Set(args[5], converted[2]);
                return;
            case "append_channel":
                Need(args, 3);
                var extended = Operators.AppendChannel(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], extended);
                Image = extended;
                return;
            case "trans_to_rgb":
                Need(args, 7);
                ImageBuffer[] restored = Operators.TransToRgb(ImageOf(args[0]), ImageOf(args[1]), ImageOf(args[2]), ColorName(args[6]));
                Set(args[3], restored[0]);
                Set(args[4], restored[1]);
                Set(args[5], restored[2]);
                return;
            case "cfa_to_rgb":
                Need(args, 3);
                var demosaic = Operators.CfaToRgb(ImageOf(args[0]), Word(args[2]));
                Set(args[1], demosaic);
                Image = demosaic;
                return;
            case "harmonic_interpolation":
                Need(args, 3);
                var inpainted = Operators.HarmonicInterpolation(ImageOf(args[0]), RegionOf(args[1]));
                Set(args[2], inpainted);
                Image = inpainted;
                return;
            case "bilateral_filter":
                Need(args, 4);
                var bilateral = Operators.BilateralFilter(ImageOf(args[0]), Num(args[2]), Num(args[3]));
                Set(args[1], bilateral);
                Image = bilateral;
                return;
            case "add_noise_white":
                Need(args, 4);
                double whiteSeed = args.Length > 4 ? Num(args[4]) : 1;
                var white = Operators.AddNoiseWhite(ImageOf(args[0]), Num(args[2]), Word(args[3]), whiteSeed);
                Set(args[1], white);
                Image = white;
                return;
            case "isotropic_diffusion":
                Need(args, 4);
                var diffused = Operators.IsotropicDiffusion(ImageOf(args[0]), Num(args[2]), Num(args[3]));
                Set(args[1], diffused);
                Image = diffused;
                return;
            case "add_noise_salt_pepper":
                Need(args, 4);
                var pepper = Operators.AddNoiseSaltPepper(ImageOf(args[0]), Num(args[2]), Num(args[3]));
                Set(args[1], pepper);
                Image = pepper;
                return;
            case "optical_flow_mg":
                Need(args, 4);
                double flowScale = args.Length > 4 ? Num(args[4]) : 1;
                var flow = Operators.OpticalFlowMg(ImageOf(args[0]), ImageOf(args[1]), flowScale);
                Set(args[2], flow.RowFlow);
                Set(args[3], flow.ColFlow);
                Image = flow.ColFlow;
                return;
            case "pow_image":
                Need(args, 3);
                var powered = Operators.PowImage(ImageOf(args[0]), Num(args[2]));
                Set(args[1], powered);
                Image = powered;
                return;
            case "sqrt_image":
                Need(args, 2);
                var rooted = Operators.SqrtImage(ImageOf(args[0]));
                Set(args[1], rooted);
                Image = rooted;
                return;
            case "log_image":
                Need(args, 2);
                var logged = Operators.LogImage(ImageOf(args[0]), args.Length > 2 ? Word(args[2]) : "scaled");
                Set(args[1], logged);
                Image = logged;
                return;
            case "exp_image":
                Need(args, 2);
                var expanded = Operators.ExpImage(ImageOf(args[0]), args.Length > 2 ? Word(args[2]) : "scaled");
                Set(args[1], expanded);
                Image = expanded;
                return;
            case "gamma_image":
                Need(args, 3);
                var corrected = Operators.GammaImage(
                    ImageOf(args[0]),
                    Num(args[2]),
                    args.Length > 3 ? Num(args[3]) : 0,
                    args.Length > 4 ? Num(args[4]) : 0,
                    args.Length > 5 ? Num(args[5]) : 255,
                    args.Length <= 6 || EncodeFlag(args[6]));
                Set(args[1], corrected);
                Image = corrected;
                return;
            case "abs_image":
                Need(args, 2);
                var centered = Operators.AbsImage(ImageOf(args[0]));
                Set(args[1], centered);
                Image = centered;
                return;
            case "scale_image_range":
                Need(args, 4);
                var ranged = Operators.ScaleImageRange(ImageOf(args[0]), Num(args[2]), Num(args[3]));
                Set(args[1], ranged);
                Image = ranged;
                return;
            case "bit_and":
                Need(args, 3);
                var maskedAnd = Operators.BitAnd(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], maskedAnd);
                Image = maskedAnd;
                return;
            case "bit_or":
                Need(args, 3);
                var maskedOr = Operators.BitOr(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], maskedOr);
                Image = maskedOr;
                return;
            case "bit_xor":
                Need(args, 3);
                var maskedXor = Operators.BitXor(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], maskedXor);
                Image = maskedXor;
                return;
            case "bit_not":
                Need(args, 2);
                var flipped = Operators.BitNot(ImageOf(args[0]));
                Set(args[1], flipped);
                Image = flipped;
                return;
            case "bit_mask":
                Need(args, 3);
                var masked = Operators.BitMask(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], masked);
                Image = masked;
                return;
            case "bit_slice":
                Need(args, 3);
                var sliced = Operators.BitSlice(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], sliced);
                Image = sliced;
                return;
            case "bit_lshift":
                Need(args, 2);
                var shiftedLeft = Operators.BitLShift(ImageOf(args[0]), args.Length > 2 ? IntOf(args[2]) : 1);
                Set(args[1], shiftedLeft);
                Image = shiftedLeft;
                return;
            case "bit_rshift":
                Need(args, 2);
                var shiftedRight = Operators.BitRShift(ImageOf(args[0]), args.Length > 2 ? IntOf(args[2]) : 1);
                Set(args[1], shiftedRight);
                Image = shiftedRight;
                return;
            case "highpass_image":
                Need(args, 4);
                var passed = Operators.HighpassImage(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], passed);
                Image = passed;
                return;
            case "deviation_image":
                Need(args, 4);
                var deviated = Operators.DeviationImage(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], deviated);
                Image = deviated;
                return;
            case "sigma_image":
                Need(args, 4);
                var sigma = Operators.SigmaImage(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], sigma);
                Image = sigma;
                return;
            case "gray_range_rect":
                Need(args, 4);
                var spanned = Operators.GrayRangeRect(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], spanned);
                Image = spanned;
                return;
            case "laplace":
                Need(args, 2);
                var laplacian = Operators.Laplace(
                    ImageOf(args[0]),
                    args.Length > 2 ? Word(args[2]) : "absolute",
                    args.Length > 3 ? IntOf(args[3]) : 3,
                    args.Length > 4 ? Word(args[4]) : "n_4");
                Set(args[1], laplacian);
                Image = laplacian;
                return;
            case "lut_trans":
                Need(args, 3);
                var looked = Operators.LutTrans(ImageOf(args[0]), LutOf(args[2]));
                Set(args[1], looked);
                Image = looked;
                return;
            case "rgb3_to_gray":
                Need(args, 4);
                var weighted = Operators.Rgb3ToGray(ImageOf(args[0]), ImageOf(args[1]), ImageOf(args[2]));
                Set(args[3], weighted);
                Image = weighted;
                return;
            case "gen_image_proto":
                Need(args, 3);
                var cleared = Operators.GenImageProto(ImageOf(args[0]), Num(args[2]));
                Set(args[1], cleared);
                Image = cleared;
                return;
            case "paint_gray":
                Need(args, 3);
                var painted = Operators.PaintGray(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], painted);
                Image = painted;
                return;
            case "overpaint_gray":
                Need(args, 3);
                var covered = Operators.OverpaintGray(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], covered);
                Image = covered;
                return;
            case "rank_rect":
                Need(args, 5);
                var ranked = Operators.RankRect(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]));
                Set(args[1], ranked);
                Image = ranked;
                return;
            case "median_rect":
                Need(args, 4);
                var medianRect = Operators.MedianRect(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), args.Length > 4 ? Word(args[4]) : "continued");
                Set(args[1], medianRect);
                Image = medianRect;
                return;
            case "prewitt_amp":
                Need(args, 2);
                var prewitt = Operators.PrewittAmp(ImageOf(args[0]));
                Set(args[1], prewitt);
                Image = prewitt;
                return;
            case "roberts":
                Need(args, 2);
                var robertsEdge = Operators.Roberts(ImageOf(args[0]), args.Length > 2 ? Word(args[2]) : "sum_sqrt");
                Set(args[1], robertsEdge);
                Image = robertsEdge;
                return;
            case "binomial_filter":
                Need(args, 2);
                var binomial = Operators.BinomialFilter(ImageOf(args[0]), args.Length > 2 ? IntOf(args[2]) : 3, args.Length > 3 ? IntOf(args[3]) : 3);
                Set(args[1], binomial);
                Image = binomial;
                return;
            case "kirsch_amp":
                Need(args, 2);
                var kirsch = Operators.KirschAmp(ImageOf(args[0]));
                Set(args[1], kirsch);
                Image = kirsch;
                return;
            case "frei_amp":
                Need(args, 2);
                var frei = Operators.FreiAmp(ImageOf(args[0]));
                Set(args[1], frei);
                Image = frei;
                return;
            case "robinson_amp":
                Need(args, 2);
                var robinsonAmp = Operators.RobinsonAmp(ImageOf(args[0]));
                Set(args[1], robinsonAmp);
                Image = robinsonAmp;
                return;
            case "robinson_dir":
                Need(args, 2);
                var robinsonDir = Operators.RobinsonDir(ImageOf(args[0]));
                Set(args[1], robinsonDir);
                Image = robinsonDir;
                return;
            case "atan2_image":
                Need(args, 3);
                var aimed = Operators.Atan2Image(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], aimed);
                Image = aimed;
                return;
            case "midrange_image":
                Need(args, 4);
                var midrange = Operators.MidrangeImage(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], midrange);
                Image = midrange;
                return;
            case "sin_image":
                Need(args, 2);
                var sined = Operators.SinImage(ImageOf(args[0]));
                Set(args[1], sined);
                Image = sined;
                return;
            case "cos_image":
                Need(args, 2);
                var cosined = Operators.CosImage(ImageOf(args[0]));
                Set(args[1], cosined);
                Image = cosined;
                return;
            case "tan_image":
                Need(args, 2);
                var taned = Operators.TanImage(ImageOf(args[0]));
                Set(args[1], taned);
                Image = taned;
                return;
            case "smooth_image":
                Need(args, 2);
                var smoothed = Operators.SmoothImage(ImageOf(args[0]), args.Length > 2 ? Word(args[2]) : "mean", args.Length > 3 ? IntOf(args[3]) : 3);
                Set(args[1], smoothed);
                Image = smoothed;
                return;
            case "gen_image_gray_ramp":
                Need(args, 8);
                var ramp = Operators.GrayRamp(Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), IntOf(args[6]), IntOf(args[7]));
                Set(args[0], ramp);
                Image = ramp;
                return;
            case "tile_images":
                Need(args, 3);
                var tiled = Operators.TileImages(ImageOf(args[0]), ImageOf(args[1]), args.Length > 3 ? Word(args[3]) : "horizontal");
                Set(args[2], tiled);
                Image = tiled;
                return;
            case "convol_image":
                Need(args, 3);
                var convolved = ConvolOf(args);
                Set(args[1], convolved);
                Image = convolved;
                return;
            case "asin_image":
                Need(args, 2);
                var asined = Operators.AsinImage(ImageOf(args[0]));
                Set(args[1], asined);
                Image = asined;
                return;
            case "acos_image":
                Need(args, 2);
                var acosed = Operators.AcosImage(ImageOf(args[0]));
                Set(args[1], acosed);
                Image = acosed;
                return;
            case "atan_image":
                Need(args, 2);
                var ataned = Operators.AtanImage(ImageOf(args[0]));
                Set(args[1], ataned);
                Image = ataned;
                return;
            case "bandpass_image":
                Need(args, 4);
                var band = Operators.BandpassImage(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], band);
                Image = band;
                return;
            case "add_image_border":
                Need(args, 3);
                var framed = Operators.AddImageBorder(ImageOf(args[0]), IntOf(args[2]), args.Length > 3 ? IntOf(args[3]) : 0);
                Set(args[1], framed);
                Image = framed;
                return;
            case "gen_gauss_pyramid":
                Need(args, 2);
                var pyramid = Operators.GaussPyramid(ImageOf(args[0]), args.Length > 2 ? Word(args[2]) : "constant", args.Length > 3 ? Num(args[3]) : 0.5);
                Set(args[1], pyramid);
                Image = pyramid;
                return;
            case "entropy_image":
                Need(args, 4);
                var entropy = Operators.EntropyImage(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], entropy);
                Image = entropy;
                return;
            case "set_grayval":
                Need(args, 5);
                var edited = Operators.SetGrayval(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]));
                Set(args[1], edited);
                Image = edited;
                return;
            case "get_image_type":
                Need(args, 2);
                Set(args[1], Operators.ImageType(ImageOf(args[0])));
                return;
            case "channels_to_image":
                Need(args, 4);
                var bundled = Operators.ChannelsToImage(ImageOf(args[0]), ImageOf(args[1]), ImageOf(args[2]));
                Set(args[3], bundled);
                Image = bundled;
                return;
            case "expand_domain_gray":
                Need(args, 4);
                var widened = Operators.ExpandDomainGray(ImageOf(args[0]), IntOf(args[2]), Num(args[3]));
                Set(args[1], widened);
                Image = widened;
                return;
            case "equ_histo_image_rect":
                Need(args, 6);
                var rectEqu = Operators.EquHistoImageRect(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]), IntOf(args[5]));
                Set(args[1], rectEqu);
                Image = rectEqu;
                return;
            case "gray_inside":
                Need(args, 2);
                var inside = Operators.GrayInside(ImageOf(args[0]));
                Set(args[1], inside);
                Image = inside;
                return;
            case "rank_image":
                Need(args, 2);
                var diskRank = Operators.RankImage(ImageOf(args[0]), args.Length > 2 ? IntOf(args[2]) : 1, args.Length > 3 ? IntOf(args[3]) : 0);
                Set(args[1], diskRank);
                Image = diskRank;
                return;
            case "gen_image_surface_first_order":
                Need(args, 9);
                var surface = Operators.SurfaceFirst(Word(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), IntOf(args[7]), IntOf(args[8]));
                Set(args[0], surface);
                Image = surface;
                return;
            case "gen_image_surface_second_order":
                Need(args, 12);
                var curved = Operators.SurfaceSecond(
                    Word(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7]),
                    Num(args[8]), Num(args[9]), IntOf(args[10]), IntOf(args[11]));
                Set(args[0], curved);
                Image = curved;
                return;
            case "region_to_mean":
                Need(args, 3);
                var averaged = Operators.RegionToMean(ImageOf(args[0]), RegionsOf(args[1]));
                Set(args[2], averaged);
                Image = averaged;
                return;
            case "gray_dilation":
                Need(args, 3);
                var seMax = Operators.GrayDilation(ImageOf(args[0]), RegionOf(args[1]));
                Set(args[2], seMax);
                Image = seMax;
                return;
            case "gray_erosion":
                Need(args, 3);
                var seMin = Operators.GrayErosion(ImageOf(args[0]), RegionOf(args[1]));
                Set(args[2], seMin);
                Image = seMin;
                return;
            case "gray_opening":
                Need(args, 3);
                var seOpened = Operators.GrayOpening(ImageOf(args[0]), RegionOf(args[1]));
                Set(args[2], seOpened);
                Image = seOpened;
                return;
            case "gray_closing":
                Need(args, 3);
                var seClosed = Operators.GrayClosing(ImageOf(args[0]), RegionOf(args[1]));
                Set(args[2], seClosed);
                Image = seClosed;
                return;
            case "gray_dilation_shape":
                Need(args, 5);
                var shapeMax = Operators.GrayDilationShape(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), Word(args[4]));
                Set(args[1], shapeMax);
                Image = shapeMax;
                return;
            case "gray_erosion_shape":
                Need(args, 5);
                var shapeMin = Operators.GrayErosionShape(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), Word(args[4]));
                Set(args[1], shapeMin);
                Image = shapeMin;
                return;
            case "gray_opening_shape":
                Need(args, 5);
                var shapeOpened = Operators.GrayOpeningShape(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), Word(args[4]));
                Set(args[1], shapeOpened);
                Image = shapeOpened;
                return;
            case "gray_closing_shape":
                Need(args, 5);
                var shapeClosed = Operators.GrayClosingShape(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), Word(args[4]));
                Set(args[1], shapeClosed);
                Image = shapeClosed;
                return;
            case "mean_image_shape":
                Need(args, 3);
                var maskMean = Operators.MeanImageShape(ImageOf(args[0]), RegionOf(args[1]));
                Set(args[2], maskMean);
                Image = maskMean;
                return;
            case "derivate_gauss":
                Need(args, 4);
                var derivGauss = Operators.DerivGauss(ImageOf(args[0]), Num(args[2]), Word(args[3]));
                Set(args[1], derivGauss);
                Image = derivGauss;
                return;
            case "texture_laws":
                Need(args, 3);
                var lawsTex = Operators.TextureLaws(ImageOf(args[0]), Word(args[2]), args.Length > 3 ? IntOf(args[3]) : 0, args.Length > 4 ? IntOf(args[4]) : 5);
                Set(args[1], lawsTex);
                Image = lawsTex;
                return;
            case "polar_trans_image":
                Need(args, 6);
                var polarOut = Operators.PolarTransImage(ImageOf(args[0]), Num(args[2]), Num(args[3]), IntOf(args[4]), IntOf(args[5]));
                Set(args[1], polarOut);
                Image = polarOut;
                return;
            case "enhance_map":
                Need(args, 3);
                var enhanceMapped = Operators.EnhanceMap(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], enhanceMapped);
                Image = enhanceMapped;
                return;
            case "enhance_change":
                Need(args, 4);
                Operators.EnhanceChange(ImageOf(args[0]), ImageOf(args[1]), out double changeMean, out double changeMax);
                Set(args[2], changeMean);
                Set(args[3], changeMax);
                return;
            case "enhance_hot":
                Need(args, 3);
                var hotRegion = Operators.EnhanceHot(ImageOf(args[0]), ImageOf(args[1]), args.Length > 3 ? Num(args[3]) : 10);
                Set(args[2], hotRegion);
                Show(hotRegion);
                return;
            case "diff_region":
                Need(args, 3);
                var defectRegion = Operators.DiffRegion(ImageOf(args[0]), ImageOf(args[1]), args.Length > 3 ? Num(args[3]) : 20);
                Set(args[2], defectRegion);
                Show(defectRegion);
                return;
            case "diff_amount":
                Need(args, 4);
                Operators.DiffAmount(ImageOf(args[0]), ImageOf(args[1]), out double diffMean, out double diffMax);
                Set(args[2], diffMean);
                Set(args[3], diffMax);
                return;
            case "edge_enhance":
                Need(args, 2);
                var edgeBoost = Operators.EdgeEnhance(
                    ImageOf(args[0]),
                    args.Length > 2 ? Num(args[2]) : 1.2,
                    args.Length > 3 ? Num(args[3]) : 1,
                    args.Length > 4 ? Num(args[4]) : 2,
                    args.Length > 5 ? Num(args[5]) : 0);
                Set(args[1], edgeBoost);
                Image = edgeBoost;
                return;
            case "edge_residual":
                Need(args, 2);
                var edgeRemain = Operators.EdgeResidual(ImageOf(args[0]), args.Length > 2 ? Num(args[2]) : 1.2, args.Length > 3 ? Num(args[3]) : 2);
                Set(args[1], edgeRemain);
                Image = edgeRemain;
                return;
            case "edge_band":
                Need(args, 2);
                var bandBoost = Operators.EdgeBand(
                    ImageOf(args[0]),
                    args.Length > 2 ? Num(args[2]) : 0.8,
                    args.Length > 3 ? Num(args[3]) : 2.4,
                    args.Length > 4 ? Num(args[4]) : 1,
                    args.Length > 5 ? Num(args[5]) : 2);
                Set(args[1], bandBoost);
                Image = bandBoost;
                return;
            case "edge_masked":
                Need(args, 2);
                var maskedEdge = Operators.EdgeMasked(
                    ImageOf(args[0]),
                    args.Length > 2 ? Num(args[2]) : 1.2,
                    args.Length > 3 ? Num(args[3]) : 1,
                    args.Length > 4 ? Num(args[4]) : 30);
                Set(args[1], maskedEdge);
                Image = maskedEdge;
                return;
            case "edge_preserve":
                Need(args, 2);
                var preservedFlat = Operators.EdgePreserve(
                    ImageOf(args[0]),
                    args.Length > 2 ? Num(args[2]) : 1.2,
                    args.Length > 3 ? Num(args[3]) : 30);
                Set(args[1], preservedFlat);
                Image = preservedFlat;
                return;
            case "anisotropic_diffusion":
                Need(args, 6);
                var anisoGray = Operators.Anisotropic(
                    ImageOf(args[0]), Word(args[2]), Num(args[3]), Num(args[4]), IntOf(args[5]));
                Set(args[1], anisoGray);
                Image = anisoGray;
                return;
            case "shock_filter":
                Need(args, 6);
                var shocked = Operators.ShockFilter(
                    ImageOf(args[0]), Num(args[2]), IntOf(args[3]), Word(args[4]), Num(args[5]));
                Set(args[1], shocked);
                Image = shocked;
                return;
            case "guided_filter":
                Need(args, 2);
                var guidedOut = Operators.GuidedFilter(
                    ImageOf(args[0]), args.Length > 2 ? IntOf(args[2]) : 8, args.Length > 3 ? Num(args[3]) : 800);
                Set(args[1], guidedOut);
                Image = guidedOut;
                return;
            case "frangi":
                Need(args, 2);
                var vesselMap = Operators.Frangi(
                    ImageOf(args[0]),
                    args.Length > 2 ? Num(args[2]) : 1,
                    args.Length > 3 ? Num(args[3]) : 1,
                    args.Length > 4 ? Word(args[4]) : "dark");
                Set(args[1], vesselMap);
                Image = vesselMap;
                return;
            case "emphasize_clahe":
                Need(args, 2);
                var claheOut = Operators.EmphasizeClahe(
                    ImageOf(args[0]), args.Length > 2 ? Num(args[2]) : 8, args.Length > 3 ? IntOf(args[3]) : 8);
                Set(args[1], claheOut);
                Image = claheOut;
                return;
            case "correlation_image":
                Need(args, 3);
                var scoreImage = Operators.CorrelationImage(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], scoreImage);
                Image = scoreImage;
                return;
            case "convol_fft":
                Need(args, 3);
                var fftConvol = Operators.ConvolFft(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], fftConvol);
                Image = fftConvol;
                return;
            case "gen_complex_const":
                Need(args, 5);
                var madeSpectrum = Operators.GenComplexConst(Num(args[0]), Num(args[1]), IntOf(args[2]), IntOf(args[3]));
                Set(args[4], madeSpectrum);
                return;
            case "fft_image":
                Need(args, 2);
                var spectrum = Operators.FftImage(ImageOf(args[0]));
                Set(args[1], spectrum);
                return;
            case "fft_image_inv":
                Need(args, 2);
                var spatial = Operators.FftImageInv(ComplexOf(args[1]));
                Set(args[0], spatial);
                Image = spatial;
                return;
            case "phase_correlation":
                Need(args, 5);
                var phase = Operators.PhaseCorrelation(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], phase.Row);
                Set(args[3], phase.Column);
                Set(args[4], phase.Score);
                return;
            case "align_translation":
                Need(args, 6);
                var aligned = Operators.AlignTranslation(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], aligned.Aligned);
                Set(args[3], aligned.Row);
                Set(args[4], aligned.Column);
                Set(args[5], aligned.Score);
                Image = aligned.Aligned;
                return;
            case "locate_template":
                Need(args, 5);
                var found = Operators.LocateTemplate(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], found.Row);
                Set(args[3], found.Column);
                Set(args[4], found.Score);
                return;
            case "get_complex":
                Need(args, 5);
                Operators.GetComplex(ComplexOf(args[0]), Num(args[1]), Num(args[2]), out double readReal, out double readImag);
                Set(args[3], readReal);
                Set(args[4], readImag);
                return;
            case "fftshift":
                Need(args, 2);
                var shiftedSpectrum = Operators.FftShift(ComplexOf(args[0]), args.Length > 2 ? Word(args[1]) : "center");
                Set(args.Length > 2 ? args[2] : args[1], shiftedSpectrum);
                return;
            case "scale_fft":
                Need(args, 3);
                var scaledSpectrum = Operators.ScaleFft(ComplexOf(args[0]), Num(args[1]));
                Set(args[2], scaledSpectrum);
                return;
            case "conj_fft":
                Need(args, 2);
                var conjugated = Operators.ConjFft(ComplexOf(args[0]));
                Set(args[1], conjugated);
                return;
            case "add_fft":
                Need(args, 3);
                var summedSpectrum = Operators.AddFft(ComplexOf(args[0]), ComplexOf(args[1]));
                Set(args[2], summedSpectrum);
                return;
            case "sub_fft":
                Need(args, 3);
                var diffSpectrum = Operators.SubFft(ComplexOf(args[0]), ComplexOf(args[1]));
                Set(args[2], diffSpectrum);
                return;
            case "mult_fft":
                Need(args, 3);
                var productSpectrum = Operators.MultFft(ComplexOf(args[0]), ComplexOf(args[1]));
                Set(args[2], productSpectrum);
                return;
            case "div_fft":
                Need(args, 3);
                var quotientSpectrum = Operators.DivFft(ComplexOf(args[0]), ComplexOf(args[1]));
                Set(args[2], quotientSpectrum);
                return;
            case "mask_fft":
                Need(args, 2);
                var maskedSpectrum = Operators.MaskFft(ComplexOf(args[0]), args.Length > 2 ? Word(args[1]) : "dc");
                Set(args.Length > 2 ? args[2] : args[1], maskedSpectrum);
                return;
            case "fft_energy":
                Need(args, 2);
                var spectrumEnergy = Operators.FftEnergy(ComplexOf(args[0]));
                Set(args[1], spectrumEnergy);
                return;
            case "translate_fft":
                Need(args, 4);
                var phaseShift = Operators.TranslateFft(ComplexOf(args[0]), Num(args[1]), Num(args[2]));
                Set(args[3], phaseShift);
                return;
            case "normalize_fft":
                Need(args, 2);
                var unitSpectrum = Operators.NormalizeFft(ComplexOf(args[0]));
                Set(args[1], unitSpectrum);
                return;
            case "freq_filter":
                Need(args, 4);
                var bandSpectrum = Operators.FreqFilter(ComplexOf(args[0]), Word(args[1]), Num(args[2]));
                Set(args[3], bandSpectrum);
                return;
            case "freq_energy":
                Need(args, 3);
                var radiusEnergy = Operators.FreqEnergy(ComplexOf(args[0]), Num(args[1]));
                Set(args[2], radiusEnergy);
                return;
            case "complex_to_image":
                Need(args, 2);
                var viewedPlane = Operators.ComplexToImage(ComplexOf(args[1]), args.Length > 2 ? Word(args[2]) : "abs");
                Set(args[0], viewedPlane);
                Image = viewedPlane;
                return;
            case "local_max":
                Need(args, 2);
                var localPeaks = Operators.LocalMax(ImageOf(args[0]), args.Length > 2 ? Num(args[2]) : 0);
                Set(args[1], localPeaks);
                Show(localPeaks);
                return;
            case "local_min":
                Need(args, 2);
                var localValleys = Operators.LocalMin(ImageOf(args[0]), args.Length > 2 ? Num(args[2]) : 255);
                Set(args[1], localValleys);
                Show(localValleys);
                return;
            case "check_difference":
                Need(args, 5);
                var differMask = Operators.CheckDifference(ImageOf(args[0]), ImageOf(args[1]), Word(args[3]), Num(args[4]));
                Set(args[2], differMask);
                Show(differMask);
                return;
            case "zero_crossing":
                Need(args, 2);
                var crossMarks = Operators.ZeroCrossing(ImageOf(args[0]));
                Set(args[1], crossMarks);
                Show(crossMarks);
                return;
            case "fast_threshold":
                Need(args, 5);
                var longRuns = Operators.FastThreshold(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]));
                Set(args[1], longRuns);
                Show(longRuns);
                return;
            case "dyn_threshold":
                Need(args, 5);
                var dynRegion = Operators.DynThreshold(ImageOf(args[0]), ImageOf(args[1]), Num(args[3]), Word(args[4]));
                Set(args[2], dynRegion);
                Show(dynRegion);
                return;
            case "local_threshold":
                Need(args, 2);
                var localThresh = Operators.LocalThreshold(
                    ImageOf(args[0]),
                    args.Length > 2 ? Word(args[2]) : "mean",
                    args.Length > 3 ? Word(args[3]) : "dark",
                    args.Length > 4 ? IntOf(args[4]) : 3,
                    args.Length > 5 ? Num(args[5]) : 20);
                Set(args[1], localThresh);
                Show(localThresh);
                return;
            case "plateaus":
                Need(args, 2);
                var flatBlocks = Operators.Plateaus(ImageOf(args[0]), args.Length > 2 ? IntOf(args[2]) : 3);
                Set(args[1], flatBlocks);
                Show(flatBlocks);
                return;
            case "opencv_threshold":
                Need(args, 4);
                var cvBinary = Operators.OpenCvThreshold(ImageOf(args[0]), IntOf(args[2]), Word(args[3]));
                Set(args[1], cvBinary);
                Show(cvBinary);
                return;
            case "bin_threshold":
                Need(args, 2);
                var otsuRegion = Operators.BinThreshold(ImageOf(args[0]));
                Set(args[1], otsuRegion);
                Show(otsuRegion);
                return;
            case "hysteresis_threshold":
                Need(args, 5);
                var hysteresis = Operators.HysteresisThreshold(ImageOf(args[0]), Num(args[2]), Num(args[3]), Num(args[4]));
                Set(args[1], hysteresis);
                Show(hysteresis);
                return;
            case "var_threshold":
                Need(args, 7);
                var varRegion = Operators.VarThreshold(
                    ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), Num(args[4]), Num(args[5]), Word(args[6]));
                Set(args[1], varRegion);
                Show(varRegion);
                return;
            case "sauvola":
                Need(args, 2);
                var sauvolaRegion = Operators.Sauvola(
                    ImageOf(args[0]), args.Length > 2 ? IntOf(args[2]) : 15, args.Length > 3 ? Num(args[3]) : 0.5);
                Set(args[1], sauvolaRegion);
                Show(sauvolaRegion);
                return;
            case "dual_threshold":
                Need(args, 5);
                var dualParts = Operators.DualThreshold(ImageOf(args[0]), IntOf(args[2]), Num(args[3]), Num(args[4]));
                Set(args[1], dualParts);
                Show(dualParts);
                return;
            case "regiongrowing":
                Need(args, 6);
                var grownParts = Operators.RegionGrowing(ImageOf(args[0]), NumList(args[2]), NumList(args[3]), Num(args[4]), IntOf(args[5]));
                Set(args[1], grownParts);
                Show(grownParts);
                return;
            case "regiongrowing_mean":
                Need(args, 6);
                var grownMean = Operators.RegionGrowingMean(ImageOf(args[0]), NumList(args[2]), NumList(args[3]), Num(args[4]), IntOf(args[5]));
                Set(args[1], grownMean);
                Show(grownMean);
                return;
            case "regiongrowing_n":
                Need(args, 6);
                var grownByDistance = Operators.RegionGrowingN(ImageOf(args[0]), Word(args[2]), Num(args[3]), Num(args[4]), IntOf(args[5]));
                Set(args[1], grownByDistance);
                Show(grownByDistance);
                return;
            case "select_obj":
                Need(args, 3);
                double[] objIndex = NumList(args[2]);
                object objSource = Eval(args[0]);
                if (objSource is EdgePoint[][] objChains)
                {
                    EdgePoint[][] objPicked = Operators.SelectObj(objChains, objIndex);
                    Set(args[1], objPicked);
                    ShowEdges(objPicked);
                    return;
                }
                IReadOnlyList<Region> objRegions = objSource is Region[] objMany
                    ? objMany
                    : objSource is Region objOne
                        ? new[] { objOne }
                        : throw new InvalidOperationException("Objects 必須是區域");
                Region[] objSelected = Operators.SelectObj(objRegions, objIndex);
                Set(args[1], objSelected);
                Show(objSelected);
                return;
            case "histo_to_thresh":
                Need(args, 4);
                HistoThresholds histoBands = Operators.HistoToThresh(NumList(args[0]), Num(args[1]));
                Set(args[2], histoBands.MinThresh);
                Set(args[3], histoBands.MaxThresh);
                return;
            case "auto_threshold":
                Need(args, 3);
                Region[] autoParts = Operators.AutoThreshold(ImageOf(args[0]), Num(args[2]));
                Set(args[1], autoParts);
                Show(autoParts);
                return;
            case "char_threshold":
                Need(args, 6);
                Region characters = Operators.CharThreshold(ImageOf(args[0]), RegionOf(args[1]), Num(args[3]), Num(args[4]), out int charLevel);
                Set(args[2], characters);
                Set(args[5], (double)charLevel);
                Show(characters);
                return;
            case "binary_threshold":
                Need(args, 5);
                Region binaryRegion = Operators.BinaryThreshold(ImageOf(args[0]), Word(args[2]), Word(args[3]), out int binaryUsed);
                Set(args[1], binaryRegion);
                Set(args[4], (double)binaryUsed);
                Show(binaryRegion);
                return;
            case "dots_image":
                Need(args, 5);
                Region dotRegion = Operators.DotsImage(ImageOf(args[0]), IntOf(args[2]), Word(args[3]), Num(args[4]));
                Set(args[1], dotRegion);
                Show(dotRegion);
                return;
            case "gray_erosion_rect":
                Need(args, 4);
                ImageBuffer erodedRect = Operators.GrayErosionRect(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], erodedRect);
                Image = erodedRect;
                return;
            case "gray_dilation_rect":
                Need(args, 4);
                ImageBuffer dilatedRect = Operators.GrayDilationRect(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], dilatedRect);
                Image = dilatedRect;
                return;
            case "gray_erosion_circle":
                Need(args, 3);
                ImageBuffer erodedCircle = Operators.GrayErosionCircleImage(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], erodedCircle);
                Image = erodedCircle;
                return;
            case "gray_dilation_circle":
                Need(args, 3);
                ImageBuffer dilatedCircle = Operators.GrayDilationCircleImage(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], dilatedCircle);
                Image = dilatedCircle;
                return;
            case "gray_opening_circle":
                Need(args, 3);
                ImageBuffer openedCircleGray = Operators.GrayOpeningCircle(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], openedCircleGray);
                Image = openedCircleGray;
                return;
            case "gray_closing_circle":
                Need(args, 3);
                ImageBuffer closedCircleGray = Operators.GrayClosingCircle(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], closedCircleGray);
                Image = closedCircleGray;
                return;
            case "gray_tophat":
                Need(args, 3);
                ImageBuffer topHat = Operators.GrayTophat(ImageOf(args[0]), RegionOf(args[1]));
                Set(args[2], topHat);
                Image = topHat;
                return;
            case "gray_bothat":
                Need(args, 3);
                ImageBuffer botHat = Operators.GrayBothat(ImageOf(args[0]), RegionOf(args[1]));
                Set(args[2], botHat);
                Image = botHat;
                return;
            case "gray_skeleton":
                Need(args, 2);
                ImageBuffer skeleton = Operators.GraySkeleton(ImageOf(args[0]));
                Set(args[1], skeleton);
                Image = skeleton;
                return;
            case "gray_spot_white":
                Need(args, 3);
                ImageBuffer spotWhite = Operators.GraySpotWhite(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], spotWhite);
                Image = spotWhite;
                return;
            case "gray_spot_black":
                Need(args, 3);
                ImageBuffer spotBlack = Operators.GraySpotBlack(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], spotBlack);
                Image = spotBlack;
                return;
            case "spot_volume":
                Need(args, 5);
                double volume = Operators.SpotVolume(RegionOf(args[0]), ImageOf(args[1]), Word(args[2]), IntOf(args[3]));
                Set(args[4], volume);
                return;
            case "spot_mean":
                Need(args, 5);
                double mean = Operators.SpotMean(RegionOf(args[0]), ImageOf(args[1]), Word(args[2]), IntOf(args[3]));
                Set(args[4], mean);
                return;
            case "spot_volume_objects":
                Need(args, 5);
                double[] volumes = Operators.SpotVolumeObjects(RegionsOf(args[0]), ImageOf(args[1]), Word(args[2]), IntOf(args[3]));
                Set(args[4], volumes);
                return;
            case "select_spot":
                Need(args, 7);
                Region[] keptSpots = Operators.SelectSpot(RegionsOf(args[0]), ImageOf(args[1]), Num(args[3]), Num(args[4]), Word(args[5]), IntOf(args[6]));
                Set(args[2], keptSpots);
                Show(keptSpots);
                return;
            case "extreme_spot":
                Need(args, 7);
                var peak = Operators.ExtremeSpot(RegionOf(args[0]), ImageOf(args[1]), Word(args[2]), IntOf(args[3]));
                Set(args[4], (double)peak.Row);
                Set(args[5], (double)peak.Column);
                Set(args[6], peak.Height);
                return;
            case "band_spot":
                Need(args, 7);
                Region band = Operators.BandSpot(RegionOf(args[0]), ImageOf(args[1]), Num(args[3]), Num(args[4]), Word(args[5]), IntOf(args[6]));
                Set(args[2], band);
                Show(band);
                return;
            case "gray_opening_rect":
                Need(args, 3);
                ImageBuffer openedRect = Operators.GrayOpeningRect(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], openedRect);
                Image = openedRect;
                return;
            case "gray_closing_rect":
                Need(args, 3);
                ImageBuffer closedRect = Operators.GrayClosingRect(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], closedRect);
                Image = closedRect;
                return;
            case "gray_opening_reconstruct":
                Need(args, 3);
                ImageBuffer openedRestored = Operators.GrayOpeningReconstruct(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], openedRestored);
                Image = openedRestored;
                return;
            case "gray_closing_reconstruct":
                Need(args, 3);
                ImageBuffer closedRestored = Operators.GrayClosingReconstruct(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], closedRestored);
                Image = closedRestored;
                return;
            case "region_opening_gain":
                Need(args, 3);
                Region gain = Operators.RegionOpeningGain(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], gain);
                Show(gain);
                return;
            case "region_closing_gain":
                Need(args, 3);
                Region closingGain = Operators.RegionClosingGain(ImageOf(args[0]), IntOf(args[2]));
                Set(args[1], closingGain);
                Show(closingGain);
                return;
            case "volume_opening_gain":
                Need(args, 4);
                double openVol = Operators.VolumeOpeningGain(RegionOf(args[0]), ImageOf(args[1]), IntOf(args[2]));
                Set(args[3], openVol);
                return;
            case "volume_closing_gain":
                Need(args, 4);
                double closeVol = Operators.VolumeClosingGain(RegionOf(args[0]), ImageOf(args[1]), IntOf(args[2]));
                Set(args[3], closeVol);
                return;
            case "erosion1":
                Need(args, 3);
                var erosionSe = Operators.Erosion1(RegionOf(args[0]), RegionOf(args[1]));
                Set(args[2], erosionSe);
                Show(erosionSe);
                return;
            case "dilation1":
                Need(args, 3);
                var dilationSe = Operators.Dilation1(RegionOf(args[0]), RegionOf(args[1]));
                Set(args[2], dilationSe);
                Show(dilationSe);
                return;
            case "opening":
                Need(args, 3);
                var openingSe = Operators.Opening(RegionOf(args[0]), RegionOf(args[1]));
                Set(args[2], openingSe);
                Show(openingSe);
                return;
            case "closing":
                Need(args, 3);
                var closingSe = Operators.Closing(RegionOf(args[0]), RegionOf(args[1]));
                Set(args[2], closingSe);
                Show(closingSe);
                return;
            case "skeleton":
                Need(args, 2);
                var skelRegion = Operators.Skeleton(RegionOf(args[0]));
                Set(args[1], skelRegion);
                Show(skelRegion);
                return;
            case "split_skeleton":
                Need(args, 2);
                Region[] skelParts = Operators.SplitSkeleton(RegionOf(args[0]));
                Set(args[1], skelParts);
                Show(skelParts);
                return;
            case "expand_region":
                Need(args, 5);
                Region[] expanded = Operators.ExpandRegion(RegionsOf(args[0]), RegionOf(args[1]), IntOf(args[3]), Word(args[4]));
                Set(args[2], expanded);
                Show(expanded);
                return;
            case "select_grayvalues_from_channels":
                Need(args, 3);
                var channelPick = Operators.SelectGrayvalues(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], channelPick);
                Image = channelPick;
                return;
            case "reduce_domain":
                Need(args, 3);
                var reduced = Operators.ReduceDomain(ImageOf(args[0]), RegionOf(args[1]));
                Set(args[2], reduced);
                Image = reduced;
                return;
            case "fill_up":
                Need(args, 2);
                var filled = Operators.FillUp(RegionOf(args[0]));
                Set(args[1], filled);
                Show(filled);
                return;
            case "fill_up_shape":
                Need(args, 5);
                var filledShape = Operators.FillUpShape(RegionOf(args[0]), Word(args[2]), Num(args[3]), Num(args[4]));
                Set(args[1], filledShape);
                Show(filledShape);
                return;
            case "prune":
                Need(args, 3);
                Region[] pruned = Operators.Prune(RegionsOf(args[0]), IntOf(args[2]));
                Set(args[1], pruned);
                Show(pruned);
                return;
            case "hit_or_miss":
                Need(args, 4);
                var hit = Operators.HitOrMiss(RegionOf(args[0]), RegionOf(args[1]), RegionOf(args[2]));
                Set(args[3], hit);
                Show(hit);
                return;
            case "top_hat":
                Need(args, 3);
                var topHat = Operators.TopHat(RegionOf(args[0]), RegionOf(args[1]));
                Set(args[2], topHat);
                Show(topHat);
                return;
            case "bottom_hat":
                Need(args, 3);
                var bottomHat = Operators.BottomHat(RegionOf(args[0]), RegionOf(args[1]));
                Set(args[2], bottomHat);
                Show(bottomHat);
                return;
            case "concat_obj":
                Need(args, 3);
                if (Eval(args[0]) is EdgePoint[][] leftEdges && Eval(args[1]) is EdgePoint[][] rightEdges)
                {
                    var joinedEdges = leftEdges.Concat(rightEdges).ToArray();
                    Set(args[2], joinedEdges);
                    ShowEdges(joinedEdges);
                    return;
                }
                Region[] joined = Operators.ConcatObj(RegionsOf(args[0]), RegionsOf(args[1]));
                Set(args[2], joined);
                Show(joined);
                return;
            case "copy_obj":
                Need(args, 4);
                if (Eval(args[0]) is EdgePoint[][] copyEdges)
                {
                    int start = IntOf(args[2]);
                    int number = IntOf(args[3]);
                    if (start < 1 || number < 1 || start - 1 + number > copyEdges.Length)
                        throw new InvalidOperationException("輪廓索引超出範圍");
                    var copiedEdges = copyEdges.Skip(start - 1).Take(number).ToArray();
                    Set(args[1], copiedEdges);
                    ShowEdges(copiedEdges);
                    return;
                }
                Region[] copied = Operators.CopyObj(RegionsOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], copied);
                Show(copied);
                return;
            case "remove_obj":
                Need(args, 3);
                if (Eval(args[0]) is EdgePoint[][] removeEdges)
                {
                    double[] drop = NumList(args[2]);
                    var keptEdges = removeEdges.Where((_, i) => !drop.Any(item => (int)Math.Round(item) == i + 1)).ToArray();
                    Set(args[1], keptEdges);
                    ShowEdges(keptEdges);
                    return;
                }
                Region[] reduced = Operators.RemoveObj(RegionsOf(args[0]), NumList(args[2]));
                Set(args[1], reduced);
                Show(reduced);
                return;
            case "replace_obj":
                Need(args, 4);
                if (Eval(args[0]) is EdgePoint[][] replaceEdges && Eval(args[1]) is EdgePoint[][] incomingEdges)
                {
                    int pos = IntOf(args[3]);
                    if (pos < 1 || pos > replaceEdges.Length)
                        throw new InvalidOperationException("輪廓索引超出範圍");
                    var replacedEdges = replaceEdges.Take(pos - 1).Concat(incomingEdges).Concat(replaceEdges.Skip(pos)).ToArray();
                    Set(args[2], replacedEdges);
                    ShowEdges(replacedEdges);
                    return;
                }
                Region[] replaced = Operators.ReplaceObj(RegionsOf(args[0]), RegionsOf(args[1]), IntOf(args[3]));
                Set(args[2], replaced);
                Show(replaced);
                return;
            case "insert_obj":
                Need(args, 4);
                if (Eval(args[0]) is EdgePoint[][] insertEdges && Eval(args[1]) is EdgePoint[][] insertIncoming)
                {
                    int pos = IntOf(args[3]);
                    if (pos < 1 || pos > insertEdges.Length + 1)
                        throw new InvalidOperationException("輪廓索引超出範圍");
                    var insertedEdges = insertEdges.Take(pos - 1).Concat(insertIncoming).Concat(insertEdges.Skip(pos - 1)).ToArray();
                    Set(args[2], insertedEdges);
                    ShowEdges(insertedEdges);
                    return;
                }
                Region[] inserted = Operators.InsertObj(RegionsOf(args[0]), RegionsOf(args[1]), IntOf(args[3]));
                Set(args[2], inserted);
                Show(inserted);
                return;
            case "opening_circle":
                Need(args, 3);
                var openedCircle = Operators.OpenCircle(RegionOf(args[0]), Num(args[2]));
                Set(args[1], openedCircle);
                Show(openedCircle);
                return;
            case "closing_circle":
                Need(args, 3);
                var closedCircle = Operators.CloseCircle(RegionOf(args[0]), Num(args[2]));
                Set(args[1], closedCircle);
                Show(closedCircle);
                return;
            case "erosion_circle":
                Need(args, 3);
                var erodedCircle = Operators.ErodeCircle(RegionOf(args[0]), Num(args[2]));
                Set(args[1], erodedCircle);
                Show(erodedCircle);
                return;
            case "dilation_circle":
                Need(args, 3);
                var dilatedCircle = Operators.DilateCircle(RegionOf(args[0]), Num(args[2]));
                Set(args[1], dilatedCircle);
                Show(dilatedCircle);
                return;
            case "erosion_rectangle1":
                Need(args, 4);
                var erodedRect = Operators.ErodeRectangle(RegionOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], erodedRect);
                Show(erodedRect);
                return;
            case "dilation_rectangle1":
                Need(args, 4);
                var dilatedRect = Operators.DilateRectangle(RegionOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], dilatedRect);
                Show(dilatedRect);
                return;
            case "rank_region":
                Need(args, 5);
                var ranked = Operators.RankRegion(RegionOf(args[0]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]));
                Set(args[1], ranked);
                Show(ranked);
                return;
            case "opening_rectangle1":
                Need(args, 4);
                var openedRect = Operators.OpenRectangle(RegionOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], openedRect);
                Show(openedRect);
                return;
            case "closing_rectangle1":
                Need(args, 4);
                var closedRect = Operators.CloseRectangle(RegionOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], closedRect);
                Show(closedRect);
                return;
            case "boundary":
                Need(args, 3);
                var border = Operators.Boundary(RegionOf(args[0]), Word(args[2]));
                Set(args[1], border);
                Show(border);
                return;
            case "intersection":
                Need(args, 3);
                var intersected = Operators.Intersection(RegionOf(args[0]), RegionOf(args[1]));
                Set(args[2], intersected);
                Show(intersected);
                return;
            case "union2":
                Need(args, 3);
                var paired = Operators.Union(RegionOf(args[0]), RegionOf(args[1]));
                Set(args[2], paired);
                Show(paired);
                return;
            case "complement":
                Need(args, 2);
                var complemented = Operators.Complement(RegionOf(args[0]));
                Set(args[1], complemented);
                Show(complemented);
                return;
            case "get_domain":
                Need(args, 2);
                var domainRegion = Operators.GetDomain(ImageOf(args[0]));
                Set(args[1], domainRegion);
                Show(domainRegion);
                return;
            case "crop_rectangle1":
                Need(args, 6);
                var croppedPart = Operators.CropRectangle1(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]), IntOf(args[5]));
                Set(args[1], croppedPart);
                Image = croppedPart;
                return;
            case "gen_rectangle1":
                Need(args, 5);
                var generatedRect = Image != null
                    ? Operators.Rectangle(Image, IntOf(args[1]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]))
                    : Operators.Rectangle(IntOf(args[1]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]));
                Set(args[0], generatedRect);
                Show(generatedRect);
                return;
            case "gen_circle":
                Need(args, 4);
                var generatedCircle = Image != null
                    ? Operators.Circle(Image, IntOf(args[1]), IntOf(args[2]), IntOf(args[3]))
                    : Operators.Circle(IntOf(args[1]), IntOf(args[2]), IntOf(args[3]));
                Set(args[0], generatedCircle);
                Show(generatedCircle);
                return;
            case "paint_region":
                Need(args, 5);
                var paintedRegion = Operators.Paint(RegionOf(args[0]), ImageOf(args[1]), IntOf(args[3]), Word(args[4]));
                Set(args[2], paintedRegion);
                Image = paintedRegion;
                return;
            case "full_domain":
                Need(args, 2);
                var fullDomain = Operators.FullDomain(ImageOf(args[0]));
                Set(args[1], fullDomain);
                Image = fullDomain;
                return;
            case "crop_domain":
                Need(args, 2);
                var domainCrop = Operators.CropDomain(ImageOf(args[0]));
                Set(args[1], domainCrop);
                Image = domainCrop;
                return;
            case "change_domain":
                Need(args, 3);
                var changed = Operators.ChangeDomain(ImageOf(args[0]), RegionOf(args[1]));
                Set(args[2], changed);
                Image = changed;
                return;
            case "crop_part":
                Need(args, 6);
                var part = Operators.CropPart(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]), IntOf(args[5]));
                Set(args[1], part);
                Image = part;
                return;
            case "distance_transform":
                Need(args, 4);
                var distanceImage = Operators.DistanceTransform(RegionOf(args[0]), Word(args[2]), Word(args[3]));
                Set(args[1], distanceImage);
                Image = distanceImage;
                return;
            case "region_to_bin":
                Need(args, 4);
                var binImage = Operators.RegionToBin(RegionOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], binImage);
                Image = binImage;
                return;
            case "overpaint_region":
                Need(args, 5);
                var overpainted = Operators.Overpaint(RegionOf(args[0]), ImageOf(args[1]), IntOf(args[3]), Word(args[4]));
                Set(args[2], overpainted);
                Image = overpainted;
                return;
            case "crop_domain_rel":
                Need(args, 6);
                var relativeCrop = Operators.CropDomainRel(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]), IntOf(args[5]));
                Set(args[1], relativeCrop);
                Image = relativeCrop;
                return;
            case "rectangle1_domain":
                Need(args, 6);
                var rectDomain = Operators.Rectangle1Domain(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]), IntOf(args[5]));
                Set(args[1], rectDomain);
                Image = rectDomain;
                return;
            case "move_region":
                Need(args, 4);
                if (Eval(args[0]) is Region[] moving)
                {
                    Region[] movedMany = Operators.MoveRegion(moving, IntOf(args[2]), IntOf(args[3]));
                    Set(args[1], movedMany);
                    Show(movedMany);
                    return;
                }
                var moved = Operators.MoveRegion(RegionOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], moved);
                Show(moved);
                return;
            case "mirror_region":
                Need(args, 3);
                if (Eval(args[0]) is Region[] mirroring)
                {
                    Region[] mirroredMany = Operators.MirrorRegion(mirroring, Word(args[2]));
                    Set(args[1], mirroredMany);
                    Show(mirroredMany);
                    return;
                }
                var mirrored = Operators.MirrorRegion(RegionOf(args[0]), Word(args[2]));
                Set(args[1], mirrored);
                Show(mirrored);
                return;
            case "zoom_region":
                Need(args, 4);
                if (Eval(args[0]) is Region[] zooming)
                {
                    Region[] zoomedMany = Operators.ZoomRegion(zooming, Num(args[2]), Num(args[3]));
                    Set(args[1], zoomedMany);
                    Show(zoomedMany);
                    return;
                }
                var zoomed = Operators.ZoomRegion(RegionOf(args[0]), Num(args[2]), Num(args[3]));
                Set(args[1], zoomed);
                Show(zoomed);
                return;
            case "affine_trans_region":
                Need(args, 4);
                Region[] affined = Operators.AffineTransRegion(RegionsOf(args[0]), NumList(args[2]), Word(args[3]));
                Set(args[1], affined);
                Show(affined);
                return;
            case "shape_trans":
                Need(args, 3);
                Region[] shaped = Operators.ShapeTrans(RegionsOf(args[0]), Word(args[2]));
                Set(args[1], shaped);
                Show(shaped);
                return;
            case "sort_region":
                Need(args, 5);
                Region[] sorted = Operators.SortRegion(RegionsOf(args[0]), Word(args[2]), Word(args[3]), Word(args[4]));
                Set(args[1], sorted);
                Show(sorted);
                return;
            case "clip_region":
                Need(args, 6);
                Region[] clipped = Operators.ClipRegion(RegionsOf(args[0]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]), IntOf(args[5]));
                Set(args[1], clipped);
                Show(clipped);
                return;
            case "gen_rectangle2":
                Need(args, 6);
                var rect2 = Image != null
                    ? Operators.GenRectangle2(Image, Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]))
                    : Operators.GenRectangle2(Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]));
                Set(args[0], rect2);
                Show(rect2);
                return;
            case "gen_ellipse":
                Need(args, 6);
                var ellipse = Image != null
                    ? Operators.GenEllipse(Image, Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]))
                    : Operators.GenEllipse(Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]));
                Set(args[0], ellipse);
                Show(ellipse);
                return;
            case "get_region_points":
                Need(args, 3);
                Operators.GetRegionPoints(RegionOf(args[0]), out int[] pointRows, out int[] pointColumns);
                Set(args[1], pointRows.Select(item => (double)item).ToArray());
                Set(args[2], pointColumns.Select(item => (double)item).ToArray());
                return;
            case "gen_region_polygon":
                Need(args, 3);
                double[] polygonRows = NumList(args[1]);
                double[] polygonColumns = NumList(args[2]);
                var polygonRegion = Image != null
                    ? Operators.GenRegionPolygon(Image, polygonRows, polygonColumns)
                    : Operators.GenRegionPolygon(polygonRows, polygonColumns);
                Set(args[0], polygonRegion);
                Show(polygonRegion);
                return;
            case "partition_rectangle":
                Need(args, 4);
                Region[] parts = Operators.PartitionRectangle(RegionsOf(args[0]), IntOf(args[2]), IntOf(args[3]));
                Set(args[1], parts);
                Show(parts);
                return;
            case "gen_region_line":
                Need(args, 5);
                var lineRegion = Image != null
                    ? Operators.GenRegionLine(Image, IntOf(args[1]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]))
                    : Operators.GenRegionLine(IntOf(args[1]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]));
                Set(args[0], lineRegion);
                Show(lineRegion);
                return;
            case "test_region_point":
                Need(args, 4);
                int[] inside = Operators.TestRegionPoint(RegionsOf(args[0]), NumList(args[1]), NumList(args[2]));
                if (inside.Length == 1)
                    Set(args[3], (double)inside[0]);
                else
                    Set(args[3], inside.Select(item => (double)item).ToArray());
                return;
            case "transpose_region":
                Need(args, 4);
                Region[] transposed = Operators.TransposeRegion(RegionsOf(args[0]), Num(args[2]), Num(args[3]));
                Set(args[1], transposed);
                Show(transposed);
                return;
            case "gen_grid_region":
                Need(args, 6);
                Region[] grid = Operators.GenGridRegion(IntOf(args[1]), IntOf(args[2]), Word(args[3]), IntOf(args[4]), IntOf(args[5]));
                Set(args[0], grid);
                Show(grid);
                return;
            case "get_region_runs":
                Need(args, 4);
                int[] runRows;
                int[] runBegin;
                int[] runEnd;
                if (Get(args[0]) is Region[] runObjects)
                    Operators.GetRegionRuns(runObjects, out runRows, out runBegin, out runEnd);
                else
                    Operators.GetRegionRuns(RegionOf(args[0]), out runRows, out runBegin, out runEnd);
                Set(args[1], runRows.Select(item => (double)item).ToArray());
                Set(args[2], runBegin.Select(item => (double)item).ToArray());
                Set(args[3], runEnd.Select(item => (double)item).ToArray());
                return;
            case "gen_region_runs":
                Need(args, 4);
                int[] genRows = NumList(args[1]).Select(item => (int)Math.Round(item)).ToArray();
                int[] genBegin = NumList(args[2]).Select(item => (int)Math.Round(item)).ToArray();
                int[] genEnd = NumList(args[3]).Select(item => (int)Math.Round(item)).ToArray();
                var runRegion = Image != null
                    ? Operators.GenRegionRuns(Image, genRows, genBegin, genEnd)
                    : Operators.GenRegionRuns(genRows, genBegin, genEnd);
                Set(args[0], runRegion);
                Show(runRegion);
                return;
            case "clip_region_rel":
                Need(args, 6);
                Region[] relativeClip = Operators.ClipRegionRel(RegionsOf(args[0]), IntOf(args[2]), IntOf(args[3]), IntOf(args[4]), IntOf(args[5]));
                Set(args[1], relativeClip);
                Show(relativeClip);
                return;
            case "get_region_contour":
                Need(args, 3);
                Operators.GetRegionContour(RegionsOf(args[0]), out int[] contourRows, out int[] contourColumns);
                Set(args[1], contourRows.Select(item => (double)item).ToArray());
                Set(args[2], contourColumns.Select(item => (double)item).ToArray());
                return;
            case "projective_trans_region":
                Need(args, 4);
                Region[] projected = Operators.ProjectiveTransRegion(RegionsOf(args[0]), NumList(args[2]), Word(args[3]));
                Set(args[1], projected);
                Show(projected);
                return;
            case "junctions_skeleton":
                Need(args, 3);
                Operators.JunctionsSkeleton(RegionsOf(args[0]), out Region ends, out Region joints);
                Set(args[1], ends);
                Set(args[2], joints);
                Show(ends);
                return;
            case "inner_rectangle1":
                Need(args, 5);
                Operators.InnerRectangle1(RegionsOf(args[0]), out int[] innerRow1, out int[] innerCol1, out int[] innerRow2, out int[] innerCol2);
                if (innerRow1.Length == 1)
                {
                    Set(args[1], (double)innerRow1[0]);
                    Set(args[2], (double)innerCol1[0]);
                    Set(args[3], (double)innerRow2[0]);
                    Set(args[4], (double)innerCol2[0]);
                }
                else
                {
                    Set(args[1], innerRow1.Select(item => (double)item).ToArray());
                    Set(args[2], innerCol1.Select(item => (double)item).ToArray());
                    Set(args[3], innerRow2.Select(item => (double)item).ToArray());
                    Set(args[4], innerCol2.Select(item => (double)item).ToArray());
                }
                return;
            case "hamming_distance":
                Need(args, 4);
                Operators.HammingDistance(RegionsOf(args[0]), RegionsOf(args[1]), out int hamDistance, out double hamSimilarity);
                Set(args[2], (double)hamDistance);
                Set(args[3], hamSimilarity);
                return;
            case "select_region_point":
                Need(args, 4);
                Region[] pointed = Operators.SelectRegionPoint(RegionsOf(args[0]), NumList(args[2]), NumList(args[3]));
                Set(args[1], pointed);
                Show(pointed);
                return;
            case "gen_empty_region":
                Need(args, 1);
                var emptyRegion = Image != null ? Operators.GenEmptyRegion(Image) : Operators.GenEmptyRegion();
                Set(args[0], emptyRegion);
                Show(emptyRegion);
                return;
            case "partition_dynamic":
                Need(args, 4);
                Region[] partitioned = Operators.PartitionDynamic(RegionsOf(args[0]), Num(args[2]), Num(args[3]));
                Set(args[1], partitioned);
                Show(partitioned);
                return;
            case "symm_difference":
                Need(args, 3);
                Region symmetric = Operators.SymmDifference(RegionsOf(args[0]), RegionsOf(args[1]));
                Set(args[2], symmetric);
                Show(symmetric);
                return;
            case "get_region_index":
                Need(args, 4);
                int[] regionIndex = Operators.GetRegionIndex(RegionsOf(args[0]), NumList(args[1]), NumList(args[2]));
                if (regionIndex.Length == 1)
                    Set(args[3], (double)regionIndex[0]);
                else
                    Set(args[3], regionIndex.Select(item => (double)item).ToArray());
                return;
            case "find_neighbors":
                Need(args, 5);
                Operators.FindNeighbors(RegionsOf(args[0]), RegionsOf(args[1]), Num(args[4]), out Region[] neighbors1, out Region[] neighbors2);
                Set(args[2], neighbors1);
                Set(args[3], neighbors2);
                Show(neighbors1);
                return;
            case "eliminate_runs":
                Need(args, 3);
                Region[] clippedRuns = Operators.EliminateRuns(RegionsOf(args[0]), Num(args[2]));
                Set(args[1], clippedRuns);
                Show(clippedRuns);
                return;
            case "connect_and_holes":
                Need(args, 3);
                Operators.ConnectAndHoles(RegionsOf(args[0]), out Region[] connectedParts, out Region[] holeParts);
                Set(args[1], connectedParts);
                Set(args[2], holeParts);
                Show(connectedParts);
                return;
            case "get_region_polygon":
                Need(args, 4);
                Operators.GetRegionPolygon(RegionsOf(args[0]), Num(args[1]), out int[] polygonRowsOut, out int[] polygonColsOut);
                Set(args[2], polygonRowsOut.Select(item => (double)item).ToArray());
                Set(args[3], polygonColsOut.Select(item => (double)item).ToArray());
                return;
            case "gen_circle_sector":
                Need(args, 6);
                var circleSector = Image != null
                    ? Operators.GenCircleSector(Image, Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]))
                    : Operators.GenCircleSector(Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]));
                Set(args[0], circleSector);
                Show(circleSector);
                return;
            case "test_subset_region":
                Need(args, 3);
                Set(args[2], (double)Operators.TestSubsetRegion(RegionsOf(args[0]), RegionsOf(args[1])));
                return;
            case "test_equal_region":
                Need(args, 3);
                Set(args[2], (double)Operators.TestEqualRegion(RegionsOf(args[0]), RegionsOf(args[1])));
                return;
            case "gen_ellipse_sector":
                Need(args, 8);
                var ellipseSector = Image != null
                    ? Operators.GenEllipseSector(Image, Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7]))
                    : Operators.GenEllipseSector(Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7]));
                Set(args[0], ellipseSector);
                Show(ellipseSector);
                return;
            case "region_to_label":
                Need(args, 2);
                var labelImage = Operators.RegionToLabel(RegionsOf(args[0]));
                Set(args[1], labelImage);
                Image = labelImage;
                return;
            case "label_to_region":
                Need(args, 2);
                Region[] labeled = Operators.LabelToRegion(ImageOf(args[0]));
                Set(args[1], labeled);
                Show(labeled);
                return;
            case "select_region_spatial":
                Need(args, 4);
                Region[] spatial = Operators.SelectRegionSpatial(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]));
                Set(args[2], spatial);
                Show(spatial);
                return;
            case "thickness_image":
                Need(args, 3);
                var thicknessImage = Operators.ThicknessImage(RegionsOf(args[0]), Word(args[2]));
                Set(args[1], thicknessImage);
                Image = thicknessImage;
                return;
            case "thickness_max":
                Need(args, 5);
                Operators.ThicknessMax(RegionsOf(args[0]), Word(args[1]), out int[] thickRows, out int[] thickCols, out double[] thickDist);
                Set(args[2], thickRows.Select(item => (double)item).ToArray());
                Set(args[3], thickCols.Select(item => (double)item).ToArray());
                Set(args[4], thickDist);
                return;
            case "thickness_neck":
                Need(args, 5);
                Operators.ThicknessNeck(RegionsOf(args[0]), Word(args[1]), out int[] neckRows, out int[] neckCols, out double[] neckDist);
                Set(args[2], neckRows.Select(item => (double)item).ToArray());
                Set(args[3], neckCols.Select(item => (double)item).ToArray());
                Set(args[4], neckDist);
                return;
            case "thickness_mean":
                Need(args, 3);
                Set(args[2], Operators.ThicknessMean(RegionsOf(args[0]), Word(args[1])));
                return;
            case "neck_ratio":
                Need(args, 3);
                Set(args[2], Operators.NeckRatio(RegionsOf(args[0]), Word(args[1])));
                return;
            case "thickness_sum":
                Need(args, 3);
                Set(args[2], Operators.ThicknessSum(RegionsOf(args[0]), Word(args[1])));
                return;
            case "select_neck":
                Need(args, 5);
                Region[] neckKept = Operators.SelectNeck(RegionsOf(args[0]), Num(args[2]), Num(args[3]), Word(args[4]));
                Set(args[1], neckKept);
                Show(neckKept);
                return;
            case "band_thickness":
                Need(args, 5);
                Region thickBand = Operators.BandThickness(RegionsOf(args[0]), Num(args[2]), Num(args[3]), Word(args[4]));
                Set(args[1], thickBand);
                Show(thickBand);
                return;
            case "area_intersection":
                Need(args, 3);
                Set(args[2], Operators.AreaIntersection(RegionsOf(args[0]), RegionsOf(args[1])));
                return;
            case "area_union":
                Need(args, 3);
                Set(args[2], Operators.AreaUnion(RegionsOf(args[0]), RegionsOf(args[1])));
                return;
            case "area_difference":
                Need(args, 3);
                Set(args[2], Operators.AreaDifference(RegionsOf(args[0]), RegionsOf(args[1])));
                return;
            case "region_iou":
                Need(args, 3);
                Set(args[2], Operators.RegionIou(RegionsOf(args[0]), RegionsOf(args[1])));
                return;
            case "region_cover":
                Need(args, 3);
                Set(args[2], Operators.RegionCover(RegionsOf(args[0]), RegionsOf(args[1])));
                return;
            case "region_inside":
                Need(args, 3);
                Set(args[2], Operators.RegionInside(RegionsOf(args[0]), RegionsOf(args[1])));
                return;
            case "select_cover":
                Need(args, 5);
                Region[] coverKept = Operators.SelectCover(RegionsOf(args[0]), RegionsOf(args[1]), Num(args[3]), Num(args[4]));
                Set(args[2], coverKept);
                Show(coverKept);
                return;
            case "sym_difference":
                Need(args, 3);
                Region[] pairXor = Operators.SymDifference(RegionsOf(args[0]), RegionsOf(args[1]));
                Set(args[2], pairXor);
                Show(pairXor);
                return;
            case "distance_objects":
                Need(args, 4);
                Set(args[3], Operators.DistanceObjects(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2])));
                return;
            case "distance_objects_far":
                Need(args, 4);
                Set(args[3], Operators.DistanceObjectsFar(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2])));
                return;
            case "nearest_object_point":
                Need(args, 8);
                Operators.NearestObjectPoint(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2]), out int[] nearRows1, out int[] nearCols1, out int[] nearRows2, out int[] nearCols2, out double[] nearDist);
                Set(args[3], nearRows1.Select(item => (double)item).ToArray());
                Set(args[4], nearCols1.Select(item => (double)item).ToArray());
                Set(args[5], nearRows2.Select(item => (double)item).ToArray());
                Set(args[6], nearCols2.Select(item => (double)item).ToArray());
                Set(args[7], nearDist);
                return;
            case "farthest_object_point":
                Need(args, 8);
                Operators.FarthestObjectPoint(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2]), out int[] farRows1, out int[] farCols1, out int[] farRows2, out int[] farCols2, out double[] farPoint);
                Set(args[3], farRows1.Select(item => (double)item).ToArray());
                Set(args[4], farCols1.Select(item => (double)item).ToArray());
                Set(args[5], farRows2.Select(item => (double)item).ToArray());
                Set(args[6], farCols2.Select(item => (double)item).ToArray());
                Set(args[7], farPoint);
                return;
            case "centroid_offset":
                Need(args, 5);
                Operators.CentroidOffset(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2]), out double[] offRows, out double[] offCols);
                Set(args[3], offRows);
                Set(args[4], offCols);
                return;
            case "centroid_distance":
                Need(args, 4);
                Set(args[3], Operators.CentroidDistance(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2])));
                return;
            case "select_object_distance":
                Need(args, 6);
                Region[] distKept = Operators.SelectObjectDistance(RegionsOf(args[0]), RegionsOf(args[1]), Num(args[3]), Num(args[4]), Word(args[5]));
                Set(args[2], distKept);
                Show(distKept);
                return;
            case "facing_region":
                Need(args, 4);
                Region[] facing = Operators.FacingRegion(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]));
                Set(args[2], facing);
                Show(facing);
                return;
            case "region_angle":
                Need(args, 3);
                Set(args[2], Operators.RegionAngle(RegionsOf(args[0]), RegionsOf(args[1])));
                return;
            case "select_side":
                Need(args, 4);
                Region[] sideKept = Operators.SelectSide(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]));
                Set(args[2], sideKept);
                Show(sideKept);
                return;
            case "sort_distance":
                Need(args, 5);
                Region[] distSorted = Operators.SortDistance(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]), Word(args[4]));
                Set(args[2], distSorted);
                Show(distSorted);
                return;
            case "nearest_one":
                Need(args, 4);
                Region[] closest = Operators.NearestOne(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]));
                Set(args[2], closest);
                Show(closest);
                return;
            case "farthest_one":
                Need(args, 4);
                Region[] farthest = Operators.FarthestOne(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]));
                Set(args[2], farthest);
                Show(farthest);
                return;
            case "gap_region":
                Need(args, 4);
                Region[] gaps = Operators.GapRegion(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]));
                Set(args[2], gaps);
                Show(gaps);
                return;
            case "gap_area":
                Need(args, 4);
                Set(args[3], Operators.GapArea(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2])));
                return;
            case "gap_width":
                Need(args, 4);
                Set(args[3], Operators.GapWidth(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2])));
                return;
            case "partition_nearest":
                Need(args, 3);
                Region[] grown = Operators.PartitionNearest(RegionsOf(args[0]), Word(args[2]));
                Set(args[1], grown);
                Show(grown);
                return;
            case "partition_area":
                Need(args, 3);
                Set(args[2], Operators.PartitionArea(RegionsOf(args[0]), Word(args[1])));
                return;
            case "partition_label":
                Need(args, 3);
                var territoryLabel = Operators.PartitionLabel(RegionsOf(args[0]), Word(args[2]));
                Set(args[1], territoryLabel);
                Image = territoryLabel;
                return;
            case "owner_index":
                Need(args, 5);
                Set(args[4], Operators.OwnerIndex(RegionsOf(args[0]), NumList(args[1]), NumList(args[2]), Word(args[3])));
                return;
            case "partition_border":
                Need(args, 3);
                Region[] territoryBorder = Operators.PartitionBorder(RegionsOf(args[0]), Word(args[2]));
                Set(args[1], territoryBorder);
                Show(territoryBorder);
                return;
            case "select_territory":
                Need(args, 4);
                Region[] territoryKept = Operators.SelectTerritory(RegionsOf(args[0]), Word(args[2]), Word(args[3]));
                Set(args[1], territoryKept);
                Show(territoryKept);
                return;
            case "partition_domain":
                Need(args, 4);
                Region[] inside = Operators.PartitionDomain(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]));
                Set(args[2], inside);
                Show(inside);
                return;
            case "tie_region":
                Need(args, 3);
                Region[] ties = Operators.TieRegion(RegionsOf(args[0]), Word(args[2]));
                Set(args[1], ties);
                Show(ties);
                return;
            case "region_defects":
                Need(args, 4);
                Region[] bites = Operators.RegionDefects(RegionsOf(args[0]), Num(args[2]), Word(args[3]));
                Set(args[1], bites);
                Show(bites);
                return;
            case "defect_count":
                Need(args, 4);
                Set(args[3], Operators.DefectCount(RegionsOf(args[0]), Num(args[1]), Word(args[2])));
                return;
            case "defect_area":
                Need(args, 4);
                Set(args[3], Operators.DefectArea(RegionsOf(args[0]), Num(args[1]), Word(args[2])));
                return;
            case "defect_depth":
                Need(args, 4);
                Set(args[3], Operators.DefectDepth(RegionsOf(args[0]), Num(args[1]), Word(args[2])));
                return;
            case "defect_point":
                Need(args, 6);
                Operators.DefectPoint(RegionsOf(args[0]), Num(args[1]), Word(args[2]), out double[] defectRows, out double[] defectCols, out double[] defectDepths);
                Set(args[3], defectRows);
                Set(args[4], defectCols);
                Set(args[5], defectDepths);
                return;
            case "select_defect":
                Need(args, 4);
                Region[] chipped = Operators.SelectDefect(RegionsOf(args[0]), Num(args[2]), Word(args[3]));
                Set(args[1], chipped);
                Show(chipped);
                return;
            case "deepest_defect":
                Need(args, 3);
                Region[] deepest = Operators.DeepestDefect(RegionsOf(args[0]), Word(args[2]));
                Set(args[1], deepest);
                Show(deepest);
                return;
            case "fill_defects":
                Need(args, 4);
                Region[] filledDefects = Operators.FillDefects(RegionsOf(args[0]), Num(args[2]), Word(args[3]));
                Set(args[1], filledDefects);
                Show(filledDefects);
                return;
            case "select_inner":
                Need(args, 2);
                Region[] innerKept = Operators.SelectInner(RegionsOf(args[0]));
                Set(args[1], innerKept);
                Show(innerKept);
                return;
            case "select_outer":
                Need(args, 2);
                Region[] outerKept = Operators.SelectOuter(RegionsOf(args[0]));
                Set(args[1], outerKept);
                Show(outerKept);
                return;
            case "select_container":
                Need(args, 2);
                Region[] holdersKept = Operators.SelectContainer(RegionsOf(args[0]));
                Set(args[1], holdersKept);
                Show(holdersKept);
                return;
            case "innermost":
                Need(args, 2);
                Region[] leafKept = Operators.Innermost(RegionsOf(args[0]));
                Set(args[1], leafKept);
                Show(leafKept);
                return;
            case "select_depth":
                Need(args, 3);
                Region[] depthKept = Operators.SelectDepth(RegionsOf(args[0]), Num(args[2]));
                Set(args[1], depthKept);
                Show(depthKept);
                return;
            case "container_index":
                Need(args, 2);
                Set(args[1], Operators.ContainerIndex(RegionsOf(args[0])));
                return;
            case "inner_count":
                Need(args, 2);
                Set(args[1], Operators.InnerCount(RegionsOf(args[0])));
                return;
            case "nesting_depth":
                Need(args, 2);
                Set(args[1], Operators.NestingDepth(RegionsOf(args[0])));
                return;
            case "select_border":
                Need(args, 3);
                Region[] borderKept = Operators.SelectBorder(RegionsOf(args[0]), Word(args[2]));
                Set(args[1], borderKept);
                Show(borderKept);
                return;
            case "select_border_side":
                Need(args, 3);
                Region[] sideBorder = Operators.SelectBorderSide(RegionsOf(args[0]), Word(args[2]));
                Set(args[1], sideBorder);
                Show(sideBorder);
                return;
            case "select_margin":
                Need(args, 3);
                Region[] marginKept = Operators.SelectMargin(RegionsOf(args[0]), Num(args[2]));
                Set(args[1], marginKept);
                Show(marginKept);
                return;
            case "select_border_range":
                Need(args, 4);
                Region[] rangeKept = Operators.SelectBorderRange(RegionsOf(args[0]), Num(args[2]), Num(args[3]));
                Set(args[1], rangeKept);
                Show(rangeKept);
                return;
            case "farthest_border":
                Need(args, 2);
                Region[] farKept = Operators.FarthestBorder(RegionsOf(args[0]));
                Set(args[1], farKept);
                Show(farKept);
                return;
            case "border_distance":
                Need(args, 2);
                Set(args[1], Operators.BorderDistance(RegionsOf(args[0])));
                return;
            case "border_gap":
                Need(args, 5);
                Operators.BorderGap(RegionsOf(args[0]), out double[] gapTop, out double[] gapBottom, out double[] gapLeft, out double[] gapRight);
                Set(args[1], gapTop);
                Set(args[2], gapBottom);
                Set(args[3], gapLeft);
                Set(args[4], gapRight);
                return;
            case "border_point":
                Need(args, 4);
                Operators.BorderPoint(RegionsOf(args[0]), out double[] borderRows, out double[] borderCols, out string[] borderSides);
                Set(args[1], borderRows);
                Set(args[2], borderCols);
                Set(args[3], borderSides);
                return;
            case "neighbor_distance":
                Need(args, 3);
                Set(args[2], Operators.NeighborDistance(RegionsOf(args[0]), Word(args[1])));
                return;
            case "neighbor_index":
                Need(args, 3);
                Set(args[2], Operators.NeighborIndex(RegionsOf(args[0]), Word(args[1])));
                return;
            case "neighbor_point":
                Need(args, 5);
                Operators.NeighborPoint(RegionsOf(args[0]), Word(args[1]), out double[] nearRows, out double[] nearCols, out double[] nearGaps);
                Set(args[2], nearRows);
                Set(args[3], nearCols);
                Set(args[4], nearGaps);
                return;
            case "neighbor_count":
                Need(args, 4);
                Set(args[3], Operators.NeighborCount(RegionsOf(args[0]), Num(args[1]), Word(args[2])));
                return;
            case "select_touching":
                Need(args, 4);
                Region[] touchingKept = Operators.SelectTouching(RegionsOf(args[0]), Num(args[2]), Word(args[3]));
                Set(args[1], touchingKept);
                Show(touchingKept);
                return;
            case "select_isolated":
                Need(args, 4);
                Region[] isolatedKept = Operators.SelectIsolated(RegionsOf(args[0]), Num(args[2]), Word(args[3]));
                Set(args[1], isolatedKept);
                Show(isolatedKept);
                return;
            case "contact_region":
                Need(args, 4);
                Region[] contactKept = Operators.ContactRegion(RegionsOf(args[0]), Num(args[2]), Word(args[3]));
                Set(args[1], contactKept);
                Show(contactKept);
                return;
            case "union_touching":
                Need(args, 4);
                Region[] unionKept = Operators.UnionTouching(RegionsOf(args[0]), Num(args[2]), Word(args[3]));
                Set(args[1], unionKept);
                Show(unionKept);
                return;
            case "shape_score":
                Need(args, 4);
                Set(args[3], Operators.ShapeScore(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2])));
                return;
            case "select_similar":
                Need(args, 5);
                Region[] similarKept = Operators.SelectSimilar(RegionsOf(args[0]), RegionsOf(args[1]), Num(args[3]), Word(args[4]));
                Set(args[2], similarKept);
                Show(similarKept);
                return;
            case "most_similar":
                Need(args, 4);
                Region[] mostKept = Operators.MostSimilar(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]));
                Set(args[2], mostKept);
                Show(mostKept);
                return;
            case "least_similar":
                Need(args, 4);
                Region[] leastKept = Operators.LeastSimilar(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]));
                Set(args[2], leastKept);
                Show(leastKept);
                return;
            case "sort_shape":
                Need(args, 5);
                Region[] shapeSorted = Operators.SortShape(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]), Word(args[4]));
                Set(args[2], shapeSorted);
                Show(shapeSorted);
                return;
            case "shape_rank":
                Need(args, 4);
                Set(args[3], Operators.ShapeRank(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2])));
                return;
            case "shape_index":
                Need(args, 4);
                Set(args[3], Operators.ShapeIndex(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2])));
                return;
            case "hu_moments":
                Need(args, 8);
                Operators.HuMoments(RegionsOf(args[0]), out double[] hu1, out double[] hu2, out double[] hu3, out double[] hu4, out double[] hu5, out double[] hu6, out double[] hu7);
                Set(args[1], hu1);
                Set(args[2], hu2);
                Set(args[3], hu3);
                Set(args[4], hu4);
                Set(args[5], hu5);
                Set(args[6], hu6);
                Set(args[7], hu7);
                return;
            case "align_delta":
                Need(args, 4);
                Operators.AlignDelta(RegionsOf(args[0]), RegionsOf(args[1]), out double[] alignRows, out double[] alignCols);
                Set(args[2], alignRows);
                Set(args[3], alignCols);
                return;
            case "align_angle":
                Need(args, 3);
                Set(args[2], Operators.AlignAngle(RegionsOf(args[0]), RegionsOf(args[1])));
                return;
            case "align_region":
                Need(args, 4);
                Region[] alignedKept = Operators.AlignRegion(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]));
                Set(args[2], alignedKept);
                Show(alignedKept);
                return;
            case "align_overlap":
                Need(args, 4);
                Set(args[3], Operators.AlignOverlap(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2])));
                return;
            case "align_cover":
                Need(args, 4);
                Set(args[3], Operators.AlignCover(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2])));
                return;
            case "mismatch_area":
                Need(args, 4);
                Set(args[3], Operators.MismatchArea(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[2])));
                return;
            case "mismatch_region":
                Need(args, 4);
                Region[] mismatchKept = Operators.MismatchRegion(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]));
                Set(args[2], mismatchKept);
                Show(mismatchKept);
                return;
            case "select_aligned":
                Need(args, 5);
                Region[] alignedSelected = Operators.SelectAligned(RegionsOf(args[0]), RegionsOf(args[1]), Num(args[3]), Word(args[4]));
                Set(args[2], alignedSelected);
                Show(alignedSelected);
                return;
            case "grid_index":
                Need(args, 3);
                Operators.GridIndex(RegionsOf(args[0]), args.Length > 3 ? Num(args[3]) : 0, out double[] gridRows, out double[] gridCols);
                Set(args[1], gridRows);
                Set(args[2], gridCols);
                return;
            case "sort_grid":
                Need(args, 2);
                Region[] gridSorted = Operators.SortGrid(RegionsOf(args[0]), args.Length > 2 ? Num(args[2]) : 0);
                Set(args[1], gridSorted);
                Show(gridSorted);
                return;
            case "grid_size":
                Need(args, 3);
                Operators.GridSize(RegionsOf(args[0]), args.Length > 3 ? Num(args[3]) : 0, out double gridRowCount, out double gridColCount);
                Set(args[1], gridRowCount);
                Set(args[2], gridColCount);
                return;
            case "grid_pitch":
                Need(args, 3);
                Operators.GridPitch(RegionsOf(args[0]), args.Length > 3 ? Num(args[3]) : 0, out double gridRowPitch, out double gridColPitch);
                Set(args[1], gridRowPitch);
                Set(args[2], gridColPitch);
                return;
            case "missing_cell":
                Need(args, 2);
                Region[] missingCells = Operators.MissingCell(RegionsOf(args[0]), args.Length > 2 ? Num(args[2]) : 0);
                Set(args[1], missingCells);
                Show(missingCells);
                return;
            case "select_grid":
                Need(args, 4);
                Region[] gridSelected = Operators.SelectGrid(RegionsOf(args[0]), Num(args[2]), Num(args[3]), args.Length > 4 ? Num(args[4]) : 0);
                Set(args[1], gridSelected);
                Show(gridSelected);
                return;
            case "cell_center":
                Need(args, 5);
                Operators.CellCenter(RegionsOf(args[0]), Num(args[1]), Num(args[2]), args.Length > 5 ? Num(args[5]) : 0, out double cellRow, out double cellCol);
                Set(args[3], cellRow);
                Set(args[4], cellCol);
                return;
            case "grid_label":
                Need(args, 2);
                var gridLabel = Operators.GridLabel(RegionsOf(args[0]), args.Length > 2 ? Num(args[2]) : 0);
                Set(args[1], gridLabel);
                Image = gridLabel;
                return;
            case "row_runs":
                Need(args, 2);
                Set(args[1], Operators.RowRuns(RegionsOf(args[0])));
                return;
            case "col_runs":
                Need(args, 2);
                Set(args[1], Operators.ColRuns(RegionsOf(args[0])));
                return;
            case "longest_rows":
                Need(args, 2);
                Set(args[1], Operators.LongestRows(RegionsOf(args[0])));
                return;
            case "longest_cols":
                Need(args, 2);
                Set(args[1], Operators.LongestCols(RegionsOf(args[0])));
                return;
            case "row_gaps":
                Need(args, 2);
                Set(args[1], Operators.RowGaps(RegionsOf(args[0])));
                return;
            case "col_gaps":
                Need(args, 2);
                Set(args[1], Operators.ColGaps(RegionsOf(args[0])));
                return;
            case "select_stripes":
                Need(args, 4);
                Region[] stripeSelected = Operators.SelectStripes(RegionsOf(args[0]), Word(args[2]), Num(args[3]));
                Set(args[1], stripeSelected);
                Show(stripeSelected);
                return;
            case "stripe_region":
                Need(args, 2);
                Region[] stripeKept = Operators.StripeRegion(RegionsOf(args[0]), args.Length > 2 ? Word(args[2]) : "row");
                Set(args[1], stripeKept);
                Show(stripeKept);
                return;
            case "symmetry_score":
                Need(args, 2);
                Set(args.Length > 2 ? args[2] : args[1], Operators.SymmetryScore(RegionsOf(args[0]), args.Length > 2 ? Word(args[1]) : "column"));
                return;
            case "symmetry_miss":
                Need(args, 2);
                Set(args.Length > 2 ? args[2] : args[1], Operators.SymmetryMiss(RegionsOf(args[0]), args.Length > 2 ? Word(args[1]) : "column"));
                return;
            case "asymmetry_region":
                Need(args, 2);
                Region[] asymKept = Operators.AsymmetryRegion(RegionsOf(args[0]), args.Length > 2 ? Word(args[2]) : "column");
                Set(args[1], asymKept);
                Show(asymKept);
                return;
            case "symmetry_core":
                Need(args, 2);
                Region[] coreKept = Operators.SymmetryCore(RegionsOf(args[0]), args.Length > 2 ? Word(args[2]) : "column");
                Set(args[1], coreKept);
                Show(coreKept);
                return;
            case "reflect_region":
                Need(args, 2);
                Region[] flipped = Operators.ReflectRegion(RegionsOf(args[0]), args.Length > 2 ? Word(args[2]) : "column");
                Set(args[1], flipped);
                Show(flipped);
                return;
            case "symmetry_center":
                Need(args, 3);
                Operators.SymmetryCenter(RegionsOf(args[0]), out double[] centerRows, out double[] centerCols);
                Set(args[1], centerRows);
                Set(args[2], centerCols);
                return;
            case "select_symmetric":
                Need(args, 2);
                Region[] keptSym = Operators.SelectSymmetric(
                    RegionsOf(args[0]),
                    args.Length > 2 ? Word(args[2]) : "column",
                    args.Length > 3 ? Num(args[3]) : 0.95);
                Set(args[1], keptSym);
                Show(keptSym);
                return;
            case "select_asymmetric":
                Need(args, 2);
                Region[] keptOdd = Operators.SelectAsymmetric(
                    RegionsOf(args[0]),
                    args.Length > 2 ? Word(args[2]) : "column",
                    args.Length > 3 ? Num(args[3]) : 0.95);
                Set(args[1], keptOdd);
                Show(keptOdd);
                return;
            case "top_point":
                Need(args, 3);
                Operators.TopPoint(RegionsOf(args[0]), out double[] topRows, out double[] topCols);
                Set(args[1], topRows);
                Set(args[2], topCols);
                return;
            case "bottom_point":
                Need(args, 3);
                Operators.BottomPoint(RegionsOf(args[0]), out double[] bottomRows, out double[] bottomCols);
                Set(args[1], bottomRows);
                Set(args[2], bottomCols);
                return;
            case "left_point":
                Need(args, 3);
                Operators.LeftPoint(RegionsOf(args[0]), out double[] leftRows, out double[] leftCols);
                Set(args[1], leftRows);
                Set(args[2], leftCols);
                return;
            case "right_point":
                Need(args, 3);
                Operators.RightPoint(RegionsOf(args[0]), out double[] rightRows, out double[] rightCols);
                Set(args[1], rightRows);
                Set(args[2], rightCols);
                return;
            case "top_edge":
                Need(args, 2);
                Region[] topEdges = Operators.TopEdge(RegionsOf(args[0]));
                Set(args[1], topEdges);
                Show(topEdges);
                return;
            case "bottom_edge":
                Need(args, 2);
                Region[] bottomEdges = Operators.BottomEdge(RegionsOf(args[0]));
                Set(args[1], bottomEdges);
                Show(bottomEdges);
                return;
            case "left_edge":
                Need(args, 2);
                Region[] leftEdges = Operators.LeftEdge(RegionsOf(args[0]));
                Set(args[1], leftEdges);
                Show(leftEdges);
                return;
            case "right_edge":
                Need(args, 2);
                Region[] rightEdges = Operators.RightEdge(RegionsOf(args[0]));
                Set(args[1], rightEdges);
                Show(rightEdges);
                return;
            case "hole_count":
                Need(args, 2);
                Set(args[1], Operators.HoleCount(RegionsOf(args[0])));
                return;
            case "hole_ratio":
                Need(args, 2);
                Set(args[1], Operators.HoleRatio(RegionsOf(args[0])));
                return;
            case "hole_region":
                Need(args, 2);
                Region[] holePieces = Operators.HoleRegion(RegionsOf(args[0]));
                Set(args[1], holePieces);
                Show(holePieces);
                return;
            case "largest_hole":
                Need(args, 2);
                Region[] bigHoles = Operators.LargestHole(RegionsOf(args[0]));
                Set(args[1], bigHoles);
                Show(bigHoles);
                return;
            case "fill_object":
                Need(args, 2);
                Region[] filledObjects = Operators.FillObject(RegionsOf(args[0]));
                Set(args[1], filledObjects);
                Show(filledObjects);
                return;
            case "select_holed":
                Need(args, 2);
                Region[] holedKept = Operators.SelectHoled(
                    RegionsOf(args[0]),
                    args.Length > 2 ? Num(args[2]) : 1);
                Set(args[1], holedKept);
                Show(holedKept);
                return;
            case "select_solid":
                Need(args, 2);
                Region[] solidKept = Operators.SelectSolid(RegionsOf(args[0]));
                Set(args[1], solidKept);
                Show(solidKept);
                return;
            case "select_hole_ratio":
                Need(args, 2);
                Region[] hollowKept = Operators.SelectHoleRatio(
                    RegionsOf(args[0]),
                    args.Length > 2 ? Num(args[2]) : 0.1);
                Set(args[1], hollowKept);
                Show(hollowKept);
                return;
            case "window_inside":
                Need(args, 6);
                Set(args[5], Operators.WindowInside(RegionsOf(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4])));
                return;
            case "window_outside":
                Need(args, 6);
                Set(args[5], Operators.WindowOutside(RegionsOf(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4])));
                return;
            case "window_ratio":
                Need(args, 6);
                Set(args[5], Operators.WindowRatio(RegionsOf(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4])));
                return;
            case "window_depth":
                Need(args, 6);
                string depthMetric = args.Length > 6 ? Word(args[5]) : "chessboard";
                string depthName = args.Length > 6 ? args[6] : args[5];
                Set(depthName, Operators.WindowDepth(RegionsOf(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), depthMetric));
                return;
            case "overflow_region":
                Need(args, 6);
                Region[] overflowKept = Operators.OverflowRegion(RegionsOf(args[0]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]));
                Set(args[1], overflowKept);
                Show(overflowKept);
                return;
            case "select_inside":
                Need(args, 6);
                Region[] insideKept = Operators.SelectInside(RegionsOf(args[0]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]));
                Set(args[1], insideKept);
                Show(insideKept);
                return;
            case "select_outside":
                Need(args, 6);
                Region[] outsideKept = Operators.SelectOutside(RegionsOf(args[0]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]));
                Set(args[1], outsideKept);
                Show(outsideKept);
                return;
            case "select_crossing":
                Need(args, 6);
                Region[] crossingKept = Operators.SelectCrossing(RegionsOf(args[0]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]));
                Set(args[1], crossingKept);
                Show(crossingKept);
                return;
            case "test_region_points":
                Need(args, 4);
                double[] pointFlags = Operators.TestRegionPoints(RegionsOf(args[0]), NumList(args[1]), NumList(args[2]));
                if (pointFlags.Length == 1 && Eval(args[1]) is double)
                    Set(args[3], pointFlags[0]);
                else
                    Set(args[3], pointFlags);
                return;
            case "gen_region_polygon_filled":
                Need(args, 3);
                double[] filledRows = NumList(args[1]);
                double[] filledColumns = NumList(args[2]);
                var filledRegion = Image != null
                    ? Operators.GenRegionPolygonFilled(Image, filledRows, filledColumns)
                    : Operators.GenRegionPolygonFilled(filledRows, filledColumns);
                Set(args[0], filledRegion);
                Show(filledRegion);
                return;
            case "gen_region_polygon_xld":
                Need(args, 2);
                if (Eval(args[0]) is not EdgePoint[][] polygonContours)
                    throw new InvalidOperationException(args[0] + " 必須是輪廓");
                Region[] filledContours = Image != null
                    ? Operators.GenRegionPolygonXld(polygonContours, Image)
                    : Operators.GenRegionPolygonXld(polygonContours, null);
                Set(args[1], filledContours);
                Show(filledContours);
                return;
            case "remove_noise_region":
                Need(args, 3);
                string noiseKind = args.Length > 3 ? Word(args[2]) : "n_4";
                Region[] cleaned = Operators.RemoveNoiseRegion(RegionsOf(args[0]), noiseKind);
                Set(args[1], cleaned);
                Show(cleaned);
                return;
            case "gen_region_hline":
                Need(args, 5);
                var hline = Operators.GenRegionHline(Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]));
                Set(args[0], hline);
                Show(hline);
                return;
            case "gen_random_region":
                Need(args, 4);
                var randomRegion = Operators.GenRandomRegion(Num(args[1]), Num(args[2]), Num(args[3]));
                Set(args[0], randomRegion);
                Show(randomRegion);
                return;
            case "get_region_thickness":
                Need(args, 2);
                Set(args[1], Operators.GetRegionThickness(RegionsOf(args[0])));
                return;
            case "gen_region_histo":
                Need(args, 5);
                var histoRegion = Operators.GenRegionHisto(NumList(args[1]), Num(args[2]), Num(args[3]), Num(args[4]));
                Set(args[0], histoRegion);
                Show(histoRegion);
                return;
            case "gen_random_regions":
                Need(args, 8);
                Region[] randomRects = Operators.GenRandomRegions(Word(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7]));
                Set(args[0], randomRects);
                Show(randomRects);
                return;
            case "hamming_change_region":
                Need(args, 3);
                var hammingRegion = Operators.HammingChangeRegion(RegionsOf(args[0]), Num(args[2]));
                Set(args[1], hammingRegion);
                Show(hammingRegion);
                return;
            case "get_region_chain":
                Need(args, 4);
                Operators.GetRegionChain(RegionsOf(args[0]), out int chainRow, out int chainCol, out int[] chainCodes);
                Set(args[1], new[] { (double)chainRow });
                Set(args[2], new[] { (double)chainCol });
                Set(args[3], chainCodes.Select(item => (double)item).ToArray());
                return;
            case "inner_circle":
                Need(args, 4);
                int circleRow;
                int circleCol;
                double circleRadius;
                if (Get(args[0]) is Region[] circleObjects)
                    Operators.InnerCircle(circleObjects, out circleRow, out circleCol, out circleRadius);
                else
                    Operators.InnerCircle(RegionOf(args[0]), out circleRow, out circleCol, out circleRadius);
                Set(args[1], (double)circleRow);
                Set(args[2], (double)circleCol);
                Set(args[3], circleRadius);
                return;
            case "gen_region_points":
                Need(args, 3);
                int[] seedRows = NumList(args[1]).Select(item => (int)Math.Round(item)).ToArray();
                int[] seedColumns = NumList(args[2]).Select(item => (int)Math.Round(item)).ToArray();
                var pointRegion = Image != null
                    ? Operators.GenRegionPoints(Image, seedRows, seedColumns)
                    : Operators.GenRegionPoints(seedRows, seedColumns);
                Set(args[0], pointRegion);
                Show(pointRegion);
                return;
            case "difference":
                Need(args, 3);
                var diff = Operators.Difference(RegionOf(args[0]), RegionOf(args[1]));
                Set(args[2], diff);
                Show(diff);
                return;
            case "union1":
                Need(args, 2);
                var union = Get(args[0]) is Region[] group ? Operators.Union(group) : RegionOf(args[0]);
                Set(args[1], union);
                Show(union);
                return;
            case "select_shape":
                Need(args, 6);
                string feature = Unquote(args[2]);
                var selected = Get(args[0]) is Region[] input
                    ? Operators.SelectShape(input, new[] { feature }, Unquote(args[3]), new[] { Num(args[4]) }, new[] { Num(args[5]) })
                    : Operators.SelectShape(RegionOf(args[0]), new[] { feature }, Unquote(args[3]), new[] { Num(args[4]) }, new[] { Num(args[5]) });
                Set(args[1], selected);
                Show(selected);
                return;
            case "edges_sub_pix":
                Need(args, 6);
                if (!Unquote(args[2]).Equals("canny", StringComparison.OrdinalIgnoreCase))
                    throw new InvalidOperationException("這版只做 canny");
                EdgePoint[][] edges = Operators.EdgesSubPix(ImageOf(args[0]), Num(args[3]), Num(args[4]), Num(args[5]));
                Set(args[1], edges);
                ShowEdges(edges);
                return;
            case "threshold_sub_pix":
                Need(args, 3);
                SubpixFigure figure = Operators.ThresholdSubPix(ImageOf(args[0]), Num(args[2]));
                Set(args[1], figure);
                Shapes = SubpixFigure.Overlays(figure, 2);
                return;
            case "dev_display":
                Need(args, 1);
                Get(args[0]);
                Operators.DevDisplay();
                return;
            case "dev_set_draw":
                Operators.DevSetDraw();
                return;
            case "gauge_point":
            {
                string[] filled = FillGauge(args, 10, 14, 4, "1", "8", "'all'", "'best'");
                var point = Operators.GaugePoint(ImageOf(filled[0]), Num(filled[2]), Num(filled[3]), Num(filled[4]), Num(filled[5]), Num(filled[6]), Num(filled[7]), Word(filled[8]), Word(filled[9]));
                Set(filled[1], point.Cross);
                Set(filled[10], point.Hits.Select(hit => hit.Row).ToArray());
                Set(filled[11], point.Hits.Select(hit => hit.Column).ToArray());
                Set(filled[12], point.Hits.Select(hit => hit.Amplitude).ToArray());
                Set(filled[13], point.Hits.Select(hit => hit.Distance).ToArray());
                ShowEdges(point.Cross);
                return;
            }
            case "gauge_line":
            {
                string[] filled = FillGauge(args, 13, 17, 6, "1", "8", "'all'", "'best'");
                var line = Operators.GaugeLine(ImageOf(filled[0]), Num(filled[2]), Num(filled[3]), Num(filled[4]), Num(filled[5]), Num(filled[6]), Num(filled[7]), Num(filled[8]), Word(filled[9]), Word(filled[10]));
                Set(filled[1], new[] { line.Contour });
                Set(filled[11], line.Row1);
                Set(filled[12], line.Column1);
                Set(filled[13], line.Row2);
                Set(filled[14], line.Column2);
                Set(filled[15], line.Angle);
                Set(filled[16], (double)line.Used);
                ShowEdges(new[] { line.Contour });
                return;
            }
            case "gauge_circle":
            {
                string[] filled = FillGauge(args, 10, 14, 4, "1", "8", "'all'", "'best'");
                var circle = Operators.GaugeCircle(ImageOf(filled[0]), Num(filled[2]), Num(filled[3]), Num(filled[4]), Num(filled[5]), Num(filled[6]), Num(filled[7]), Word(filled[8]), Word(filled[9]));
                Set(filled[1], new[] { circle.Contour });
                Set(filled[10], circle.Row);
                Set(filled[11], circle.Column);
                Set(filled[12], circle.Radius);
                Set(filled[13], (double)circle.Used);
                ShowEdges(new[] { circle.Contour });
                return;
            }
            case "gauge_rectangle":
            {
                string[] filled = FillGauge(args, 14, 18, 6, "1", "8", "'all'", "'best'");
                var rect = Operators.GaugeRectangle(ImageOf(filled[0]), Num(filled[2]), Num(filled[3]), Num(filled[4]), Num(filled[5]), Num(filled[6]), Num(filled[7]), Num(filled[8]), Num(filled[9]), Word(filled[10]), Word(filled[11]));
                Set(filled[1], new[] { rect.Contour });
                Set(filled[12], rect.Row);
                Set(filled[13], rect.Column);
                Set(filled[14], rect.Phi);
                Set(filled[15], rect.Length1);
                Set(filled[16], rect.Length2);
                Set(filled[17], (double)rect.Used);
                ShowEdges(new[] { rect.Contour });
                return;
            }
            case "gauge_wedge":
            {
                string[] filled = FillGauge(args, 16, 20, 7, "1", "8", "'all'", "'best'");
                var wedge = Operators.GaugeWedge(ImageOf(filled[0]), Num(filled[2]), Num(filled[3]), Num(filled[4]), Num(filled[5]), Num(filled[6]), Num(filled[7]), Num(filled[8]), Num(filled[9]), Num(filled[10]), Word(filled[11]), Word(filled[12]));
                Set(filled[1], new[] { wedge.Contour });
                Set(filled[13], wedge.Row);
                Set(filled[14], wedge.Column);
                Set(filled[15], wedge.Radius1);
                Set(filled[16], wedge.Radius2);
                Set(filled[17], wedge.AngleStart);
                Set(filled[18], wedge.AngleExtent);
                Set(filled[19], (double)wedge.Used);
                ShowEdges(new[] { wedge.Contour });
                return;
            }
            case "gauge_polygon":
            {
                string[] filled = FillGauge(args, 8, 13, 3, "1", "8", "'all'", "'best'", "1");
                var polygon = Operators.GaugePolygon(ImageOf(filled[0]), NumList(filled[2]), NumList(filled[3]), Num(filled[4]), Num(filled[5]), Num(filled[6]), Word(filled[7]), Word(filled[8]), IntOf(filled[9]));
                Set(filled[1], new[] { polygon.Contour });
                Set(filled[10], polygon.Rows);
                Set(filled[11], polygon.Columns);
                Set(filled[12], (double)polygon.Used);
                ShowEdges(new[] { polygon.Contour });
                return;
            }
            case "distance_pp":
                Need(args, 5);
                Set(args[4], Operators.DistancePp(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3])));
                return;
            case "distance_pl":
                Need(args, 7);
                Set(args[6], Operators.DistancePl(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5])));
                return;
            case "distance_ps":
                Need(args, 7);
                Set(args[6], Operators.DistancePs(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5])));
                return;
            case "distance_lr":
                Need(args, 6);
                Set(args[5], Operators.DistanceLr(RegionsOf(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4])));
                return;
            case "distance_sr":
                Need(args, 6);
                Set(args[5], Operators.DistanceSr(RegionsOf(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4])));
                return;
            case "distance_lc":
                Need(args, 6);
                Set(args[5], Operators.DistanceLc(ContoursOf(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4])));
                return;
            case "distance_sc":
                Need(args, 6);
                Set(args[5], Operators.DistanceSc(ContoursOf(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4])));
                return;
            case "distance_ss":
                Need(args, 9);
                Set(args[8], Operators.DistanceSs(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7])));
                return;
            case "projection_pl":
                Need(args, 8);
                var projected = Operators.ProjectionPl(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]));
                Set(args[6], projected.Row);
                Set(args[7], projected.Column);
                return;
            case "distance_pc":
                Need(args, 6);
                Set(args[5], Operators.DistancePc(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4])));
                return;
            case "angle_ll":
                Need(args, 9);
                Set(args[8], Operators.AngleLl(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7])));
                return;
            case "intersection_ll":
                Need(args, 10);
                var hit = Operators.IntersectionLl(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7]));
                Set(args[8], hit.Row);
                Set(args[9], hit.Column);
                return;
            case "angle_lx":
                Need(args, 5);
                Set(args[4], Operators.AngleLx(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3])));
                return;
            case "line_orientation":
                Need(args, 5);
                Set(args[4], Operators.LineOrientation(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3])));
                return;
            case "line_position":
            {
                Need(args, 8);
                var placed = Operators.LinePosition(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]));
                Set(args[4], placed.RowCenter);
                Set(args[5], placed.ColumnCenter);
                Set(args[6], placed.Length);
                Set(args[7], placed.Phi);
                return;
            }
            case "intersection_segments":
            {
                Need(args, 11);
                var hit = Operators.IntersectionSegments(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7]));
                Set(args[8], hit.Row);
                Set(args[9], hit.Column);
                Set(args[10], (double)hit.Overlapping);
                return;
            }
            case "intersection_lines":
            {
                Need(args, 11);
                var hit = Operators.IntersectionLines(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7]));
                Set(args[8], hit.Row);
                Set(args[9], hit.Column);
                Set(args[10], (double)hit.Overlapping);
                return;
            }
            case "intersection_segment_line":
            {
                Need(args, 11);
                var hit = Operators.IntersectionSegmentLine(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7]));
                Set(args[8], hit.Row);
                Set(args[9], hit.Column);
                Set(args[10], (double)hit.Overlapping);
                return;
            }
            case "intersection_line_circle":
            {
                Need(args, 9);
                var hits = Operators.IntersectionLineCircle(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]));
                Set(args[7], hits.Rows);
                Set(args[8], hits.Columns);
                return;
            }
            case "distance_sl":
                Need(args, 9);
                Set(args[8], Operators.DistanceSl(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7])));
                return;
            case "intersection_circles":
            {
                Need(args, 8);
                var hits = Operators.IntersectionCircles(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]));
                Set(args[6], hits.Rows);
                Set(args[7], hits.Columns);
                return;
            }
            case "intersection_segment_circle":
            {
                Need(args, 9);
                var hits = Operators.IntersectionSegmentCircle(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]));
                Set(args[7], hits.Rows);
                Set(args[8], hits.Columns);
                return;
            }
            case "gen_measure_rectangle2":
            {
                Need(args, 9);
                Set(args[8], Operators.GenMeasureRectangle2(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), (int)Math.Round(Num(args[5]), MidpointRounding.ToEven), (int)Math.Round(Num(args[6]), MidpointRounding.ToEven), Word(args[7])));
                return;
            }
            case "measure_pos":
            {
                Need(args, 10);
                var edges = Operators.MeasurePos(ImageOf(args[0]), MeasureOf(args[1]), Num(args[2]), Num(args[3]), Word(args[4]), Word(args[5]));
                Set(args[6], edges.Rows);
                Set(args[7], edges.Columns);
                Set(args[8], edges.Amplitudes);
                Set(args[9], edges.Distances);
                return;
            }
            case "measure_pairs":
            {
                Need(args, 14);
                var pairs = Operators.MeasurePairs(ImageOf(args[0]), MeasureOf(args[1]), Num(args[2]), Num(args[3]), Word(args[4]), Word(args[5]));
                Set(args[6], pairs.RowFirst);
                Set(args[7], pairs.ColumnFirst);
                Set(args[8], pairs.AmplitudeFirst);
                Set(args[9], pairs.RowSecond);
                Set(args[10], pairs.ColumnSecond);
                Set(args[11], pairs.AmplitudeSecond);
                Set(args[12], pairs.IntraDistance);
                Set(args[13], pairs.InterDistance);
                return;
            }
            case "close_measure":
            {
                Need(args, 1);
                Operators.CloseMeasure(MeasureOf(args[0]));
                return;
            }
            case "create_metrology_model":
            {
                Need(args, 1);
                Set(args[0], Operators.CreateMetrologyModel());
                return;
            }
            case "set_metrology_model_image_size":
            {
                Need(args, 3);
                Operators.SetMetrologyModelImageSize(MetrologyOf(args[0]), (int)Math.Round(Num(args[1]), MidpointRounding.ToEven), (int)Math.Round(Num(args[2]), MidpointRounding.ToEven));
                return;
            }
            case "add_metrology_object_line_measure":
            {
                string[] filled = FillGauge(args, 10, 12, 1, "''", "''");
                Set(filled[11], (double)Operators.AddMetrologyObjectLineMeasure(MetrologyOf(filled[0]), Num(filled[1]), Num(filled[2]), Num(filled[3]), Num(filled[4]), Num(filled[5]), Num(filled[6]), Num(filled[7]), Num(filled[8]), Word(filled[9]), Word(filled[10])));
                return;
            }
            case "add_metrology_object_circle_measure":
            {
                string[] filled = FillGauge(args, 9, 11, 1, "''", "''");
                Set(filled[10], (double)Operators.AddMetrologyObjectCircleMeasure(MetrologyOf(filled[0]), Num(filled[1]), Num(filled[2]), Num(filled[3]), Num(filled[4]), Num(filled[5]), Num(filled[6]), Num(filled[7]), Word(filled[8]), Word(filled[9])));
                return;
            }
            case "add_metrology_object_ellipse_measure":
            {
                string[] filled = FillGauge(args, 11, 13, 1, "''", "''");
                Set(filled[12], (double)Operators.AddMetrologyObjectEllipseMeasure(MetrologyOf(filled[0]), Num(filled[1]), Num(filled[2]), Num(filled[3]), Num(filled[4]), Num(filled[5]), Num(filled[6]), Num(filled[7]), Num(filled[8]), Num(filled[9]), Word(filled[10]), Word(filled[11])));
                return;
            }
            case "apply_metrology_model":
            {
                Need(args, 2);
                Operators.ApplyMetrologyModel(ImageOf(args[0]), MetrologyOf(args[1]));
                return;
            }
            case "get_metrology_object_result":
            {
                Need(args, 6);
                Set(args[5], Operators.GetMetrologyObjectResult(MetrologyOf(args[0]), MetroIndex(args[1]), Word(args[2]), Word(args[3]), Word(args[4])));
                return;
            }
            case "get_metrology_object_result_contour":
            {
                Need(args, 5);
                EdgePoint[][] contours = Operators.GetMetrologyObjectResultContour(MetrologyOf(args[1]), MetroIndex(args[2]), Word(args[3]), Num(args[4]));
                Set(args[0], contours);
                ShowEdges(contours);
                return;
            }
            case "clear_metrology_model":
            {
                Need(args, 1);
                Operators.ClearMetrologyModel(MetrologyOf(args[0]));
                return;
            }
            case "gen_measure_arc":
            {
                string[] filled = FillGauge(args, 9, 10, 1, "'bilinear'");
                Set(filled[9], Operators.GenMeasureArc(Num(filled[0]), Num(filled[1]), Num(filled[2]), Num(filled[3]), Num(filled[4]), Num(filled[5]), (int)Math.Round(Num(filled[6]), MidpointRounding.ToEven), (int)Math.Round(Num(filled[7]), MidpointRounding.ToEven), Word(filled[8])));
                return;
            }
            case "measure_projection":
            {
                Need(args, 3);
                Set(args[2], Operators.MeasureProjection(ImageOf(args[0]), MeasureOf(args[1])));
                return;
            }
            case "measure_thresh":
            {
                string[] filled = FillGauge(args, 7, 8, 3, "'all'");
                var thresh = Operators.MeasureThresh(ImageOf(filled[0]), MeasureOf(filled[1]), Num(filled[2]), Num(filled[3]), Word(filled[4]));
                Set(filled[5], thresh.Rows);
                Set(filled[6], thresh.Columns);
                Set(filled[7], thresh.Distances);
                return;
            }
            case "translate_measure":
            {
                Need(args, 3);
                Operators.TranslateMeasure(MeasureOf(args[0]), Num(args[1]), Num(args[2]));
                return;
            }
            case "create_funct_1d_pairs":
            {
                Need(args, 3);
                Set(args[2], Operators.CreateFunct1DPairs(NumList(args[0]), NumList(args[1])));
                return;
            }
            case "get_y_value_funct_1d":
            {
                string[] filled = FillGauge(args, 3, 4, 1, "'constant'");
                double[] query = NumList(filled[1]);
                double[] values = Operators.GetYValueFunct1D(FunctOf(filled[0]), query, Word(filled[2]));
                if (values.Length == 1 && FunctQueryIsScalar(filled[1]))
                    Set(filled[3], values[0]);
                else
                    Set(filled[3], values);
                return;
            }
            case "sample_funct_1d":
            {
                string[] filled = FillGauge(args, 5, 6, 1, "'constant'");
                Set(filled[5], Operators.SampleFunct1D(FunctOf(filled[0]), Num(filled[1]), Num(filled[2]), Num(filled[3]), Word(filled[4])));
                return;
            }
            case "zero_crossings_funct_1d":
            {
                Need(args, 2);
                Set(args[1], Operators.ZeroCrossingsFunct1D(FunctOf(args[0])));
                return;
            }
            case "create_funct_1d_array":
            {
                Need(args, 2);
                Set(args[1], Operators.CreateFunct1DArray(NumList(args[0])));
                return;
            }
            case "funct_1d_to_pairs":
            {
                Need(args, 3);
                var pairs = Operators.Funct1DToPairs(FunctOf(args[0]));
                Set(args[1], pairs.X);
                Set(args[2], pairs.Y);
                return;
            }
            case "integrate_funct_1d":
            {
                Need(args, 4);
                Set(args[3], Operators.IntegrateFunct1D(FunctOf(args[0]), Num(args[1]), Num(args[2])));
                return;
            }
            case "derivate_funct_1d":
            {
                string[] filled = FillGauge(args, 2, 3, 1, "'first'");
                Set(filled[2], Operators.DerivateFunct1D(FunctOf(filled[0]), Word(filled[1])));
                return;
            }
            case "invert_funct_1d":
            {
                Need(args, 2);
                Set(args[1], Operators.InvertFunct1D(FunctOf(args[0])));
                return;
            }
            case "local_min_max_funct_1d":
            {
                Need(args, 3);
                var extrema = Operators.LocalMinMaxFunct1D(FunctOf(args[0]));
                Set(args[1], extrema.MinX);
                Set(args[2], extrema.MaxX);
                return;
            }
            case "abs_funct_1d":
            {
                Need(args, 2);
                Set(args[1], Operators.AbsFunct1D(FunctOf(args[0])));
                return;
            }
            case "compose_funct_1d":
            {
                string[] filled = FillGauge(args, 3, 4, 1, "'constant'");
                Set(filled[3], Operators.ComposeFunct1D(FunctOf(filled[0]), FunctOf(filled[1]), Word(filled[2])));
                return;
            }
            case "distance_pr":
            {
                Need(args, 5);
                double[] pointRows = NumList(args[1]);
                double[] pointCols = NumList(args[2]);
                var distance = Operators.DistancePr(RegionOf(args[0]), pointRows, pointCols);
                if (distance.Min.Length == 1 && FunctQueryIsScalar(args[1]) && FunctQueryIsScalar(args[2]))
                {
                    Set(args[3], distance.Min[0]);
                    Set(args[4], distance.Max[0]);
                }
                else
                {
                    Set(args[3], distance.Min);
                    Set(args[4], distance.Max);
                }
                return;
            }
            case "distance_rr":
            {
                Need(args, 4);
                var distance = Operators.DistanceRr(RegionOf(args[0]), RegionOf(args[1]));
                Set(args[2], distance.Min);
                Set(args[3], distance.Max);
                return;
            }
            case "intersection_line_contour_xld":
            {
                Need(args, 7);
                var hits = Operators.IntersectionLineContourXld(ContoursOf(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]));
                Set(args[5], hits.Rows);
                Set(args[6], hits.Columns);
                return;
            }
            case "intersection_segment_contour_xld":
            {
                Need(args, 7);
                var hits = Operators.IntersectionSegmentContourXld(ContoursOf(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]));
                Set(args[5], hits.Rows);
                Set(args[6], hits.Columns);
                return;
            }
            case "dist_ellipse_contour_xld":
            {
                Need(args, 7);
                Set(args[6], Operators.DistEllipseContourXld(ContoursOf(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5])));
                return;
            }
            case "dist_rectangle2_contour_xld":
            {
                Need(args, 7);
                Set(args[6], Operators.DistRectangle2ContourXld(ContoursOf(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5])));
                return;
            }
            case "intersection_circle_contour_xld":
            {
                Need(args, 6);
                var hits = Operators.IntersectionCircleContourXld(ContoursOf(args[0]), Num(args[1]), Num(args[2]), Num(args[3]));
                Set(args[4], hits.Rows);
                Set(args[5], hits.Columns);
                return;
            }
            case "mirror_image":
            {
                Need(args, 3);
                var mirrored = Operators.MirrorImage(ImageOf(args[0]), Word(args[2]));
                Set(args[1], mirrored);
                Image = mirrored;
                return;
            }
            case "rotate_image":
            {
                Need(args, 4);
                var rotated = Operators.RotateImage(ImageOf(args[0]), Num(args[2]), Word(args[3]));
                Set(args[1], rotated);
                Image = rotated;
                return;
            }
            case "zoom_image_factor":
            {
                Need(args, 5);
                var zoomed = Operators.ZoomImageFactor(ImageOf(args[0]), Num(args[2]), Num(args[3]), Word(args[4]));
                Set(args[1], zoomed);
                Image = zoomed;
                return;
            }
            case "zoom_image_size":
            {
                Need(args, 5);
                var zoomed = Operators.ZoomImageSize(ImageOf(args[0]), IntOf(args[2]), IntOf(args[3]), Word(args[4]));
                Set(args[1], zoomed);
                Image = zoomed;
                return;
            }
            case "hom_mat2d_identity":
            {
                Need(args, 1);
                Set(args[0], Operators.HomMat2dIdentity());
                return;
            }
            case "hom_mat2d_translate":
            {
                Need(args, 4);
                Set(args[3], Operators.HomMat2dTranslate(NumList(args[0]), Num(args[1]), Num(args[2])));
                return;
            }
            case "hom_mat2d_translate_local":
            {
                Need(args, 4);
                Set(args[3], Operators.HomMat2dTranslateLocal(NumList(args[0]), Num(args[1]), Num(args[2])));
                return;
            }
            case "hom_mat2d_rotate":
            {
                Need(args, 5);
                Set(args[4], Operators.HomMat2dRotate(NumList(args[0]), Num(args[1]), Num(args[2]), Num(args[3])));
                return;
            }
            case "hom_mat2d_rotate_local":
            {
                Need(args, 5);
                Set(args[4], Operators.HomMat2dRotateLocal(NumList(args[0]), Num(args[1]), Num(args[2]), Num(args[3])));
                return;
            }
            case "hom_mat2d_scale":
            {
                Need(args, 6);
                Set(args[5], Operators.HomMat2dScale(NumList(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4])));
                return;
            }
            case "hom_mat2d_scale_local":
            {
                Need(args, 6);
                Set(args[5], Operators.HomMat2dScaleLocal(NumList(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4])));
                return;
            }
            case "hom_mat2d_slant":
            {
                Need(args, 6);
                Set(args[5], Operators.HomMat2dSlant(NumList(args[0]), Num(args[1]), Word(args[2]), Num(args[3]), Num(args[4])));
                return;
            }
            case "hom_mat2d_compose":
            {
                Need(args, 3);
                Set(args[2], Operators.HomMat2dCompose(NumList(args[0]), NumList(args[1])));
                return;
            }
            case "hom_mat2d_invert":
            {
                Need(args, 2);
                Set(args[1], Operators.HomMat2dInvert(NumList(args[0])));
                return;
            }
            case "hom_mat2d_determinant":
            {
                Need(args, 2);
                Set(args[1], Operators.HomMat2dDeterminant(NumList(args[0])));
                return;
            }
            case "affine_trans_pixel":
            {
                Need(args, 5);
                double[] rows = NumList(args[1]);
                double[] cols = NumList(args[2]);
                var moved = Operators.AffineTransPixel(NumList(args[0]), rows, cols);
                if (IsScalarNumber(args[1]) && IsScalarNumber(args[2]) && moved.Rows.Length == 1)
                {
                    Set(args[3], moved.Rows[0]);
                    Set(args[4], moved.Columns[0]);
                }
                else
                {
                    Set(args[3], moved.Rows);
                    Set(args[4], moved.Columns);
                }
                return;
            }
            case "affine_trans_point_2d":
            {
                Need(args, 5);
                double[] px = NumList(args[1]);
                double[] py = NumList(args[2]);
                var moved = Operators.AffineTransPoint2d(NumList(args[0]), px, py);
                if (IsScalarNumber(args[1]) && IsScalarNumber(args[2]) && moved.Rows.Length == 1)
                {
                    Set(args[3], moved.Rows[0]);
                    Set(args[4], moved.Columns[0]);
                }
                else
                {
                    Set(args[3], moved.Rows);
                    Set(args[4], moved.Columns);
                }
                return;
            }
            case "affine_trans_image":
            {
                Need(args, 5);
                var warped = Operators.AffineTransImage(ImageOf(args[0]), NumList(args[2]), Word(args[3]), Word(args[4]));
                Set(args[1], warped);
                Image = warped;
                return;
            }
            case "polar_trans_image_ext":
            {
                Need(args, 11);
                int wide = (int)Math.Round(Num(args[8]), MidpointRounding.ToEven);
                int high = (int)Math.Round(Num(args[9]), MidpointRounding.ToEven);
                var polar = Operators.PolarTransImageExt(ImageOf(args[0]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7]), wide, high, Word(args[10]));
                Set(args[1], polar);
                Image = polar;
                return;
            }
            case "hom_vector_to_proj_hom_mat2d":
            {
                Need(args, 7);
                Set(args[6], Operators.HomVectorToProjHomMat2d(NumList(args[0]), NumList(args[1]), NumList(args[2]), NumList(args[3]), NumList(args[4]), NumList(args[5])));
                return;
            }
            case "projective_trans_pixel":
            {
                Need(args, 5);
                double[] rows = NumList(args[1]);
                double[] cols = NumList(args[2]);
                var moved = Operators.ProjectiveTransPixel(NumList(args[0]), rows, cols);
                if (IsScalarNumber(args[1]) && IsScalarNumber(args[2]) && moved.Rows.Length == 1)
                {
                    Set(args[3], moved.Rows[0]);
                    Set(args[4], moved.Columns[0]);
                }
                else
                {
                    Set(args[3], moved.Rows);
                    Set(args[4], moved.Columns);
                }
                return;
            }
            case "projective_trans_image":
            {
                Need(args, 5);
                var warped = Operators.ProjectiveTransImage(ImageOf(args[0]), NumList(args[2]), Word(args[3]), Word(args[4]));
                Set(args[1], warped);
                Image = warped;
                return;
            }
            case "vector_to_hom_mat2d":
            {
                Need(args, 5);
                Set(args[4], Operators.VectorToHomMat2d(NumList(args[0]), NumList(args[1]), NumList(args[2]), NumList(args[3])));
                return;
            }
            case "vector_to_similarity":
            {
                Need(args, 5);
                Set(args[4], Operators.VectorToSimilarity(NumList(args[0]), NumList(args[1]), NumList(args[2]), NumList(args[3])));
                return;
            }
            case "vector_to_rigid":
            {
                Need(args, 5);
                Set(args[4], Operators.VectorToRigid(NumList(args[0]), NumList(args[1]), NumList(args[2]), NumList(args[3])));
                return;
            }
            case "hom_mat2d_reflect":
            {
                Need(args, 6);
                Set(args[5], Operators.HomMat2dReflect(NumList(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4])));
                return;
            }
            case "hom_mat2d_to_affine_par":
            {
                Need(args, 7);
                double[] parts = Operators.HomMat2dToAffinePar(NumList(args[0]));
                Set(args[1], parts[0]);
                Set(args[2], parts[1]);
                Set(args[3], parts[2]);
                Set(args[4], parts[3]);
                Set(args[5], parts[4]);
                Set(args[6], parts[5]);
                return;
            }
            case "polar_trans_image_inv":
            {
                Need(args, 11);
                int wide = (int)Math.Round(Num(args[8]), MidpointRounding.ToEven);
                int high = (int)Math.Round(Num(args[9]), MidpointRounding.ToEven);
                var restored = Operators.PolarTransImageInv(ImageOf(args[0]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7]), wide, high, Word(args[10]));
                Set(args[1], restored);
                Image = restored;
                return;
            }
            case "shift_image":
            {
                Need(args, 4);
                var shifted = Operators.ShiftImage(ImageOf(args[0]), Num(args[2]), Num(args[3]));
                Set(args[1], shifted);
                Image = shifted;
                return;
            }
            case "pad_image":
            {
                Need(args, 8);
                var padded = Operators.PadImage(ImageOf(args[0]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Word(args[7]));
                Set(args[1], padded);
                Image = padded;
                return;
            }
            case "affine_trans_image_size":
            {
                Need(args, 6);
                int wide = (int)Math.Round(Num(args[4]), MidpointRounding.ToEven);
                int high = (int)Math.Round(Num(args[5]), MidpointRounding.ToEven);
                var warped = Operators.AffineTransImageSize(ImageOf(args[0]), NumList(args[2]), Word(args[3]), wide, high);
                Set(args[1], warped);
                Image = warped;
                return;
            }
            case "tile_images_offset":
            {
                Need(args, 10);
                int wide = (int)Math.Round(Num(args[8]), MidpointRounding.ToEven);
                int high = (int)Math.Round(Num(args[9]), MidpointRounding.ToEven);
                var tiled = Operators.TileImagesOffset(
                    ImageOf(args[0]),
                    (int)Math.Round(Num(args[2]), MidpointRounding.ToEven),
                    (int)Math.Round(Num(args[3]), MidpointRounding.ToEven),
                    (int)Math.Round(Num(args[4]), MidpointRounding.ToEven),
                    (int)Math.Round(Num(args[5]), MidpointRounding.ToEven),
                    (int)Math.Round(Num(args[6]), MidpointRounding.ToEven),
                    (int)Math.Round(Num(args[7]), MidpointRounding.ToEven),
                    wide, high);
                Set(args[1], tiled);
                Image = tiled;
                return;
            }
            case "projective_trans_image_size":
            {
                Need(args, 6);
                int wide = (int)Math.Round(Num(args[4]), MidpointRounding.ToEven);
                int high = (int)Math.Round(Num(args[5]), MidpointRounding.ToEven);
                var warped = Operators.ProjectiveTransImageSize(ImageOf(args[0]), NumList(args[2]), Word(args[3]), wide, high);
                Set(args[1], warped);
                Image = warped;
                return;
            }
            case "vector_angle_to_rigid":
            {
                Need(args, 7);
                Set(args[6], Operators.VectorAngleToRigid(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5])));
                return;
            }
            case "create_pose":
            {
                Need(args, 10);
                Set(args[9], Operators.CreatePose(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Word(args[6]), Word(args[7]), Word(args[8])));
                return;
            }
            case "convert_pose_type":
            {
                Need(args, 5);
                Set(args[4], Operators.ConvertPoseType(NumList(args[0]), Word(args[1]), Word(args[2]), Word(args[3])));
                return;
            }
            case "pose_to_hom_mat3d":
            {
                Need(args, 2);
                Set(args[1], Operators.PoseToHomMat3d(NumList(args[0])));
                return;
            }
            case "hom_mat3d_to_pose":
            {
                Need(args, 2);
                Set(args[1], Operators.HomMat3dToPose(NumList(args[0])));
                return;
            }
            case "pose_invert":
            {
                Need(args, 2);
                Set(args[1], Operators.PoseInvert(NumList(args[0])));
                return;
            }
            case "pose_compose":
            {
                Need(args, 3);
                Set(args[2], Operators.PoseCompose(NumList(args[0]), NumList(args[1])));
                return;
            }
            case "hom_mat3d_identity":
            {
                Need(args, 1);
                Set(args[0], Operators.HomMat3dIdentity());
                return;
            }
            case "hom_mat3d_translate":
            {
                Need(args, 5);
                Set(args[4], Operators.HomMat3dTranslate(NumList(args[0]), Num(args[1]), Num(args[2]), Num(args[3])));
                return;
            }
            case "hom_mat3d_rotate":
            {
                Need(args, 7);
                Set(args[6], Operators.HomMat3dRotate(NumList(args[0]), Num(args[1]), Word(args[2]), Num(args[3]), Num(args[4]), Num(args[5])));
                return;
            }
            case "hom_mat3d_compose":
            {
                Need(args, 3);
                Set(args[2], Operators.HomMat3dCompose(NumList(args[0]), NumList(args[1])));
                return;
            }
            case "hom_mat3d_invert":
            {
                Need(args, 2);
                Set(args[1], Operators.HomMat3dInvert(NumList(args[0])));
                return;
            }
            case "affine_trans_point_3d":
            {
                Need(args, 7);
                var moved = Operators.AffineTransPoint3d(NumList(args[0]), NumList(args[1]), NumList(args[2]), NumList(args[3]));
                if (IsScalarNumber(args[1]) && IsScalarNumber(args[2]) && IsScalarNumber(args[3]) && moved.Qx.Length == 1)
                {
                    Set(args[4], moved.Qx[0]);
                    Set(args[5], moved.Qy[0]);
                    Set(args[6], moved.Qz[0]);
                }
                else
                {
                    Set(args[4], moved.Qx);
                    Set(args[5], moved.Qy);
                    Set(args[6], moved.Qz);
                }
                return;
            }
            case "axis_angle_to_quat":
            {
                Need(args, 5);
                Set(args[4], Operators.AxisAngleToQuat(Num(args[0]), Num(args[1]), Num(args[2]), Num(args[3])));
                return;
            }
            case "quat_compose":
            {
                Need(args, 3);
                Set(args[2], Operators.QuatCompose(NumList(args[0]), NumList(args[1])));
                return;
            }
            case "quat_conjugate":
            {
                Need(args, 2);
                Set(args[1], Operators.QuatConjugate(NumList(args[0])));
                return;
            }
            case "quat_normalize":
            {
                Need(args, 2);
                Set(args[1], Operators.QuatNormalize(NumList(args[0])));
                return;
            }
            case "quat_invert":
            {
                Need(args, 2);
                Set(args[1], Operators.QuatInvert(NumList(args[0])));
                return;
            }
            case "quat_to_hom_mat3d":
            {
                Need(args, 2);
                Set(args[1], Operators.QuatToHomMat3d(NumList(args[0])));
                return;
            }
            case "pose_to_quat":
            {
                Need(args, 2);
                Set(args[1], Operators.PoseToQuat(NumList(args[0])));
                return;
            }
            case "quat_to_pose":
            {
                Need(args, 2);
                Set(args[1], Operators.QuatToPose(NumList(args[0])));
                return;
            }
            case "quat_rotate_point":
            {
                Need(args, 7);
                var spun = Operators.QuatRotatePoint(NumList(args[0]), NumList(args[1]), NumList(args[2]), NumList(args[3]));
                if (IsScalarNumber(args[1]) && IsScalarNumber(args[2]) && IsScalarNumber(args[3]) && spun.Qx.Length == 1)
                {
                    Set(args[4], spun.Qx[0]);
                    Set(args[5], spun.Qy[0]);
                    Set(args[6], spun.Qz[0]);
                }
                else
                {
                    Set(args[4], spun.Qx);
                    Set(args[5], spun.Qy);
                    Set(args[6], spun.Qz);
                }
                return;
            }
            case "polar_trans_region":
            {
                Need(args, 10);
                int wide = (int)Math.Round(Num(args[8]), MidpointRounding.ToEven);
                int high = (int)Math.Round(Num(args[9]), MidpointRounding.ToEven);
                Region[] polar = Operators.PolarTransRegion(RegionsOf(args[0]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7]), wide, high);
                Set(args[1], polar);
                Show(polar);
                return;
            }
            case "polar_trans_region_inv":
            {
                Need(args, 10);
                int wide = (int)Math.Round(Num(args[8]), MidpointRounding.ToEven);
                int high = (int)Math.Round(Num(args[9]), MidpointRounding.ToEven);
                Region[] restored = Operators.PolarTransRegionInv(RegionsOf(args[0]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7]), wide, high);
                Set(args[1], restored);
                Show(restored);
                return;
            }
            case "smallest_rectangle2":
            {
                Need(args, 6);
                OrientedRectangle[] rects = Operators.SmallestRectangle2(RegionsOf(args[0]));
                Set(args[1], rects.Select(item => item.Row).ToArray());
                Set(args[2], rects.Select(item => item.Column).ToArray());
                Set(args[3], rects.Select(item => item.Phi).ToArray());
                Set(args[4], rects.Select(item => item.Length1).ToArray());
                Set(args[5], rects.Select(item => item.Length2).ToArray());
                return;
            }
            case "smallest_circle":
            {
                Need(args, 4);
                EnclosingCircle[] circles = Operators.SmallestCircle(RegionsOf(args[0]));
                Set(args[1], circles.Select(item => item.Row).ToArray());
                Set(args[2], circles.Select(item => item.Column).ToArray());
                Set(args[3], circles.Select(item => item.Radius).ToArray());
                return;
            }
            case "gray_features":
            {
                Need(args, 4);
                Set(args[3], Operators.GrayFeatures(RegionsOf(args[0]), ImageOf(args[1]), WordList(args[2])));
                return;
            }
            case "region_features":
            {
                Need(args, 3);
                Set(args[2], Operators.RegionFeatures(RegionsOf(args[0]), WordList(args[1])));
                return;
            }
            case "get_image_size":
            {
                Need(args, 3);
                var size = Operators.GetImageSize(ImageOf(args[0]));
                Set(args[1], (double)size.Width);
                Set(args[2], (double)size.Height);
                return;
            }
            case "get_grayval":
            {
                Need(args, 4);
                bool scalar = FunctQueryIsScalar(args[1]) && FunctQueryIsScalar(args[2]);
                GrayReadout gray = Operators.GetGrayval(ImageOf(args[0]), NumList(args[1]), NumList(args[2]), scalar);
                if (gray.Scalar)
                    Set(args[3], (double)gray.Values[0]);
                else
                    Set(args[3], gray.Values.Select(item => (double)item).ToArray());
                return;
            }
            case "min_max_gray":
            {
                string[] filled = FillGauge(args, 5, 6, 3, "0");
                var range = Operators.MinMaxGray(RegionsOf(filled[0]), ImageOf(filled[1]), Num(filled[2]));
                Set(filled[3], range.Min);
                Set(filled[4], range.Max);
                Set(filled[5], range.Range);
                return;
            }
            case "gray_histo":
            {
                Need(args, 4);
                var histo = Operators.GrayHisto(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], histo.Absolute.Select(item => (double)item).ToArray());
                Set(args[3], histo.Relative);
                return;
            }
            case "gray_projections":
            {
                string[] filled = FillGauge(args, 4, 5, 2, "'simple'");
                var proj = Operators.GrayProjections(RegionsOf(filled[0]), ImageOf(filled[1]), Word(filled[2]));
                Set(filled[3], proj.Hor);
                Set(filled[4], proj.Vert);
                return;
            }
            case "points_harris":
            {
                string[] filled = FillGauge(args, 3, 7, 2, "1", "0.05", "0.04", "'false'");
                var peaks = Operators.PointsHarris(ImageOf(filled[0]), Num(filled[1]), Num(filled[2]), Num(filled[3]), Word(filled[4]));
                Set(filled[5], peaks.Rows);
                Set(filled[6], peaks.Columns);
                return;
            }
            case "points_foerstner":
            {
                Need(args, 5);
                var corners = Operators.PointsFoerstner(ImageOf(args[0]), Num(args[1]), Num(args[2]));
                Set(args[3], corners.Rows);
                Set(args[4], corners.Columns);
                return;
            }
            case "cooc_feature_image":
            {
                string[] filled = FillGauge(args, 6, 8, 4, "8", "'0'");
                var cooc = Operators.CoocFeatureImage(RegionsOf(filled[0]), ImageOf(filled[1]), Num(filled[2]), Word(filled[3]));
                Set(filled[4], cooc.Energy);
                Set(filled[5], cooc.Correlation);
                Set(filled[6], cooc.Homogeneity);
                Set(filled[7], cooc.Contrast);
                return;
            }
            case "local_max_sub_pix":
            {
                string[] filled = FillGauge(args, 5, 6, 2, "'facet'");
                var peaks = Operators.LocalMaxSubPix(ImageOf(filled[0]), Word(filled[1]), Num(filled[2]), Num(filled[3]));
                Set(filled[4], peaks.Rows);
                Set(filled[5], peaks.Columns);
                return;
            }
            case "local_min_sub_pix":
            {
                string[] filled = FillGauge(args, 5, 6, 2, "'facet'");
                var peaks = Operators.LocalMinSubPix(ImageOf(filled[0]), Word(filled[1]), Num(filled[2]), Num(filled[3]));
                Set(filled[4], peaks.Rows);
                Set(filled[5], peaks.Columns);
                return;
            }
            case "points_lepetit":
            {
                string[] filled = FillGauge(args, 4, 5, 2, "'true'");
                var corners = Operators.PointsLepetit(ImageOf(filled[0]), Num(filled[1]), Word(filled[2]));
                Set(filled[3], corners.Rows);
                Set(filled[4], corners.Columns);
                return;
            }
            case "entropy_gray":
            {
                string[] filled = FillGauge(args, 3, 4, 1, "'2'");
                Set(filled[3], Operators.EntropyGray(RegionsOf(filled[0]), ImageOf(filled[1]), Word(filled[2])));
                return;
            }
            case "moments_gray_plane":
            {
                Need(args, 7);
                var plane = Operators.MomentsGrayPlane(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], plane.MRow);
                Set(args[3], plane.MCol);
                Set(args[4], plane.Alpha);
                Set(args[5], plane.Beta);
                Set(args[6], plane.Mean);
                return;
            }
            case "plane_deviation":
            {
                Need(args, 3);
                Set(args[2], Operators.PlaneDeviation(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "area_center_gray":
            {
                Need(args, 5);
                var grayCenter = Operators.AreaCenterGray(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], grayCenter.Area);
                Set(args[3], grayCenter.Row);
                Set(args[4], grayCenter.Column);
                return;
            }
            case "saddle_points_sub_pix":
            {
                Need(args, 5);
                var saddles = Operators.SaddlePointsSubPix(ImageOf(args[0]), Num(args[1]), Num(args[2]));
                Set(args[3], saddles.Rows);
                Set(args[4], saddles.Columns);
                return;
            }
            case "histo_2dim":
            {
                Need(args, 3);
                ImageBuffer histo = Operators.Histo2Dim(ImageOf(args[0]), ImageOf(args[1]));
                Set(args[2], histo);
                Show(histo);
                return;
            }
            case "corner_response":
            {
                string[] filled = FillGauge(args, 2, 5, 1, "3", "0.04", "0.001");
                ImageBuffer corner = Operators.CornerResponse(ImageOf(filled[0]), Num(filled[1]), Num(filled[2]), Num(filled[3]));
                Set(filled[4], corner);
                Show(corner);
                return;
            }
            case "get_grayval_interpolated":
            {
                string[] filled = FillGauge(args, 4, 5, 1, "'bilinear'");
                bool scalar = FunctQueryIsScalar(filled[1]) && FunctQueryIsScalar(filled[2]);
                var sampled = Operators.GetGrayvalInterpolated(ImageOf(filled[0]), NumList(filled[1]), NumList(filled[2]), Word(filled[3]), scalar);
                if (sampled.Scalar)
                    Set(filled[4], sampled.Values[0]);
                else
                    Set(filled[4], sampled.Values);
                return;
            }
            case "gray_histo_range":
            {
                Need(args, 7);
                var rangeHisto = Operators.GrayHistoRange(RegionsOf(args[0]), ImageOf(args[1]), Num(args[2]), Num(args[3]), Num(args[4]));
                Set(args[5], rangeHisto.Histo.Select(item => (double)item).ToArray());
                Set(args[6], rangeHisto.BinSize);
                return;
            }
            case "elliptic_axis_gray":
            {
                Need(args, 5);
                var grayAxis = Operators.EllipticAxisGray(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], grayAxis.Ra);
                Set(args[3], grayAxis.Rb);
                Set(args[4], grayAxis.Phi);
                return;
            }
            case "gray_histo_abs":
            {
                string[] filled = FillGauge(args, 3, 4, 1, "1");
                Set(filled[3], Operators.GrayHistoAbs(RegionsOf(filled[0]), ImageOf(filled[1]), Num(filled[2])).Select(item => (double)item).ToArray());
                return;
            }
            case "select_gray":
            {
                Need(args, 7);
                Region[] kept = Operators.SelectGray(RegionsOf(args[0]), ImageOf(args[1]), WordList(args[2]), Word(args[3]), NumList(args[4]), NumList(args[5]));
                Set(args[6], kept);
                Show(kept);
                return;
            }
            case "diameter_region":
            {
                Need(args, 6);
                var span = Operators.DiameterRegion(RegionsOf(args[0]));
                Set(args[1], span.Row1);
                Set(args[2], span.Column1);
                Set(args[3], span.Row2);
                Set(args[4], span.Column2);
                Set(args[5], span.Diameter);
                return;
            }
            case "elliptic_axis":
            {
                Need(args, 4);
                var axis = Operators.EllipticAxis(RegionsOf(args[0]));
                Set(args[1], axis.Ra);
                Set(args[2], axis.Rb);
                Set(args[3], axis.Phi);
                return;
            }
            case "orientation_region":
            {
                Need(args, 2);
                Set(args[1], Operators.OrientationRegion(RegionsOf(args[0])));
                return;
            }
            case "circularity":
            {
                Need(args, 2);
                Set(args[1], Operators.Circularity(RegionsOf(args[0])));
                return;
            }
            case "compactness":
            {
                Need(args, 2);
                Set(args[1], Operators.Compactness(RegionsOf(args[0])));
                return;
            }
            case "convexity":
            {
                Need(args, 2);
                Set(args[1], Operators.Convexity(RegionsOf(args[0])));
                return;
            }
            case "contlength":
            {
                Need(args, 2);
                Set(args[1], Operators.Contlength(RegionsOf(args[0])));
                return;
            }
            case "rectangularity":
            {
                Need(args, 2);
                Set(args[1], Operators.Rectangularity(RegionsOf(args[0])));
                return;
            }
            case "roundness":
            {
                Need(args, 2);
                Set(args[1], Operators.Roundness(RegionsOf(args[0])));
                return;
            }
            case "eccentricity":
            {
                Need(args, 2);
                Set(args[1], Operators.Eccentricity(RegionsOf(args[0])));
                return;
            }
            case "select_shape_std":
            {
                Need(args, 4);
                Region[] keptStd = Operators.SelectShapeStd(RegionsOf(args[0]), Word(args[2]), Num(args[3]));
                Set(args[1], keptStd);
                Show(keptStd);
                return;
            }
            case "select_shape_proto":
            {
                Need(args, 6);
                Region[] keptProto = Operators.SelectShapeProto(RegionsOf(args[0]), RegionsOf(args[1]), Word(args[3]), Num(args[4]), Num(args[5]));
                Set(args[2], keptProto);
                Show(keptProto);
                return;
            }
            case "moments_region_2nd":
            {
                Need(args, 4);
                var moments = Operators.MomentsRegion2nd(RegionsOf(args[0]));
                Set(args[1], moments.M11);
                Set(args[2], moments.M20);
                Set(args[3], moments.M02);
                return;
            }
            case "moments_region_3rd":
            {
                Need(args, 5);
                var moments3 = Operators.MomentsRegion3rd(RegionsOf(args[0]));
                Set(args[1], moments3.M21);
                Set(args[2], moments3.M12);
                Set(args[3], moments3.M03);
                Set(args[4], moments3.M30);
                return;
            }
            case "area_holes":
            {
                Need(args, 2);
                Set(args[1], Operators.AreaHoles(RegionsOf(args[0])));
                return;
            }
            case "sort_feature":
            {
                Need(args, 4);
                Region[] sorted = Operators.SortFeature(RegionsOf(args[0]), Word(args[2]), Word(args[3]));
                Set(args[1], sorted);
                Show(sorted);
                return;
            }
            case "select_top":
            {
                Need(args, 5);
                Region[] top = Operators.SelectTop(RegionsOf(args[0]), Num(args[2]), Word(args[3]), Word(args[4]));
                Set(args[1], top);
                Show(top);
                return;
            }
            case "select_extreme":
            {
                Need(args, 4);
                Region[] extreme = Operators.SelectExtreme(RegionsOf(args[0]), Word(args[2]), Word(args[3]));
                Set(args[1], extreme);
                Show(extreme);
                return;
            }
            case "feature_rank":
            {
                Need(args, 4);
                Set(args[3], Operators.FeatureRank(RegionsOf(args[0]), Word(args[1]), Word(args[2])));
                return;
            }
            case "select_rank":
            {
                Need(args, 5);
                Region[] ranked = Operators.SelectRank(RegionsOf(args[0]), NumList(args[2]), Word(args[3]), Word(args[4]));
                Set(args[1], ranked);
                Show(ranked);
                return;
            }
            case "feature_index":
            {
                Need(args, 4);
                Set(args[3], Operators.FeatureIndex(RegionsOf(args[0]), Word(args[1]), Word(args[2])));
                return;
            }
            case "select_relative":
            {
                Need(args, 5);
                Region[] relative = Operators.SelectRelative(RegionsOf(args[0]), Num(args[2]), Word(args[3]), Word(args[4]));
                Set(args[1], relative);
                Show(relative);
                return;
            }
            case "feature_range":
            {
                Need(args, 4);
                var range = Operators.FeatureRange(RegionsOf(args[0]), Word(args[1]));
                Set(args[2], range.Minimum);
                Set(args[3], range.Maximum);
                return;
            }
            case "gray_offset":
            {
                Need(args, 4);
                var offset = Operators.GrayOffset(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], offset.DRow);
                Set(args[3], offset.DColumn);
                return;
            }
            case "gray_shift":
            {
                Need(args, 3);
                Set(args[2], Operators.GrayShift(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "gray_direction":
            {
                Need(args, 3);
                Set(args[2], Operators.GrayDirection(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "bright_side":
            {
                Need(args, 3);
                Set(args[2], Operators.BrightSide(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "gray_balance":
            {
                Need(args, 3);
                Set(args[2], Operators.GrayBalance(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "bright_half":
            {
                Need(args, 3);
                Region[] brightHalf = Operators.BrightHalf(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], brightHalf);
                Show(brightHalf);
                return;
            }
            case "dark_half":
            {
                Need(args, 3);
                Region[] darkHalf = Operators.DarkHalf(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], darkHalf);
                Show(darkHalf);
                return;
            }
            case "select_bright":
            {
                Need(args, 5);
                Region[] brightKept = Operators.SelectBright(RegionsOf(args[0]), ImageOf(args[1]), Word(args[3]), Num(args[4]));
                Set(args[2], brightKept);
                Show(brightKept);
                return;
            }
            case "edge_contrast":
            {
                Need(args, 3);
                Set(args[2], Operators.EdgeContrast(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "edge_abs":
            {
                Need(args, 3);
                Set(args[2], Operators.EdgeAbs(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "inner_gray":
            {
                Need(args, 3);
                Set(args[2], Operators.InnerGray(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "outer_gray":
            {
                Need(args, 3);
                Set(args[2], Operators.OuterGray(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "select_edge":
            {
                string[] filled = FillGauge(args, 3, 4, 1, "10");
                Region[] edgeKept = Operators.SelectEdge(RegionsOf(filled[0]), ImageOf(filled[1]), Num(filled[3]));
                Set(filled[2], edgeKept);
                Show(edgeKept);
                return;
            }
            case "select_soft":
            {
                string[] filled = FillGauge(args, 3, 4, 1, "10");
                Region[] softKept = Operators.SelectSoft(RegionsOf(filled[0]), ImageOf(filled[1]), Num(filled[3]));
                Set(filled[2], softKept);
                Show(softKept);
                return;
            }
            case "edge_ring":
            {
                string[] filled = FillGauge(args, 3, 4, 1, "'inner'");
                Region[] ring = Operators.EdgeRing(RegionsOf(filled[0]), ImageOf(filled[1]), Word(filled[3]));
                Set(filled[2], ring);
                Show(ring);
                return;
            }
            case "strongest_edge":
            {
                Need(args, 3);
                Region[] best = Operators.StrongestEdge(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], best);
                Show(best);
                return;
            }
            case "edge_min":
            {
                Need(args, 3);
                Set(args[2], Operators.EdgeMin(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "edge_floor":
            {
                Need(args, 3);
                Set(args[2], Operators.EdgeFloor(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "edge_min_point":
            {
                Need(args, 4);
                var point = Operators.EdgeMinPoint(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], point.Row);
                Set(args[3], point.Column);
                return;
            }
            case "edge_min_side":
            {
                Need(args, 3);
                Set(args[2], Operators.EdgeMinSide(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "weak_count":
            {
                string[] filled = FillGauge(args, 3, 4, 1, "30");
                Set(filled[3], Operators.WeakCount(RegionsOf(filled[0]), ImageOf(filled[1]), Num(filled[2])));
                return;
            }
            case "weak_edge":
            {
                string[] filled = FillGauge(args, 3, 4, 1, "30");
                Region[] weak = Operators.WeakEdge(RegionsOf(filled[0]), ImageOf(filled[1]), Num(filled[3]));
                Set(filled[2], weak);
                Show(weak);
                return;
            }
            case "select_closed":
            {
                string[] filled = FillGauge(args, 3, 4, 1, "10");
                Region[] closed = Operators.SelectClosed(RegionsOf(filled[0]), ImageOf(filled[1]), Num(filled[3]));
                Set(filled[2], closed);
                Show(closed);
                return;
            }
            case "select_broken":
            {
                string[] filled = FillGauge(args, 3, 4, 1, "30");
                Region[] broken = Operators.SelectBroken(RegionsOf(filled[0]), ImageOf(filled[1]), Num(filled[3]));
                Set(filled[2], broken);
                Show(broken);
                return;
            }
            case "band_count":
            {
                Need(args, 5);
                Set(args[4], Operators.BandCount(RegionsOf(args[0]), ImageOf(args[1]), Num(args[2]), Num(args[3])));
                return;
            }
            case "band_ratio":
            {
                Need(args, 5);
                Set(args[4], Operators.BandRatio(RegionsOf(args[0]), ImageOf(args[1]), Num(args[2]), Num(args[3])));
                return;
            }
            case "band_region":
            {
                Need(args, 5);
                Region[] band = Operators.BandRegion(RegionsOf(args[0]), ImageOf(args[1]), Num(args[3]), Num(args[4]));
                Set(args[2], band);
                Show(band);
                return;
            }
            case "select_band":
            {
                string[] filled = FillGauge(args, 5, 6, 1, "0.5");
                Region[] bandKept = Operators.SelectBand(RegionsOf(filled[0]), ImageOf(filled[1]), Num(filled[3]), Num(filled[4]), Num(filled[5]));
                Set(filled[2], bandKept);
                Show(bandKept);
                return;
            }
            case "bright_point":
            {
                Need(args, 5);
                var bright = Operators.BrightPoint(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], bright.Row);
                Set(args[3], bright.Column);
                Set(args[4], bright.Gray);
                return;
            }
            case "dark_point":
            {
                Need(args, 5);
                var dark = Operators.DarkPoint(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], dark.Row);
                Set(args[3], dark.Column);
                Set(args[4], dark.Gray);
                return;
            }
            case "peak_region":
            {
                Need(args, 3);
                Region[] peak = Operators.PeakRegion(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], peak);
                Show(peak);
                return;
            }
            case "select_uniform":
            {
                string[] filled = FillGauge(args, 3, 4, 1, "0");
                Region[] uniform = Operators.SelectUniform(RegionsOf(filled[0]), ImageOf(filled[1]), Num(filled[3]));
                Set(filled[2], uniform);
                Show(uniform);
                return;
            }
            case "gray_mode":
            {
                Need(args, 3);
                Set(args[2], Operators.GrayMode(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "mode_count":
            {
                Need(args, 3);
                Set(args[2], Operators.ModeCount(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "mode_ratio":
            {
                Need(args, 3);
                Set(args[2], Operators.ModeRatio(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "second_mode":
            {
                Need(args, 4);
                var second = Operators.SecondMode(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], second.Gray);
                Set(args[3], second.Count);
                return;
            }
            case "mode_gap":
            {
                Need(args, 3);
                Set(args[2], Operators.ModeGap(RegionsOf(args[0]), ImageOf(args[1])));
                return;
            }
            case "mode_region":
            {
                Need(args, 3);
                Region[] main = Operators.ModeRegion(RegionsOf(args[0]), ImageOf(args[1]));
                Set(args[2], main);
                Show(main);
                return;
            }
            case "select_mode":
            {
                Need(args, 5);
                Region[] modeKept = Operators.SelectMode(RegionsOf(args[0]), ImageOf(args[1]), Num(args[3]), Num(args[4]));
                Set(args[2], modeKept);
                Show(modeKept);
                return;
            }
            case "select_mixed":
            {
                string[] filled = FillGauge(args, 3, 4, 1, "1");
                Region[] mixed = Operators.SelectMixed(RegionsOf(filled[0]), ImageOf(filled[1]), Num(filled[3]));
                Set(filled[2], mixed);
                Show(mixed);
                return;
            }
            case "major_phi":
            {
                Need(args, 2);
                Set(args[1], Operators.MajorPhi(RegionsOf(args[0])));
                return;
            }
            case "major_length":
            {
                Need(args, 2);
                Set(args[1], Operators.MajorLength(RegionsOf(args[0])));
                return;
            }
            case "minor_length":
            {
                Need(args, 2);
                Set(args[1], Operators.MinorLength(RegionsOf(args[0])));
                return;
            }
            case "major_ratio":
            {
                Need(args, 2);
                Set(args[1], Operators.MajorRatio(RegionsOf(args[0])));
                return;
            }
            case "axis_ends":
            {
                Need(args, 5);
                var ends = Operators.AxisEnds(RegionsOf(args[0]));
                Set(args[1], ends.Row1);
                Set(args[2], ends.Column1);
                Set(args[3], ends.Row2);
                Set(args[4], ends.Column2);
                return;
            }
            case "axis_region":
            {
                Need(args, 2);
                Region[] axis = Operators.AxisRegion(RegionsOf(args[0]));
                Set(args[1], axis);
                Show(axis);
                return;
            }
            case "select_axis":
            {
                string[] filled = FillGauge(args, 2, 4, 1, "'horizontal'", "15");
                Region[] axisKept = Operators.SelectAxis(RegionsOf(filled[0]), Word(filled[2]), Num(filled[3]));
                Set(filled[1], axisKept);
                Show(axisKept);
                return;
            }
            case "select_long":
            {
                string[] filled = FillGauge(args, 2, 3, 1, "2");
                Region[] longKept = Operators.SelectLong(RegionsOf(filled[0]), Num(filled[2]));
                Set(filled[1], longKept);
                Show(longKept);
                return;
            }
            case "moments_region_central":
            {
                Need(args, 4);
                var central = Operators.MomentsRegionCentral(RegionsOf(args[0]));
                Set(args[1], central.Mu20);
                Set(args[2], central.Mu02);
                Set(args[3], central.Mu11);
                return;
            }
            case "moments_region_2nd_invar":
            {
                Need(args, 3);
                var invar = Operators.MomentsRegion2ndInvar(RegionsOf(args[0]));
                Set(args[1], invar.I1);
                Set(args[2], invar.I2);
                return;
            }
            case "sobel_amp":
            {
                Need(args, 4);
                ImageBuffer amplitude = Operators.SobelAmp(ImageOf(args[0]), Word(args[2]), Num(args[3]));
                Set(args[1], amplitude);
                Image = amplitude;
                return;
            }
            case "gen_contour_region_xld":
            {
                if (args.Length != 2 && args.Length != 3)
                    throw new InvalidOperationException("參數個數不對");
                string contourMode = args.Length == 3 ? Word(args[2]) : "border";
                EdgePoint[][] regionContours = Operators.GenContourRegionXld(RegionsOf(args[0]), contourMode);
                Set(args[1], regionContours);
                ShowEdges(regionContours);
                return;
            }
            case "gen_contour_polygon_xld":
            {
                Need(args, 3);
                EdgePoint[][] polygonContour = Operators.GenContourPolygonXld(NumList(args[1]), NumList(args[2]));
                Set(args[0], polygonContour);
                ShowEdges(polygonContour);
                return;
            }
            case "get_contour_xld":
            {
                Need(args, 3);
                var contourPoints = Operators.GetContourXld(ContoursOf(args[0]));
                Set(args[1], contourPoints.Row);
                Set(args[2], contourPoints.Col);
                return;
            }
            case "fit_line_contour_xld":
            {
                Need(args, 6);
                ContourLineFit lineFit = Operators.FitLineContourXld(ContoursOf(args[0]));
                Set(args[1], lineFit.Lines);
                Set(args[2], lineFit.RowBegin);
                Set(args[3], lineFit.ColBegin);
                Set(args[4], lineFit.RowEnd);
                Set(args[5], lineFit.ColEnd);
                ShowEdges(lineFit.Lines);
                return;
            }
            case "fit_circle_contour_xld":
            {
                Need(args, 5);
                ContourCircleFit circleFit = Operators.FitCircleContourXld(ContoursOf(args[0]));
                Set(args[1], circleFit.Circles);
                Set(args[2], circleFit.Row);
                Set(args[3], circleFit.Column);
                Set(args[4], circleFit.Radius);
                ShowEdges(circleFit.Circles);
                return;
            }
            case "fit_ellipse_contour_xld":
            {
                Need(args, 7);
                ContourEllipseFit ellipseFit = Operators.FitEllipseContourXld(ContoursOf(args[0]));
                Set(args[1], ellipseFit.Ellipses);
                Set(args[2], ellipseFit.Row);
                Set(args[3], ellipseFit.Column);
                Set(args[4], ellipseFit.Phi);
                Set(args[5], ellipseFit.Radius1);
                Set(args[6], ellipseFit.Radius2);
                ShowEdges(ellipseFit.Ellipses);
                return;
            }
            case "fit_rectangle2_contour_xld":
            {
                Need(args, 7);
                ContourRectangleFit rectangleFit = Operators.FitRectangle2ContourXld(ContoursOf(args[0]));
                Set(args[1], rectangleFit.Rectangles);
                Set(args[2], rectangleFit.Row);
                Set(args[3], rectangleFit.Column);
                Set(args[4], rectangleFit.Phi);
                Set(args[5], rectangleFit.Length1);
                Set(args[6], rectangleFit.Length2);
                ShowEdges(rectangleFit.Rectangles);
                return;
            }
            case "union_adjacent_contours_xld":
            {
                if (args.Length < 2 || args.Length > 4)
                    throw new InvalidOperationException("參數個數不對");
                double adjacentDist = args.Length > 2 ? Num(args[2]) : 10;
                double adjacentAngle = args.Length > 3 ? Num(args[3]) : 0.5;
                EdgePoint[][] adjacent = Operators.UnionAdjacentContoursXld(ContoursOf(args[0]), adjacentDist, adjacentAngle);
                Set(args[1], adjacent);
                ShowEdges(adjacent);
                return;
            }
            case "union_collinear_contours_xld":
            {
                if (args.Length < 2 || args.Length > 4)
                    throw new InvalidOperationException("參數個數不對");
                double collinearDist = args.Length > 2 ? Num(args[2]) : 30;
                double collinearAngle = args.Length > 3 ? Num(args[3]) : 0.26;
                EdgePoint[][] collinear = Operators.UnionCollinearContoursXld(ContoursOf(args[0]), collinearDist, collinearAngle);
                Set(args[1], collinear);
                ShowEdges(collinear);
                return;
            }
            case "segment_contours_xld":
            {
                Need(args, 4);
                EdgePoint[][] split = Operators.SegmentContoursXld(ContoursOf(args[0]), Word(args[2]), Num(args[3]));
                Set(args[1], split);
                ShowEdges(split);
                return;
            }
            case "select_contours_xld":
            {
                Need(args, 5);
                EdgePoint[][] selected = Operators.SelectContoursXld(ContoursOf(args[0]), Word(args[2]), Num(args[3]), Num(args[4]));
                Set(args[1], selected);
                ShowEdges(selected);
                return;
            }
            case "smooth_contours_xld":
            {
                Need(args, 3);
                EdgePoint[][] smoothed = Operators.SmoothContoursXld(ContoursOf(args[0]), Num(args[2]));
                Set(args[1], smoothed);
                ShowEdges(smoothed);
                return;
            }
            case "close_contours_xld":
            {
                Need(args, 2);
                EdgePoint[][] closedContours = Operators.CloseContoursXld(ContoursOf(args[0]));
                Set(args[1], closedContours);
                ShowEdges(closedContours);
                return;
            }
            case "sort_contours_xld":
            {
                Need(args, 5);
                EdgePoint[][] sortedContours = Operators.SortContoursXld(ContoursOf(args[0]), Word(args[2]), Word(args[3]), Word(args[4]));
                Set(args[1], sortedContours);
                ShowEdges(sortedContours);
                return;
            }
            case "gen_region_contour_xld":
            {
                Need(args, 3);
                Region[] contourRegions = Operators.GenRegionContourXld(ContoursOf(args[0]), Word(args[2]));
                Set(args[1], contourRegions);
                Show(contourRegions);
                return;
            }
            case "length_xld":
            {
                Need(args, 2);
                Set(args[1], Operators.LengthXld(ContoursOf(args[0])));
                return;
            }
            case "area_center_xld":
            {
                Need(args, 4);
                ContourAreaCenter contourCenter = Operators.AreaCenterXld(ContoursOf(args[0]));
                Set(args[1], contourCenter.Area);
                Set(args[2], contourCenter.Row);
                Set(args[3], contourCenter.Column);
                return;
            }
            case "gen_cross_contour_xld":
            {
                Need(args, 5);
                EdgePoint[][] crosses = Operators.GenCrossContourXld(NumList(args[1]), NumList(args[2]), Num(args[3]), Num(args[4]));
                Set(args[0], crosses);
                ShowEdges(crosses);
                return;
            }
            case "sobel_dir":
            {
                Need(args, 5);
                SobelDirResult sobelDir = Operators.SobelDir(ImageOf(args[0]), Word(args[3]), Num(args[4]));
                Set(args[1], sobelDir.Amplitude);
                Set(args[2], sobelDir.Direction);
                Image = sobelDir.Amplitude;
                return;
            }
            case "edges_image":
            {
                Need(args, 8);
                SobelDirResult edges = Operators.EdgesImage(ImageOf(args[0]), Word(args[3]), Num(args[4]), Word(args[5]), Num(args[6]), Num(args[7]));
                Set(args[1], edges.Amplitude);
                Set(args[2], edges.Direction);
                Image = edges.Amplitude;
                return;
            }
            case "close_edges":
            {
                Need(args, 4);
                Region closedEdges = Operators.CloseEdges(RegionsOf(args[0]), ImageOf(args[1]), Num(args[3]));
                Set(args[2], closedEdges);
                Show(closedEdges);
                return;
            }
            case "get_region_convex":
            {
                Need(args, 2);
                EdgePoint[][] convex = Operators.GetRegionConvex(RegionsOf(args[0]));
                Set(args[1], convex);
                ShowEdges(convex);
                return;
            }
            case "clip_contours_xld":
            {
                Need(args, 6);
                EdgePoint[][] clipped = Operators.ClipContoursXld(ContoursOf(args[0]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]));
                Set(args[1], clipped);
                ShowEdges(clipped);
                return;
            }
            case "gen_polygons_xld":
            {
                Need(args, 4);
                EdgePoint[][] polygons = Operators.GenPolygonsXld(ContoursOf(args[0]), Word(args[2]), Num(args[3]));
                Set(args[1], polygons);
                ShowEdges(polygons);
                return;
            }
            case "affine_trans_contour_xld":
            {
                Need(args, 3);
                EdgePoint[][] movedContours = Operators.AffineTransContourXld(ContoursOf(args[0]), NumList(args[2]));
                Set(args[1], movedContours);
                ShowEdges(movedContours);
                return;
            }
            case "gen_circle_contour_xld":
            {
                Need(args, 7);
                EdgePoint[][] circle = Operators.GenCircleContourXld(Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Word(args[6]), args.Length > 7 ? Num(args[7]) : 1);
                Set(args[0], circle);
                ShowEdges(circle);
                return;
            }
            case "gen_ellipse_contour_xld":
            {
                Need(args, 9);
                EdgePoint[][] ellipse = Operators.GenEllipseContourXld(Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]), Num(args[6]), Num(args[7]), Word(args[8]), args.Length > 9 ? Num(args[9]) : 1);
                Set(args[0], ellipse);
                ShowEdges(ellipse);
                return;
            }
            case "gen_rectangle2_contour_xld":
            {
                Need(args, 6);
                EdgePoint[][] rectangle = Operators.GenRectangle2ContourXld(Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), Num(args[5]));
                Set(args[0], rectangle);
                ShowEdges(rectangle);
                return;
            }
            case "gen_parallel_contour_xld":
            {
                Need(args, 4);
                EdgePoint[][] parallel = Operators.GenParallelContourXld(ContoursOf(args[0]), Word(args[2]), Num(args[3]));
                Set(args[1], parallel);
                ShowEdges(parallel);
                return;
            }
            case "smallest_rectangle1_xld":
            {
                Need(args, 5);
                ContourBox[] boxes = Operators.SmallestRectangle1Xld(ContoursOf(args[0]));
                Set(args[1], boxes.Select(item => item.Row1).ToArray());
                Set(args[2], boxes.Select(item => item.Column1).ToArray());
                Set(args[3], boxes.Select(item => item.Row2).ToArray());
                Set(args[4], boxes.Select(item => item.Column2).ToArray());
                return;
            }
            case "smallest_circle_xld":
            {
                Need(args, 4);
                EnclosingCircle[] circles = Operators.SmallestCircleXld(ContoursOf(args[0]));
                Set(args[1], circles.Select(item => item.Row).ToArray());
                Set(args[2], circles.Select(item => item.Column).ToArray());
                Set(args[3], circles.Select(item => item.Radius).ToArray());
                return;
            }
            case "gen_arrow_contour_xld":
            {
                Need(args, 7);
                EdgePoint[][] arrow = Operators.GenArrowContourXld(Num(args[1]), Num(args[2]), Num(args[3]), Num(args[4]), args.Length > 5 ? Num(args[5]) : 8, args.Length > 6 ? Num(args[6]) : 4);
                Set(args[0], arrow);
                ShowEdges(arrow);
                return;
            }
            case "distance_cc":
            {
                Need(args, 5);
                ContourDistance gap = Operators.DistanceCc(ContoursOf(args[0]), ContoursOf(args[1]), Word(args[2]));
                Set(args[3], gap.Min);
                Set(args[4], gap.Max);
                return;
            }
            case "paint_xld":
            {
                Need(args, 4);
                double[] gray = args.Length > 3 ? NumList(args[3]) : new[] { 255.0 };
                ImageBuffer painted = Operators.PaintXld(ContoursOf(args[0]), ImageOf(args[1]), gray);
                Set(args[2], painted);
                Image = painted;
                return;
            }
            case "projective_trans_contour_xld":
            {
                Need(args, 3);
                EdgePoint[][] projected = Operators.ProjectiveTransContourXld(ContoursOf(args[0]), NumList(args[2]));
                Set(args[1], projected);
                ShowEdges(projected);
                return;
            }
            case "gen_contours_skeleton_xld":
            {
                Need(args, 2);
                EdgePoint[][] skeletonContours = Get(args[0]) is Region[] many
                    ? Operators.GenContoursSkeletonXld(many)
                    : Operators.GenContoursSkeletonXld(RegionOf(args[0]));
                Set(args[1], skeletonContours);
                ShowEdges(skeletonContours);
                return;
            }
            case "lines_gauss":
            {
                Need(args, 6);
                EdgePoint[][] lines = Operators.LinesGauss(ImageOf(args[0]), Num(args[2]), Num(args[3]), Num(args[4]), Word(args[5]));
                Set(args[1], lines);
                ShowEdges(lines);
                return;
            }
            case "ridge_response":
            {
                Need(args, 4);
                ImageBuffer response = Operators.RidgeResponse(ImageOf(args[0]), args.Length > 2 ? Num(args[2]) : 1, args.Length > 3 ? Word(args[3]) : "dark");
                Set(args[1], response);
                Image = response;
                return;
            }
            case "ridge_region":
            {
                Need(args, 4);
                Region[] ridges = Operators.RidgeRegion(ImageOf(args[0]), args.Length > 2 ? Num(args[2]) : 1, args.Length > 3 ? Num(args[3]) : 8, args.Length > 4 ? Word(args[4]) : "dark");
                Set(args[1], ridges);
                Show(ridges);
                return;
            }
            case "ridge_stats":
            {
                Need(args, 9);
                ContourLineFacts ridgeFacts = Operators.RidgeStats(ImageOf(args[0]), args.Length > 1 ? Num(args[1]) : 1, args.Length > 2 ? Num(args[2]) : 8, args.Length > 3 ? Word(args[3]) : "dark");
                Set(args[4], ridgeFacts.Count);
                Set(args[5], ridgeFacts.Length);
                Set(args[6], ridgeFacts.Phi);
                Set(args[7], ridgeFacts.Row);
                Set(args[8], ridgeFacts.Column);
                return;
            }
            case "edges_zernike":
            {
                Need(args, 7);
                ZernikeEdges zernike = Operators.EdgesZernike(ImageOf(args[0]), args.Length > 2 ? (int)Math.Round(Num(args[2])) : 7, args.Length > 3 ? Num(args[3]) : 30);
                Set(args[1], zernike.Contours);
                Set(args[4], zernike.Rows);
                Set(args[5], zernike.Columns);
                ShowEdges(zernike.Contours);
                return;
            }
            case "edge_response":
            {
                Need(args, 3);
                ImageBuffer edgeResponse = Operators.EdgeResponse(ImageOf(args[0]), args.Length > 2 ? Num(args[2]) : 1);
                Set(args[1], edgeResponse);
                Image = edgeResponse;
                return;
            }
            case "edge_region":
            {
                Need(args, 4);
                Region[] edgeRegions = Operators.EdgeRegion(ImageOf(args[0]), args.Length > 2 ? Num(args[2]) : 1, args.Length > 3 ? Num(args[3]) : 20);
                Set(args[1], edgeRegions);
                Show(edgeRegions);
                return;
            }
            case "edge_stats":
            {
                Need(args, 8);
                ContourLineFacts edgeFacts = Operators.EdgeStats(ImageOf(args[0]), args.Length > 1 ? Num(args[1]) : 1, args.Length > 2 ? Num(args[2]) : 20);
                Set(args[3], edgeFacts.Count);
                Set(args[4], edgeFacts.Length);
                Set(args[5], edgeFacts.Phi);
                Set(args[6], edgeFacts.Row);
                Set(args[7], edgeFacts.Column);
                return;
            }
            case "smallest_rectangle2_xld":
            {
                Need(args, 6);
                ContourRectangle2[] rectangles = Operators.SmallestRectangle2Xld(ContoursOf(args[0]));
                Set(args[1], rectangles.Select(item => item.Row).ToArray());
                Set(args[2], rectangles.Select(item => item.Column).ToArray());
                Set(args[3], rectangles.Select(item => item.Phi).ToArray());
                Set(args[4], rectangles.Select(item => item.Length1).ToArray());
                Set(args[5], rectangles.Select(item => item.Length2).ToArray());
                return;
            }
            case "regress_contours_xld":
            {
                Need(args, 4);
                EdgePoint[][] fitted = Operators.RegressContoursXld(ContoursOf(args[0]), args.Length > 2 ? Word(args[2]) : "no", args.Length > 3 ? (int)Math.Round(Num(args[3])) : 0);
                Set(args[1], fitted);
                ShowEdges(fitted);
                return;
            }
            case "orientation_xld":
            {
                Need(args, 2);
                Set(args[1], Operators.OrientationXld(ContoursOf(args[0])));
                return;
            }
            case "elliptic_axis_xld":
            {
                Need(args, 4);
                ContourEllipseAxis[] axes = Operators.EllipticAxisXld(ContoursOf(args[0]));
                Set(args[1], axes.Select(item => item.Ra).ToArray());
                Set(args[2], axes.Select(item => item.Rb).ToArray());
                Set(args[3], axes.Select(item => item.Phi).ToArray());
                return;
            }
            case "gen_contour_polygon_rounded_xld":
            {
                Need(args, 5);
                EdgePoint[][] rounded = Operators.GenContourPolygonRoundedXld(NumList(args[1]), NumList(args[2]), Num(args[3]), args.Length > 4 ? Num(args[4]) : 1);
                Set(args[0], rounded);
                ShowEdges(rounded);
                return;
            }
            default:
                throw new InvalidOperationException("還沒接上這個算子：" + name);
        }
    }

    void Show(Region region) => Shapes = Operators.Overlays(region);

    void Show(Region[] regions) => Shapes = Operators.Overlays(regions);

    void ShowEdges(EdgePoint[][] edges)
    {
        var overlays = new List<Overlay>();
        foreach (EdgePoint[] chain in edges)
        {
            if (chain.Length < 2)
                continue;
            overlays.Add(Overlay.Polyline(chain.Select(point => point.Row).ToArray(), chain.Select(point => point.Column).ToArray(), 0xFF00E05A));
        }
        Shapes = overlays.ToArray();
    }

    object Get(string token)
    {
        string name = Ident(token);
        if (!Vars.TryGetValue(name, out object? value))
            throw new InvalidOperationException("還沒有變數 " + name);
        return value;
    }

    object Eval(string text)
    {
        if (IsName(text))
            return Get(text);
        var indexed = System.Text.RegularExpressions.Regex.Match(text, @"^([A-Za-z_]\w*)\[(.+)\]$");
        if (indexed.Success)
        {
            string indexedName = indexed.Groups[1].Value;
            object value = Get(indexedName);
            int pos = (int)Math.Round(Num(indexed.Groups[2].Value.Trim()), MidpointRounding.ToEven);
            int origin = indexedName.StartsWith("hv_", StringComparison.OrdinalIgnoreCase) ? 0 : 1;
            int slot = origin == 0 ? pos : pos - 1;
            if (value is double[] many)
            {
                if (slot < 0 || slot >= many.Length)
                    throw new InvalidOperationException("索引 " + pos + " 超出範圍");
                return many[slot];
            }
            if (value is double single)
            {
                if (slot != 0)
                    throw new InvalidOperationException("索引 " + pos + " 超出範圍");
                return single;
            }
            if (value is string[] words)
            {
                if (slot < 0 || slot >= words.Length)
                    throw new InvalidOperationException("索引 " + pos + " 超出範圍");
                return words[slot];
            }
            if (value is string word)
            {
                if (slot != 0)
                    throw new InvalidOperationException("索引 " + pos + " 超出範圍");
                return word;
            }
            throw new InvalidOperationException(indexed.Groups[1].Value + " 必須是數字");
        }
        if (text.Length >= 2 && text[0] is '\'' or '"')
            return Unquote(text);
        if (double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double number))
            return number;
        throw new InvalidOperationException("看不懂這個算式：" + text);
    }

    void Set(string token, object value)
    {
        string name = Ident(token);
        Vars[name] = value;
    }

    string Ident(string token)
    {
        string name = token.Trim();
        if (!IsName(name))
            throw new InvalidOperationException(name + " 必須是變數名稱");
        return name;
    }

    static bool IsName(string text) => System.Text.RegularExpressions.Regex.IsMatch(text, @"^[A-Za-z_]\w*$");

    ImageBuffer ImageOf(string token)
    {
        if (Eval(token) is ImageBuffer image)
            return image;
        throw new InvalidOperationException(token + " 必須是影像");
    }

    MeasureObject MeasureOf(string token)
    {
        if (Eval(token) is MeasureObject handle)
            return handle;
        throw new InvalidOperationException(token + " 必須是 gen_measure_rectangle2 或 gen_measure_arc 建立的量測");
    }

    Funct1D FunctOf(string token)
    {
        if (Eval(token) is Funct1D handle)
            return handle;
        throw new InvalidOperationException(token + " 必須是 create_funct_1d_pairs 建立的函數");
    }

    bool FunctQueryIsScalar(string token)
    {
        string text = token.Trim();
        if (text.Length >= 2 && text[0] == '[')
            return false;
        return Eval(token) is double;
    }

    MetrologyModel MetrologyOf(string token)
    {
        if (Eval(token) is MetrologyModel handle)
            return handle;
        throw new InvalidOperationException(token + " 必須是 create_metrology_model 建立的計量模型");
    }

    string MetroIndex(string token)
    {
        object value = Eval(token);
        if (value is string text)
            return text;
        if (value is double number)
            return number.ToString(CultureInfo.InvariantCulture);
        if (value is double[] many && many.Length == 1)
            return many[0].ToString(CultureInfo.InvariantCulture);
        throw new InvalidOperationException(token + " 要是 all 或從 0 開始的整數");
    }

    ComplexBuffer ComplexOf(string token)
    {
        if (Eval(token) is ComplexBuffer spectrum)
            return spectrum;
        throw new InvalidOperationException(token + " 必須是複數影像");
    }

    Region RegionOf(string token)
    {
        object value = Eval(token);
        if (value is Region region)
            return region;
        if (value is Region[] regions)
            return Operators.Union(regions);
        throw new InvalidOperationException(token + " 必須是區域");
    }

    bool IsScalarNumber(string token)
    {
        string text = token.Trim();
        if (text.Length >= 2 && text[0] == '[')
            return false;
        return Eval(token) is double;
    }

    double[] NumList(string token)
    {
        string text = token.Trim();
        if (text.Length >= 2 && text[0] == '[' && text[^1] == ']')
        {
            string body = text[1..^1].Trim();
            if (body.Length == 0)
                return Array.Empty<double>();
            return OperatorCall.SplitCall(body).Select(Num).ToArray();
        }
        object value = Eval(token);
        if (value is double number)
            return new[] { number };
        if (value is double[] many)
            return many;
        throw new InvalidOperationException(token + " 必須是數字");
    }

    static string[] FillGauge(string[] args, int minimum, int maximum, int outputs, params string[] defaults)
    {
        if (args.Length < minimum || args.Length > maximum)
            throw new InvalidOperationException("參數個數不對");
        if (args.Length == maximum)
            return args;
        int missing = maximum - args.Length;
        if (missing > defaults.Length)
            throw new InvalidOperationException("參數個數不對");
        var filled = new string[maximum];
        int head = args.Length - outputs;
        Array.Copy(args, filled, head);
        for (int i = 0; i < missing; i++)
            filled[head + i] = defaults[defaults.Length - missing + i];
        Array.Copy(args, head, filled, head + missing, outputs);
        return filled;
    }

    double Num(string token)
    {
        object value = Eval(token);
        if (value is double number)
            return number;
        if (value is double[] many && many.Length == 1)
            return many[0];
        throw new InvalidOperationException(token + " 必須是數字");
    }

    int IntOf(string token) => (int)Math.Round(Num(token));

    double[] LutOf(string token)
    {
        if (Eval(token) is double[] table)
            return table;
        throw new InvalidOperationException("Lut 要 256 個數，對應灰階 0 到 255");
    }

    IReadOnlyList<Region> RegionsOf(string token)
    {
        object value = Eval(token);
        if (value is Region region)
            return new[] { region };
        if (value is Region[] many)
            return many;
        throw new InvalidOperationException(token + " 必須是區域");
    }

    EdgePoint[][] ContoursOf(string token)
    {
        object value = Eval(token);
        if (value is EdgePoint[][] many)
            return many;
        if (value is EdgePoint[] one)
            return new[] { one };
        throw new InvalidOperationException(token + " 必須是輪廓");
    }

    ImageBuffer ConvolOf(string[] args)
    {
        string kernel = args[2].Trim();
        int width = args.Length > 3 ? IntOf(args[3]) : 0;
        string margin = args.Length > 4 ? Word(args[4]) : "continued";
        if (kernel.Length >= 2 && (kernel[0] == '\'' || kernel[0] == '"'))
            return Operators.ConvolImage(ImageOf(args[0]), Word(kernel), null, width, margin);
        if (IsName(kernel) && Vars.TryGetValue(kernel, out object? value) && value is double[] weights)
            return Operators.ConvolImage(ImageOf(args[0]), null, weights, width, margin);
        return Operators.ConvolImage(ImageOf(args[0]), Word(kernel), null, width, margin);
    }

    string Word(string token)
    {
        string text = token.Trim();
        if (text.Length >= 2 && (text[0] == '\'' || text[0] == '"'))
            return Unquote(text);
        if (IsName(text) && Vars.TryGetValue(text, out object? value) && value is string named)
            return named;
        return text;
    }

    string[] WordList(string token)
    {
        string text = token.Trim();
        if (text.Length >= 2 && text[0] == '[' && text[^1] == ']')
        {
            string body = text[1..^1].Trim();
            if (body.Length == 0)
                return Array.Empty<string>();
            return OperatorCall.SplitCall(body).Select(Word).ToArray();
        }
        object value = Eval(token);
        if (value is string word)
            return new[] { word };
        if (value is string[] many)
            return many;
        return new[] { Word(token) };
    }

    bool EncodeFlag(string token)
    {
        string text = Word(token).Trim().ToLowerInvariant();
        if (text == "true")
            return true;
        if (text == "false")
            return false;
        throw new InvalidOperationException("Encode 只能是 true 或 false");
    }

    string ColorName(string token)
    {
        string text = token.Trim();
        if (IsName(text))
        {
            object value = Get(text);
            if (value is string named)
                return named;
            throw new InvalidOperationException(token + " 必須是色彩空間名稱");
        }
        return Unquote(text);
    }

    static string Unquote(string token)
    {
        string text = token.Trim();
        if (text.Length >= 2 && ((text[0] == '\'' && text[^1] == '\'') || (text[0] == '"' && text[^1] == '"')))
            return text[1..^1];
        return text;
    }

    static void Need(string[] args, int count)
    {
        if (args.Length < count)
            throw new InvalidOperationException("參數不夠");
    }

    void Note(int line, double ms)
    {
        Times.TryGetValue(line, out var slot);
        Times[line] = (slot.Ms + ms, slot.Count + 1);
    }

    public static string Resolve(string path, string? projectFolder = null, string? repoRoot = null)
    {
        string text = path.Trim().Replace('\\', '/');
        if (text.Length == 0)
            return path;
        string native = text.Replace('/', Path.DirectorySeparatorChar);
        if (Path.IsPathRooted(native) && File.Exists(native))
            return native;
        if (!string.IsNullOrEmpty(projectFolder) && !Path.IsPathRooted(native))
        {
            string folder = Path.GetFullPath(projectFolder);
            string inside = Path.GetFullPath(Path.Combine(folder, native));
            if (IsInside(folder, inside) && File.Exists(inside))
                return inside;
        }
        string? repo = repoRoot ?? ProjectStore.FindRepoRoot();
        if (repo != null)
        {
            foreach (string candidate in new[]
            {
                Path.Combine(repo, native),
                Path.Combine(repo, "samples", native),
                Path.Combine(repo, "workspace", native),
            })
            {
                if (File.Exists(candidate))
                    return candidate;
            }
        }
        return path;
    }

    static bool IsInside(string folder, string candidate)
    {
        string root = Path.GetFullPath(folder).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
        string full = Path.GetFullPath(candidate);
        return full.StartsWith(root, StringComparison.OrdinalIgnoreCase);
    }
}

enum Halt { None, Yield, Breakpoint, Done, Error, Stopped }
