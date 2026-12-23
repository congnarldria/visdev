namespace Vizion;

/// <summary>讀進來的影像。灰階一通道，彩色是 BGR，和 OpenCV 相同。加上通道後可以是 2 或 4 通道。像素在建構時複製。</summary>
public sealed class ImageBuffer
{
    public int Width { get; }
    public int Height { get; }
    public int Channels { get; }
    public byte[] Pixels { get; }
    public PixelLayout Layout => Channels == 3 || Channels == 4 ? PixelLayout.Bgr : PixelLayout.Gray;

    /// <summary>沒有做過 reduce_domain 時是 null，表示整張都有效。</summary>
    public Region? Domain { get; }

    private ImageBuffer(int width, int height, int channels, byte[] pixels, Region? domain)
    {
        Width = width;
        Height = height;
        Channels = channels;
        Pixels = pixels;
        Domain = domain;
    }

    public static ImageBuffer Gray(int width, int height, byte[] pixels) => From(width, height, 1, pixels);

    public static ImageBuffer Bgr(int width, int height, byte[] pixels) => From(width, height, 3, pixels);

    public static ImageBuffer From(int width, int height, int channels, byte[] pixels)
    {
        if (pixels == null)
            throw new ArgumentNullException(nameof(pixels));
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), "寬高至少要 1");
        if (channels < 1 || channels > 4)
            throw new ArgumentOutOfRangeException(nameof(channels), "通道只能是 1 到 4");
        int need = checked(width * height * channels);
        if (pixels.Length < need)
            throw new ArgumentException("像素緩衝比寬高還短");
        var copy = new byte[need];
        Buffer.BlockCopy(pixels, 0, copy, 0, need);
        return new ImageBuffer(width, height, channels, copy, null);
    }

    internal static ImageBuffer Wrap(int width, int height, int channels, byte[] pixels, Region? domain = null) =>
        new(width, height, channels, pixels, domain);

    /// <summary>定義域外面的像素變成原來的三分之一，和圖形視窗相同。沒有定義域時就是原圖。2 通道只顯示第一平面，4 通道顯示前三個 BGR 平面。</summary>
    public byte[] ForDisplay()
    {
        byte[] source = Faded();
        if (Channels == 1 || Channels == 3)
            return source;
        int plane = Width * Height;
        if (Channels == 4)
        {
            var bgr = new byte[plane * 3];
            for (int i = 0; i < plane; i++)
            {
                bgr[i * 3] = source[i * 4];
                bgr[i * 3 + 1] = source[i * 4 + 1];
                bgr[i * 3 + 2] = source[i * 4 + 2];
            }
            return bgr;
        }
        var gray = new byte[plane];
        for (int i = 0; i < plane; i++)
            gray[i] = source[i * Channels];
        return gray;
    }

    byte[] Faded()
    {
        if (Domain == null)
            return Pixels;
        var faded = new byte[Pixels.Length];
        for (int i = 0; i < Pixels.Length; i++)
            faded[i] = (byte)(Pixels[i] / 3);
        for (int i = 0; i < Domain.Rows.Length; i++)
        {
            int length = Domain.Lengths[i] * Channels;
            int offset = (Domain.Rows[i] * Width + Domain.Columns[i]) * Channels;
            Buffer.BlockCopy(Pixels, offset, faded, offset, length);
        }
        return faded;
    }

    /// <summary>灰階影像回傳自己的緩衝。彩色先轉成和 threshold 相同的灰階。2 或 4 通道取第一平面。</summary>
    public byte[] GrayBytes()
    {
        if (Channels == 1)
            return Pixels;
        if (Channels != 3)
        {
            var plane = new byte[Width * Height];
            for (int i = 0; i < plane.Length; i++)
                plane[i] = Pixels[i * Channels];
            return plane;
        }
        var gray = new byte[Width * Height];
        if (NativeCore.TryBgrGray(Pixels, gray.Length, gray))
            return gray;
        for (int i = 0, p = 0; i < gray.Length; i++, p += 3)
            gray[i] = (byte)GrayConvert.Bgr(Pixels[p], Pixels[p + 1], Pixels[p + 2]);
        return gray;
    }
}
