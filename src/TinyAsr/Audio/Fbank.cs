using TinyAsr.Kernels;
namespace TinyAsr.Audio;

/// <summary>Kaldi log-mel filterbank matching tinyasr / sherpa-onnx Zipformer defaults.</summary>
public sealed class Fbank
{
    public const int Bins = 80;
    const int Len = 400;
    const int Shift = 160;
    const int Fft = 512;

    readonly float[] _window;
    readonly Mel[] _mel;
    readonly (float C, float S)[] _tw;

    struct Mel
    {
        public int First;
        public float[] W;
    }

    public Fbank()
    {
        _window = new float[Len];
        for (int i = 0; i < Len; i++)
        {
            _window[i] = (float)Math.Pow(0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / (Len - 1)), 0.85);
        }

        double lo = MelScale(20.0);
        double hi = MelScale(8000.0 - 400.0);
        double delta = (hi - lo) / (Bins + 1);
        _mel = new Mel[Bins];
        for (int b = 0; b < Bins; b++)
        {
            double l = lo + b * delta;
            double c = lo + (b + 1) * delta;
            double r = lo + (b + 2) * delta;
            int first = int.MaxValue;
            var w = new List<float>();
            for (int i = 0; i < Fft / 2; i++)
            {
                double m = MelScale(i * 16000.0 / Fft);
                if (m > l && m < r)
                {
                    if (first == int.MaxValue) first = i;
                    w.Add((float)(m <= c ? (m - l) / (c - l) : (r - m) / (r - c)));
                }
            }
            _mel[b] = new Mel { First = first, W = w.ToArray() };
        }

        _tw = new (float, float)[Fft / 2];
        for (int k = 0; k < Fft / 2; k++)
        {
            double a = -2.0 * Math.PI * k / Fft;
            _tw[k] = ((float)Math.Cos(a), (float)Math.Sin(a));
        }
    }

    static double MelScale(double f) => 1127.0 * Math.Log(1.0 + f / 700.0);

    public static int NumFrames(int n) => (n + Shift / 2) / Shift;

    public static int NumReady(int n) => n < 280 ? 0 : (n - 280) / Shift + 1;

    public float[] FramesAt(ReadOnlySpan<float> x, int off, int lo, int hi)
    {
        float[] output = BufPool.Rent((hi - lo) * Bins);
        for (int i = lo; i < hi; i++)
            Frame(x, off, i, output.AsSpan((i - lo) * Bins, Bins));
        return output;
    }

    public float[] Frames(ReadOnlySpan<float> x, int lo, int hi)
    {
        float[] outBuf = BufPool.Rent((hi - lo) * Bins);
        for (int i = lo; i < hi; i++)
        {
            Frame(x, 0, i, outBuf.AsSpan((i - lo) * Bins, Bins));
        }
        return outBuf;
    }

    public void Frame(ReadOnlySpan<float> x, int off, int i, Span<float> output)
    {
        long n = off + x.Length;
        long start = (long)i * Shift + Shift / 2 - Len / 2;
        Span<float> w = stackalloc float[Len];
        if (start >= off && start + Len <= off + x.Length)
        {
            int s0 = (int)(start - off);
            x.Slice(s0, Len).CopyTo(w);
        }
        else
        {
            for (int j = 0; j < Len; j++)
            {
                long s = start + j;
                while (s < 0 || s >= n)
                {
                    s = s < 0 ? -s - 1 : 2 * n - 1 - s;
                }
                w[j] = x[(int)(s - off)];
            }
        }

        float mean = 0;
        for (int j = 0; j < Len; j++) mean += w[j];
        mean /= Len;
        for (int j = 0; j < Len; j++) w[j] -= mean;
        for (int j = Len - 1; j >= 1; j--) w[j] -= 0.97f * w[j - 1];
        w[0] -= 0.97f * w[0];

        const int H = Fft / 2;
        Span<float> re = stackalloc float[H];
        Span<float> im = stackalloc float[H];
        re.Clear();
        im.Clear();
        for (int k = 0; k < Len / 2; k++)
        {
            re[k] = w[2 * k] * _window[2 * k];
            im[k] = w[2 * k + 1] * _window[2 * k + 1];
        }
        FftHalf(re, im);

        Span<float> pow = stackalloc float[H];
        float x0 = re[0] + im[0];
        pow[0] = x0 * x0;
        for (int k = 1; k < H / 2; k++)
        {
            int nk = H - k;
            float zr = re[k], zi = im[k], znr = re[nk], zni = im[nk];
            float er = 0.5f * (zr + znr), ei = 0.5f * (zi - zni);
            float or = 0.5f * (zi + zni), oi = 0.5f * (znr - zr);
            var (c, s) = _tw[k];
            float tr = or * c - oi * s, ti = or * s + oi * c;
            float ar = er + tr, ai = ei + ti;
            float br = er - tr, bi = ti - ei;
            pow[k] = ar * ar + ai * ai;
            pow[nk] = br * br + bi * bi;
        }
        int q = H / 2;
        pow[q] = re[q] * re[q] + im[q] * im[q];

        for (int b = 0; b < Bins; b++)
        {
            Mel m = _mel[b];
            float e = 0;
            for (int j = 0; j < m.W.Length; j++)
            {
                e += m.W[j] * pow[m.First + j];
            }
            output[b] = MathF.Log(MathF.Max(e, 1.1920929e-7f)); // Rust f32::EPSILON, not float.Epsilon
        }
    }

    void FftHalf(Span<float> re, Span<float> im)
    {
        const int H = Fft / 2;
        int j = 0;
        for (int i = 1; i < H; i++)
        {
            int bit = H >> 1;
            while ((j & bit) != 0)
            {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if (i < j)
            {
                (re[i], re[j]) = (re[j], re[i]);
                (im[i], im[j]) = (im[j], im[i]);
            }
        }
        for (int len = 2; len <= H; len <<= 1)
        {
            int step = Fft / len;
            for (int s = 0; s < H; s += len)
            {
                for (int k = 0; k < len / 2; k++)
                {
                    var (c, d) = _tw[k * step];
                    int a = s + k, b = s + k + len / 2;
                    float xr = re[b] * c - im[b] * d;
                    float xi = re[b] * d + im[b] * c;
                    re[b] = re[a] - xr;
                    im[b] = im[a] - xi;
                    re[a] += xr;
                    im[a] += xi;
                }
            }
        }
    }
}
