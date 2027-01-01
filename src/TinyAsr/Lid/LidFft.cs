using System.Runtime.CompilerServices;

namespace TinyAsr.Lid;

/// <summary>400-point real Hann-windowed FFT via 16×25 Cooley–Tukey (tinylid / Whisper).</summary>
sealed class LidFft
{
    public const int NFft = 400;
    public const int NBins = NFft / 2 + 1;

    readonly float[] _hann = new float[NFft];
    readonly (float C, float S)[] _tw16 = new (float, float)[8];
    readonly (float C, float S)[] _tw25 = new (float, float)[25];
    readonly (float C, float S)[] _tw400 = new (float, float)[NFft];
    static readonly int[] Bitrev16 = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];

    public LidFft()
    {
        for (int n = 0; n < NFft; n++)
            _hann[n] = (float)(0.5 - 0.5 * Math.Cos(2.0 * Math.PI * n / NFft));
        for (int k = 0; k < 8; k++)
        {
            double a = -2.0 * Math.PI * k / 16.0;
            _tw16[k] = ((float)Math.Cos(a), (float)Math.Sin(a));
        }
        for (int k = 0; k < 25; k++)
        {
            double a = -2.0 * Math.PI * k / 25.0;
            _tw25[k] = ((float)Math.Cos(a), (float)Math.Sin(a));
        }
        for (int k = 0; k < NFft; k++)
        {
            double a = -2.0 * Math.PI * k / NFft;
            _tw400[k] = ((float)Math.Cos(a), (float)Math.Sin(a));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Fft5(Span<float> r, Span<float> i)
    {
        const float C1 = 0.309017f, S1 = 0.9510565f, C2 = -0.809017f, S2 = 0.58778524f;
        float t1r = r[1] + r[4], t1i = i[1] + i[4];
        float t2r = r[2] + r[3], t2i = i[2] + i[3];
        float t3r = r[1] - r[4], t3i = i[1] - i[4];
        float t4r = r[2] - r[3], t4i = i[2] - i[3];
        float r0 = r[0], i0 = i[0];
        r[0] = r0 + t1r + t2r;
        i[0] = i0 + t1i + t2i;
        float m1r = r0 + C1 * t1r + C2 * t2r, m1i = i0 + C1 * t1i + C2 * t2i;
        float m2r = r0 + C2 * t1r + C1 * t2r, m2i = i0 + C2 * t1i + C1 * t2i;
        float s1r = S1 * t3i + S2 * t4i, s1i = -(S1 * t3r + S2 * t4r);
        float s2r = S2 * t3i - S1 * t4i, s2i = -(S2 * t3r - S1 * t4r);
        r[1] = m1r + s1r; i[1] = m1i + s1i;
        r[4] = m1r - s1r; i[4] = m1i - s1i;
        r[2] = m2r + s2r; i[2] = m2i + s2i;
        r[3] = m2r - s2r; i[3] = m2i - s2i;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Power(ReadOnlySpan<float> x, Span<float> output)
    {
        // Zero-allocation stack scratch: gr/gi (16 x 25 = 400 floats each) + tr/ti (5 x 5 = 25 floats each)
        Span<float> gr = stackalloc float[16 * 25];
        Span<float> gi = stackalloc float[16 * 25];
        Span<float> rr = stackalloc float[16];
        Span<float> ii = stackalloc float[16];
        float[] hann = _hann;
        var tw16 = _tw16;
        var tw25 = _tw25;
        var tw400 = _tw400;
        int[] bitrev = Bitrev16;

        for (int n2 = 0; n2 < 25; n2++)
        {
            ii.Clear();
            for (int n1 = 0; n1 < 16; n1++)
            {
                int idx = 25 * n1 + n2;
                rr[bitrev[n1]] = x[idx] * hann[idx];
            }
            for (int s = 0; s < 16; s += 2)
            {
                float a = rr[s], b = rr[s + 1];
                rr[s] = a + b; rr[s + 1] = a - b;
            }
            for (int len = 4; len <= 16; len <<= 1)
            {
                int half = len >> 1, step = 16 / len;
                for (int s = 0; s < 16; s += len)
                {
                    for (int k = 0; k < half; k++)
                    {
                        var (c, d) = tw16[k * step];
                        int a = s + k, b = s + k + half;
                        float xr = rr[b] * c - ii[b] * d;
                        float xi = rr[b] * d + ii[b] * c;
                        rr[b] = rr[a] - xr; ii[b] = ii[a] - xi;
                        rr[a] += xr; ii[a] += xi;
                    }
                }
            }
            for (int k1 = 0; k1 < 16; k1++)
            {
                var (c, d) = tw400[(k1 * n2) % NFft];
                int gIdx = k1 * 25 + n2;
                gr[gIdx] = rr[k1] * c - ii[k1] * d;
                gi[gIdx] = rr[k1] * d + ii[k1] * c;
            }
        }
        Span<float> r5 = stackalloc float[5];
        Span<float> i5 = stackalloc float[5];
        Span<float> tr = stackalloc float[25];
        Span<float> ti = stackalloc float[25];
        for (int k1 = 0; k1 < 16; k1++)
        {
            int kBase = k1 * 25;
            for (int m2 = 0; m2 < 5; m2++)
            {
                for (int q = 0; q < 5; q++)
                {
                    int gIdx = kBase + 5 * q + m2;
                    r5[q] = gr[gIdx];
                    i5[q] = gi[gIdx];
                }
                Fft5(r5, i5);
                for (int q1 = 0; q1 < 5; q1++)
                {
                    var (c, d) = tw25[(q1 * m2) % 25];
                    int tIdx = q1 * 5 + m2;
                    tr[tIdx] = r5[q1] * c - i5[q1] * d;
                    ti[tIdx] = r5[q1] * d + i5[q1] * c;
                }
            }
            for (int q1 = 0; q1 < 5; q1++)
            {
                int tBase = q1 * 5;
                for (int m2 = 0; m2 < 5; m2++)
                {
                    r5[m2] = tr[tBase + m2];
                    i5[m2] = ti[tBase + m2];
                }
                Fft5(r5, i5);
                for (int q2 = 0; q2 < 5; q2++)
                {
                    int k2 = 5 * q2 + q1;
                    int k = 16 * k2 + k1;
                    if (k < NBins)
                        output[k] = r5[q2] * r5[q2] + i5[q2] * i5[q2];
                }
            }
        }
    }
}
