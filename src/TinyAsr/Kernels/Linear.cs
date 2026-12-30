using System.Numerics;

namespace TinyAsr.Kernels;

/// <summary>y = x W^T + b with W in PyTorch Linear layout (n x k).</summary>
public sealed class Linear
{
    public int N { get; }
    public int K { get; }
    readonly float[]? _w;
    readonly QuantMatrix? _q;
    readonly float[]? _bias;

    public Linear(float[] weight, int n, int k, float[]? bias)
    {
        if (weight.Length < n * k) throw new ArgumentException("weight too small");
        if (bias is not null && bias.Length != n) throw new ArgumentException("bias length");
        N = n;
        K = k;
        _w = weight;
        _q = null;
        _bias = bias;
    }

    public Linear(QuantMatrix quant, float[]? bias)
    {
        if (bias is not null && bias.Length != quant.N) throw new ArgumentException("bias length");
        N = quant.N;
        K = quant.K;
        _w = null;
        _q = quant;
        _bias = bias;
    }

    public bool IsQuantized => _q is not null;

    public float[] Apply(ReadOnlySpan<float> x, int m)
    {
        float[] y = new float[m * N];
        ApplyInto(x, m, y);
        return y;
    }

    public void ApplyInto(ReadOnlySpan<float> x, int m, Span<float> y)
    {
        if (x.Length < m * K || y.Length < m * N) throw new ArgumentException("buffer size");
        if (_q is not null)
        {
            _q.GemmInto(x, m, y, _bias);
            return;
        }
        Gemm.MultiplyAT(x, _w!, y, m, K, N, _bias);
    }
}

/// <summary>C[m,n] = A[m,k] * B[n,k]^T (+ optional bias per column).</summary>
public static class Gemm
{
    const int Nr = 8;

    public static void MultiplyAT(ReadOnlySpan<float> a, ReadOnlySpan<float> bRows, Span<float> c, int m, int k, int n, float[]? bias)
    {
        for (int i = 0; i < m; i++)
        {
            if (bias is null) c.Slice(i * n, n).Clear();
            else bias.AsSpan(0, n).CopyTo(c.Slice(i * n, n));
        }

        int vec = Vector<float>.Count;
        Span<float> acc = stackalloc float[Nr];
        for (int j0 = 0; j0 < n; j0 += Nr)
        {
            int width = Math.Min(Nr, n - j0);
            for (int i = 0; i < m; i++)
            {
                ReadOnlySpan<float> ai = a.Slice(i * k, k);
                Span<float> ci = c.Slice(i * n + j0, width);
                acc.Clear();
                if (width == Nr && Vector.IsHardwareAccelerated && k >= vec)
                {
                    // Two-way: for each k, broadcast a[k] and FMA into 8 accumulators via unrolled scalar
                    // (keeps exact float order close to prior path while cutting j-loop overhead).
                    for (int p = 0; p < k; p++)
                    {
                        float av = ai[p];
                        acc[0] += av * bRows[(j0 + 0) * k + p];
                        acc[1] += av * bRows[(j0 + 1) * k + p];
                        acc[2] += av * bRows[(j0 + 2) * k + p];
                        acc[3] += av * bRows[(j0 + 3) * k + p];
                        acc[4] += av * bRows[(j0 + 4) * k + p];
                        acc[5] += av * bRows[(j0 + 5) * k + p];
                        acc[6] += av * bRows[(j0 + 6) * k + p];
                        acc[7] += av * bRows[(j0 + 7) * k + p];
                    }
                    for (int j = 0; j < Nr; j++) ci[j] += acc[j];
                }
                else
                {
                    for (int j = 0; j < width; j++)
                    {
                        ReadOnlySpan<float> bj = bRows.Slice((j0 + j) * k, k);
                        float sum = 0;
                        int p = 0;
                        if (Vector.IsHardwareAccelerated && k >= vec)
                        {
                            Vector<float> vacc = Vector<float>.Zero;
                            for (; p <= k - vec; p += vec)
                                vacc += new Vector<float>(ai.Slice(p)) * new Vector<float>(bj.Slice(p));
                            sum = Vector.Sum(vacc);
                        }
                        for (; p < k; p++) sum += ai[p] * bj[p];
                        ci[j] += sum;
                    }
                }
            }
        }
    }
}

public static class Acts
{
    public static float Softplus(float x) => MathF.Max(x, 0f) + MathF.Log(1f + MathF.Exp(-MathF.Abs(x)));
    public static void SwooshL(Span<float> x) => Swoosh(x, 4f, 0.035f);
    public static void SwooshR(Span<float> x) => Swoosh(x, 1f, 0.3132617f);

    public static void Swoosh(Span<float> x, float shift, float c)
    {
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            x[i] = Softplus(v - shift) - 0.08f * v - c;
        }
    }

    public static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));
    public static float Tanh(float x) => MathF.Tanh(x);

    /// <summary>Swash(x) = 0.25 * softplus(4x - 1) - 0.08x - 0.07831542 (Zapformer frontend).</summary>
    public static void Swash(Span<float> x)
    {
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            x[i] = 0.25f * Softplus(4f * v - 1f) - 0.08f * v - 0.07831542f;
        }
    }

    public static void Silu(Span<float> x)
    {
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            x[i] = v * Sigmoid(v);
        }
    }

    public static void SigmoidInPlace(Span<float> x)
    {
        for (int i = 0; i < x.Length; i++) x[i] = Sigmoid(x[i]);
    }

    public static void SoftmaxInPlace(Span<float> x)
    {
        float m = float.NegativeInfinity;
        for (int i = 0; i < x.Length; i++) if (x[i] > m) m = x[i];
        float s = 0;
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = MathF.Exp(x[i] - m);
            s += x[i];
        }
        float inv = 1f / s;
        for (int i = 0; i < x.Length; i++) x[i] *= inv;
    }

    /// <summary>C = Q (rows x dh) @ K_strided^T. K layout: tk rows of k_stride, head starts at col0.</summary>
    public static float[] GemmAttnQk(ReadOnlySpan<float> q, int rows, ReadOnlySpan<float> k, int tk, int dh, int kStride, int col0)
    {
        float[] scores = new float[rows * tk];
        int vec = System.Numerics.Vector<float>.Count;
        for (int i = 0; i < rows; i++)
        {
            ReadOnlySpan<float> qi = q.Slice(i * dh, dh);
            for (int j = 0; j < tk; j++)
            {
                ReadOnlySpan<float> kj = k.Slice(j * kStride + col0, dh);
                float sum = 0;
                int p = 0;
                if (System.Numerics.Vector.IsHardwareAccelerated && dh >= vec)
                {
                    var acc = System.Numerics.Vector<float>.Zero;
                    for (; p <= dh - vec; p += vec)
                        acc += new System.Numerics.Vector<float>(qi.Slice(p)) * new System.Numerics.Vector<float>(kj.Slice(p));
                    sum = System.Numerics.Vector.Sum(acc);
                }
                for (; p < dh; p++) sum += qi[p] * kj[p];
                scores[i * tk + j] = sum;
            }
        }
        return scores;
    }

    /// <summary>C = att (rows x tk) @ V_strided. V layout: tk rows of v_stride, head starts at col0.</summary>
    public static float[] GemmAttnWv(ReadOnlySpan<float> att, int rows, int tk, ReadOnlySpan<float> v, int dh, int vStride, int col0)
    {
        float[] outv = new float[rows * dh];
        int vec = System.Numerics.Vector<float>.Count;
        for (int i = 0; i < rows; i++)
        {
            ReadOnlySpan<float> ai = att.Slice(i * tk, tk);
            Span<float> oi = outv.AsSpan(i * dh, dh);
            oi.Clear();
            for (int j = 0; j < tk; j++)
            {
                float a = ai[j];
                if (a == 0) continue;
                ReadOnlySpan<float> vj = v.Slice(j * vStride + col0, dh);
                int p = 0;
                if (System.Numerics.Vector.IsHardwareAccelerated && dh >= vec)
                {
                    var av = new System.Numerics.Vector<float>(a);
                    for (; p <= dh - vec; p += vec)
                    {
                        var prev = new System.Numerics.Vector<float>(oi.Slice(p));
                        prev += av * new System.Numerics.Vector<float>(vj.Slice(p));
                        prev.CopyTo(oi.Slice(p));
                    }
                }
                for (; p < dh; p++) oi[p] += a * vj[p];
            }
        }
        return outv;
    }

    public static void RelPe(float v, int dim, Span<float> output)
    {
        float cl = MathF.Sqrt(dim);
        float xc = cl * MathF.Sign(v) * (MathF.Log(MathF.Abs(v) + cl) - MathF.Log(cl));
        float ls = dim / (2f * MathF.PI);
        float a = MathF.Atan(xc / ls);
        for (int f = 0; f < dim / 2; f++)
        {
            float ang = a * (f + 1);
            output[2 * f] = MathF.Cos(ang);
            output[2 * f + 1] = MathF.Sin(ang);
        }
        output[dim - 1] = 1f;
    }
}
