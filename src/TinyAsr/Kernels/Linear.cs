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
    public static void MultiplyAT(ReadOnlySpan<float> a, ReadOnlySpan<float> bRows, Span<float> c, int m, int k, int n, float[]? bias)
    {
        for (int i = 0; i < m; i++)
        {
            if (bias is null) c.Slice(i * n, n).Clear();
            else bias.AsSpan(0, n).CopyTo(c.Slice(i * n, n));
        }

        int vec = Vector<float>.Count;
        for (int i = 0; i < m; i++)
        {
            ReadOnlySpan<float> ai = a.Slice(i * k, k);
            Span<float> ci = c.Slice(i * n, n);
            for (int j = 0; j < n; j++)
            {
                ReadOnlySpan<float> bj = bRows.Slice(j * k, k);
                float sum = 0;
                int p = 0;
                if (Vector.IsHardwareAccelerated && k >= vec)
                {
                    Vector<float> acc = Vector<float>.Zero;
                    for (; p <= k - vec; p += vec)
                        acc += new Vector<float>(ai.Slice(p)) * new Vector<float>(bj.Slice(p));
                    sum = Vector.Sum(acc);
                }
                for (; p < k; p++) sum += ai[p] * bj[p];
                ci[j] += sum;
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
