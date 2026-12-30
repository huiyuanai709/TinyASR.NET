using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace TinyAsr.Kernels;

/// <summary>
/// Row-major integer weights (n x k) with one scale per group of columns.
/// Int4 codes are expanded to int8 in -8..7 at load. GEMM dequantizes a panel of
/// outputs once per Apply and reuses it across all input rows (Magika-style).
/// </summary>
public sealed class QuantMatrix
{
    const int Panel = 8;
    public int N { get; }
    public int K { get; }
    public int Group { get; }
    readonly sbyte[] _codes;
    readonly float[] _scales;

    public QuantMatrix(int n, int k, int group, sbyte[] codes, float[] scales)
    {
        if (n <= 0 || k <= 0 || group <= 0 || k % group != 0)
            throw new ArgumentException("invalid quant shape");
        if (codes.Length < n * k || scales.Length < n * (k / group))
            throw new ArgumentException("quant buffer too small");
        N = n;
        K = k;
        Group = group;
        _codes = codes;
        _scales = scales;
    }

    public static QuantMatrix FromTzf(int rows, int cols, int rowStride, int bits, int group, ReadOnlySpan<byte> raw, ReadOnlySpan<float> scales)
    {
        if (group <= 0 || cols % group != 0)
            throw new ArgumentException("group must divide cols");
        sbyte[] codes = new sbyte[rows * cols];
        int ng = cols / group;
        float[] sc = new float[rows * ng];
        int scaleRowGroups = rowStride / group;
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                int idx = r * rowStride + c;
                sbyte code;
                if (bits == 8) code = unchecked((sbyte)raw[idx]);
                else
                {
                    byte b = raw[idx / 2];
                    int nib = (idx % 2 == 0) ? (b & 15) : (b >> 4);
                    code = (sbyte)(nib - 8);
                }
                codes[r * cols + c] = code;
            }
            for (int g = 0; g < ng; g++)
                sc[r * ng + g] = scales[r * scaleRowGroups + g];
        }
        return new QuantMatrix(rows, cols, group, codes, sc);
    }

    public float[] Materialize()
    {
        float[] w = new float[N * K];
        int ng = K / Group;
        for (int j = 0; j < N; j++)
            for (int c = 0; c < K; c++)
                w[j * K + c] = _codes[j * K + c] * _scales[j * ng + c / Group];
        return w;
    }

    public void GemmInto(ReadOnlySpan<float> a, int m, Span<float> y, float[]? bias)
    {
        if (a.Length < m * K || y.Length < m * N)
            throw new ArgumentException("buffer size");

        for (int i = 0; i < m; i++)
        {
            if (bias is null) y.Slice(i * N, N).Clear();
            else bias.AsSpan(0, N).CopyTo(y.Slice(i * N, N));
        }

        int ng = K / Group;
        float[] panel = ArrayPool<float>.Shared.Rent(K * Panel);
        try
        {
            Span<float> acc = stackalloc float[Panel];
            for (int j0 = 0; j0 < N; j0 += Panel)
            {
                int width = Math.Min(Panel, N - j0);
                DequantPanel(panel, j0, width, ng);

                for (int i = 0; i < m; i++)
                {
                    ReadOnlySpan<float> ai = a.Slice(i * K, K);
                    Span<float> yi = y.Slice(i * N + j0, width);
                    acc.Clear();

                    if (width == Panel)
                    {
                        // Fully unrolled 8-wide inner product over K.
                        for (int p = 0; p < K; p++)
                        {
                            float av = ai[p];
                            int baseP = p * Panel;
                            acc[0] += av * panel[baseP];
                            acc[1] += av * panel[baseP + 1];
                            acc[2] += av * panel[baseP + 2];
                            acc[3] += av * panel[baseP + 3];
                            acc[4] += av * panel[baseP + 4];
                            acc[5] += av * panel[baseP + 5];
                            acc[6] += av * panel[baseP + 6];
                            acc[7] += av * panel[baseP + 7];
                        }
                    }
                    else
                    {
                        for (int p = 0; p < K; p++)
                        {
                            float av = ai[p];
                            int baseP = p * Panel;
                            for (int j = 0; j < width; j++)
                                acc[j] += av * panel[baseP + j];
                        }
                    }

                    for (int j = 0; j < width; j++) yi[j] += acc[j];
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(panel);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    void DequantPanel(float[] panel, int j0, int width, int ng)
    {
        for (int j = 0; j < width; j++)
        {
            int src = j0 + j;
            for (int g = 0; g < ng; g++)
            {
                float scale = _scales[src * ng + g];
                int c0 = g * Group;
                int codeBase = src * K + c0;
                int gsz = Group;
                for (int p = 0; p < gsz; p++)
                    panel[(c0 + p) * Panel + j] = _codes[codeBase + p] * scale;
            }
        }
        if (width < Panel)
        {
            for (int j = width; j < Panel; j++)
                for (int p = 0; p < K; p++)
                    panel[p * Panel + j] = 0;
        }
    }

    public QuantMatrix PermuteColumns(Func<int, int> perm)
    {
        sbyte[] codes = new sbyte[N * K];
        for (int j = 0; j < N; j++)
            for (int p = 0; p < K; p++)
                codes[j * K + p] = _codes[j * K + perm(p)];
        return new QuantMatrix(N, K, Group, codes, (float[])_scales.Clone());
    }

    public QuantMatrix SelectRows(ReadOnlySpan<int> rows)
    {
        int n = rows.Length;
        int ng = K / Group;
        sbyte[] codes = new sbyte[n * K];
        float[] scales = new float[n * ng];
        for (int j = 0; j < n; j++)
        {
            int src = rows[j];
            Array.Copy(_codes, src * K, codes, j * K, K);
            Array.Copy(_scales, src * ng, scales, j * ng, ng);
        }
        return new QuantMatrix(n, K, Group, codes, scales);
    }
}
