using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TinyAsr.Kernels;

/// <summary>y = x W^T + b with W in PyTorch Linear layout (n x k).</summary>
public sealed class Linear
{
    public int N { get; }
    public int K { get; }
    readonly float[]? _w;
    readonly QuantMatrix? _q;
    readonly float[]? _bias;
    float[]? _wPacked;
    int _wPackNr;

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

    /// <summary>Like Apply, but the result is rented from ArrayPool and may be longer than m*N.</summary>
    public float[] ApplyPooled(ReadOnlySpan<float> x, int m)
    {
        int len = m * N;
        float[] y = BufPool.Rent(len);
        ApplyInto(x, m, y.AsSpan(0, len));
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
        EnsurePacked();
        if (_wPacked is not null)
            Gemm.MultiplyATPrepacked(x, _wPacked, _wPackNr, y, m, K, N, _bias);
        else
            Gemm.MultiplyAT(x, _w!, y, m, K, N, _bias);
    }

    void EnsurePacked()
    {
        if (_w is null || _wPacked is not null) return;
        int nr = Avx512F.IsSupported && N >= 16 ? 16 : Avx2.IsSupported && N >= 8 ? 8 : 0;
        if (nr == 0) return;
        int nTiles = (N + nr - 1) / nr;
        float[] packed = new float[nTiles * K * nr];
        for (int t = 0; t < nTiles; t++)
        {
            int j0 = t * nr;
            int width = Math.Min(nr, N - j0);
            int off = t * K * nr;
            for (int j = 0; j < width; j++)
            {
                ReadOnlySpan<float> row = _w.AsSpan((j0 + j) * K, K);
                for (int p = 0; p < K; p++)
                    packed[off + p * nr + j] = row[p];
            }
        }
        _wPackNr = nr;
        _wPacked = packed;
    }
}

/// <summary>C[m,n] = A[m,k] * B[n,k]^T (+ optional bias per column). AVX2/FMA packed panels; AVX-512 when available.</summary>
public static class Gemm
{
    const int NrAvx2 = 8;
    const int NrAvx512 = 16;
    const int Mr = 8;

    public static void MultiplyAT(ReadOnlySpan<float> a, ReadOnlySpan<float> bRows, Span<float> c, int m, int k, int n, float[]? bias)
    {
        for (int i = 0; i < m; i++)
        {
            if (bias is null) c.Slice(i * n, n).Clear();
            else bias.AsSpan(0, n).CopyTo(c.Slice(i * n, n));
        }
        if (m == 0 || k == 0 || n == 0) return;

        if (Avx2.IsSupported && n >= 8 && k >= 8)
        {
            if (Avx512F.IsSupported && n >= 16)
                MultiplyPacked(a, bRows, c, m, k, n, NrAvx512, use512: true);
            else
                MultiplyPacked(a, bRows, c, m, k, n, NrAvx2, use512: false);
            return;
        }

        MultiplyVectorFallback(a, bRows, c, m, k, n);
    }

    /// <summary>Same as MultiplyAT, but B is already packed into K x nr tiles (zero-padded).</summary>
    public static void MultiplyATPrepacked(ReadOnlySpan<float> a, float[] packed, int nr, Span<float> c, int m, int k, int n, float[]? bias)
    {
        for (int i = 0; i < m; i++)
        {
            if (bias is null) c.Slice(i * n, n).Clear();
            else bias.AsSpan(0, n).CopyTo(c.Slice(i * n, n));
        }
        if (m == 0 || k == 0 || n == 0) return;
        bool use512 = Avx512F.IsSupported && nr == NrAvx512;
        bool fma = Fma.IsSupported;
        for (int j0 = 0; j0 < n; j0 += nr)
        {
            int width = Math.Min(nr, n - j0);
            int off = (j0 / nr) * k * nr;
            if (width == nr && use512)
                KernelPacked512Off(a, c, packed, off, m, k, n, j0);
            else if (width == nr && Avx2.IsSupported && nr == NrAvx2)
                KernelPacked256Off(a, c, packed, off, m, k, n, j0, nr, fma);
            else if (width >= NrAvx2 && Avx2.IsSupported)
            {
                KernelPacked256Off(a, c, packed, off, m, k, n, j0, nr, fma);
                int rem = width - NrAvx2;
                if (rem > 0)
                    KernelPackedScalarOff(a, c, packed, off, m, k, n, j0 + NrAvx2, rem, nr, NrAvx2);
            }
            else
                KernelPackedScalarOff(a, c, packed, off, m, k, n, j0, width, nr, 0);
        }
    }

    static void MultiplyPacked(ReadOnlySpan<float> a, ReadOnlySpan<float> bRows, Span<float> c, int m, int k, int n, int nr, bool use512)
    {
        bool fma = Fma.IsSupported;
        float[] panel = ArrayPool<float>.Shared.Rent(k * nr);
        try
        {
            for (int j0 = 0; j0 < n; j0 += nr)
            {
                int width = Math.Min(nr, n - j0);
                PackRows(bRows, panel, j0, width, k, nr);
                if (width == nr && use512 && nr == NrAvx512)
                    KernelPacked512(a, c, panel, m, k, n, j0, fma);
                else if (width == NrAvx2 && Avx2.IsSupported)
                    KernelPacked256(a, c, panel, m, k, n, j0, NrAvx2, fma);
                else if (width >= NrAvx2 && Avx2.IsSupported && use512)
                {
                    // Partial AVX-512 panel: run full AVX2 tiles then scalar remainder.
                    PackRows(bRows, panel, j0, NrAvx2, k, NrAvx2);
                    KernelPacked256(a, c, panel, m, k, n, j0, NrAvx2, fma);
                    int rem = width - NrAvx2;
                    if (rem > 0)
                    {
                        PackRows(bRows, panel, j0 + NrAvx2, rem, k, rem);
                        KernelPackedScalar(a, c, panel, m, k, n, j0 + NrAvx2, rem, rem);
                    }
                }
                else
                    KernelPackedScalar(a, c, panel, m, k, n, j0, width, nr);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(panel);
        }
    }

    /// <summary>Pack B rows [j0, j0+width) into K x nr panel-major (pad with zeros).</summary>
    static void PackRows(ReadOnlySpan<float> bRows, float[] panel, int j0, int width, int k, int nr)
    {
        panel.AsSpan(0, k * nr).Clear();
        for (int j = 0; j < width; j++)
        {
            ReadOnlySpan<float> row = bRows.Slice((j0 + j) * k, k);
            for (int p = 0; p < k; p++)
                panel[p * nr + j] = row[p];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void KernelPacked256(ReadOnlySpan<float> a, Span<float> c, float[] panel, int m, int k, int n, int j0, int nr, bool fma)
        => KernelPacked256Off(a, c, panel, 0, m, k, n, j0, nr, fma);

    static void KernelPacked256Off(ReadOnlySpan<float> a, Span<float> c, float[] panel, int panelOff, int m, int k, int n, int j0, int nr, bool fma)
    {
        int i = 0;
        for (; i + Mr <= m; i += Mr)
            Kernel256_Mx8(a, i, Mr, c, j0, n, k, panel, panelOff, nr, fma);
        for (; i + 4 <= m; i += 4)
            Kernel256_Mx8(a, i, 4, c, j0, n, k, panel, panelOff, nr, fma);
        for (; i < m; i++)
            Kernel256_Mx8(a, i, 1, c, j0, n, k, panel, panelOff, nr, fma);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Kernel256_Mx8(ReadOnlySpan<float> a, int i0, int rows, Span<float> c, int j0, int n, int k, float[] panel, int panelOff, int nr, bool fma)
    {
        Vector256<float> z0 = Vector256<float>.Zero, z1 = Vector256<float>.Zero, z2 = Vector256<float>.Zero, z3 = Vector256<float>.Zero;
        Vector256<float> z4 = Vector256<float>.Zero, z5 = Vector256<float>.Zero, z6 = Vector256<float>.Zero, z7 = Vector256<float>.Zero;
        ref float aBase = ref MemoryMarshal.GetReference(a);
        ref float pBase = ref panel[panelOff];
        for (int p = 0; p < k; p++)
        {
            Vector256<float> bv = Vector256.LoadUnsafe(ref Unsafe.Add(ref pBase, p * nr));
            if (rows > 0) z0 = Madd256(Vector256.Create(Unsafe.Add(ref aBase, i0 * k + p)), bv, z0, fma);
            if (rows > 1) z1 = Madd256(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 1) * k + p)), bv, z1, fma);
            if (rows > 2) z2 = Madd256(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 2) * k + p)), bv, z2, fma);
            if (rows > 3) z3 = Madd256(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 3) * k + p)), bv, z3, fma);
            if (rows > 4) z4 = Madd256(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 4) * k + p)), bv, z4, fma);
            if (rows > 5) z5 = Madd256(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 5) * k + p)), bv, z5, fma);
            if (rows > 6) z6 = Madd256(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 6) * k + p)), bv, z6, fma);
            if (rows > 7) z7 = Madd256(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 7) * k + p)), bv, z7, fma);
        }
        AddStore256(c, i0 + 0, j0, n, z0);
        if (rows > 1) AddStore256(c, i0 + 1, j0, n, z1);
        if (rows > 2) AddStore256(c, i0 + 2, j0, n, z2);
        if (rows > 3) AddStore256(c, i0 + 3, j0, n, z3);
        if (rows > 4) AddStore256(c, i0 + 4, j0, n, z4);
        if (rows > 5) AddStore256(c, i0 + 5, j0, n, z5);
        if (rows > 6) AddStore256(c, i0 + 6, j0, n, z6);
        if (rows > 7) AddStore256(c, i0 + 7, j0, n, z7);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void KernelPacked512(ReadOnlySpan<float> a, Span<float> c, float[] panel, int m, int k, int n, int j0, bool fma)
        => KernelPacked512Off(a, c, panel, 0, m, k, n, j0);

    static void KernelPacked512Off(ReadOnlySpan<float> a, Span<float> c, float[] panel, int panelOff, int m, int k, int n, int j0)
    {
        int i = 0;
        for (; i + Mr <= m; i += Mr)
            Kernel512_Mx16(a, i, Mr, c, j0, n, k, panel, panelOff);
        for (; i + 4 <= m; i += 4)
            Kernel512_Mx16(a, i, 4, c, j0, n, k, panel, panelOff);
        for (; i < m; i++)
            Kernel512_Mx16(a, i, 1, c, j0, n, k, panel, panelOff);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Kernel512_Mx16(ReadOnlySpan<float> a, int i0, int rows, Span<float> c, int j0, int n, int k, float[] panel, int panelOff)
    {
        Vector512<float> z0 = Vector512<float>.Zero, z1 = Vector512<float>.Zero, z2 = Vector512<float>.Zero, z3 = Vector512<float>.Zero;
        Vector512<float> z4 = Vector512<float>.Zero, z5 = Vector512<float>.Zero, z6 = Vector512<float>.Zero, z7 = Vector512<float>.Zero;
        ref float aBase = ref MemoryMarshal.GetReference(a);
        ref float pBase = ref panel[panelOff];
        const int nr = NrAvx512;
        for (int p = 0; p < k; p++)
        {
            Vector512<float> bv = Vector512.LoadUnsafe(ref Unsafe.Add(ref pBase, p * nr));
            if (rows > 0) z0 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, i0 * k + p)), bv, z0);
            if (rows > 1) z1 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 1) * k + p)), bv, z1);
            if (rows > 2) z2 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 2) * k + p)), bv, z2);
            if (rows > 3) z3 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 3) * k + p)), bv, z3);
            if (rows > 4) z4 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 4) * k + p)), bv, z4);
            if (rows > 5) z5 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 5) * k + p)), bv, z5);
            if (rows > 6) z6 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 6) * k + p)), bv, z6);
            if (rows > 7) z7 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 7) * k + p)), bv, z7);
        }
        AddStore512(c, i0 + 0, j0, n, z0);
        if (rows > 1) AddStore512(c, i0 + 1, j0, n, z1);
        if (rows > 2) AddStore512(c, i0 + 2, j0, n, z2);
        if (rows > 3) AddStore512(c, i0 + 3, j0, n, z3);
        if (rows > 4) AddStore512(c, i0 + 4, j0, n, z4);
        if (rows > 5) AddStore512(c, i0 + 5, j0, n, z5);
        if (rows > 6) AddStore512(c, i0 + 6, j0, n, z6);
        if (rows > 7) AddStore512(c, i0 + 7, j0, n, z7);
    }

    static void KernelPackedScalar(ReadOnlySpan<float> a, Span<float> c, float[] panel, int m, int k, int n, int j0, int width, int nr)
        => KernelPackedScalarOff(a, c, panel, 0, m, k, n, j0, width, nr, 0);

    static void KernelPackedScalarOff(ReadOnlySpan<float> a, Span<float> c, float[] panel, int panelOff, int m, int k, int n, int j0, int width, int nr, int colOffset)
    {
        Span<float> acc = stackalloc float[16];
        for (int i = 0; i < m; i++)
        {
            ReadOnlySpan<float> ai = a.Slice(i * k, k);
            Span<float> ci = c.Slice(i * n + j0, width);
            acc.Clear();
            for (int p = 0; p < k; p++)
            {
                float av = ai[p];
                int baseP = panelOff + p * nr + colOffset;
                for (int j = 0; j < width; j++)
                    acc[j] += av * panel[baseP + j];
            }
            for (int j = 0; j < width; j++) ci[j] += acc[j];
        }
    }

    static void MultiplyVectorFallback(ReadOnlySpan<float> a, ReadOnlySpan<float> bRows, Span<float> c, int m, int k, int n)
    {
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector256<float> Madd256(Vector256<float> a, Vector256<float> b, Vector256<float> c, bool fma)
        => fma ? Fma.MultiplyAdd(a, b, c) : Avx.Add(Avx.Multiply(a, b), c);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<float> Madd512(Vector512<float> a, Vector512<float> b, Vector512<float> c)
        => Avx512F.FusedMultiplyAdd(a, b, c);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void AddStore256(Span<float> c, int row, int j0, int n, Vector256<float> z)
    {
        ref float dst = ref c[row * n + j0];
        Avx.Add(Vector256.LoadUnsafe(ref dst), z).StoreUnsafe(ref dst);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void AddStore512(Span<float> c, int row, int j0, int n, Vector512<float> z)
    {
        ref float dst = ref c[row * n + j0];
        Avx512F.Add(Vector512.LoadUnsafe(ref dst), z).StoreUnsafe(ref dst);
    }
}

public static class Acts
{
    public static float Softplus(float x) => MathF.Max(x, 0f) + MathF.Log(1f + MathF.Exp(-MathF.Abs(x)));
    public static void SwooshL(Span<float> x) => Swoosh(x, 4f, 0.035f);
    public static void SwooshR(Span<float> x) => Swoosh(x, 1f, 0.3132617f);

    public static void Swoosh(Span<float> x, float shift, float c) => SimdOps.Swoosh(x, shift, c);

    public static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));
    public static float Tanh(float x) => MathF.Tanh(x);

    /// <summary>Swash(x) = 0.25 * softplus(4x - 1) - 0.08x - 0.07831542 (Zapformer frontend).</summary>
    public static void Swash(Span<float> x) => SimdOps.Swash(x);

    public static void Silu(Span<float> x) => SimdOps.Silu(x);

    public static void SigmoidInPlace(Span<float> x) => SimdOps.SigmoidInPlace(x);

    public static void SoftmaxInPlace(Span<float> x) => SimdOps.SoftmaxInPlace(x);

    /// <summary>C = Q (rows x dh) @ K_strided^T. K layout: tk rows of k_stride, head starts at col0.</summary>
    public static float[] GemmAttnQk(ReadOnlySpan<float> q, int rows, ReadOnlySpan<float> k, int tk, int dh, int kStride, int col0)
    {
        float[] scores = new float[rows * tk];
        GemmAttnQkInto(q, rows, k, tk, dh, kStride, col0, scores);
        return scores;
    }

    public static void GemmAttnQkInto(ReadOnlySpan<float> q, int rows, ReadOnlySpan<float> k, int tk, int dh, int kStride, int col0, Span<float> scores)
    {
        for (int i = 0; i < rows; i++)
        {
            ReadOnlySpan<float> qi = q.Slice(i * dh, dh);
            int row = i * tk;
            for (int j = 0; j < tk; j++)
                scores[row + j] = SimdOps.Dot(qi, k.Slice(j * kStride + col0, dh));
        }
    }

    /// <summary>C = att (rows x tk) @ V_strided. V layout: tk rows of v_stride, head starts at col0.</summary>
    public static float[] GemmAttnWv(ReadOnlySpan<float> att, int rows, int tk, ReadOnlySpan<float> v, int dh, int vStride, int col0)
    {
        float[] outv = new float[rows * dh];
        GemmAttnWvInto(att, rows, tk, v, dh, vStride, col0, outv);
        return outv;
    }

    public static void GemmAttnWvInto(ReadOnlySpan<float> att, int rows, int tk, ReadOnlySpan<float> v, int dh, int vStride, int col0, Span<float> outv)
    {
        outv.Slice(0, rows * dh).Clear();
        for (int i = 0; i < rows; i++)
        {
            ReadOnlySpan<float> ai = att.Slice(i * tk, tk);
            Span<float> oi = outv.Slice(i * dh, dh);
            for (int j = 0; j < tk; j++)
            {
                float a = ai[j];
                if (a == 0f) continue;
                SimdOps.AddScaled(oi, v.Slice(j * vStride + col0, dh), a);
            }
        }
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
