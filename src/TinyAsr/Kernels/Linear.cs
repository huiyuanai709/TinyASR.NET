using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;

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
        int nr = (Avx512F.IsSupported || Avx2.IsSupported) && N >= 16 ? 16
            : (Avx2.IsSupported || Vector128.IsHardwareAccelerated) && N >= 8 ? 8
            : 0;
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

/// <summary>C[m,n] = A[m,k] * B[n,k]^T (+ optional bias per column). AVX2/FMA 6x16 packed panels; AVX-512 &amp; Vector128 (WASM/ARM64).</summary>
public static unsafe class Gemm
{
    const int Nr8 = 8;
    const int Nr16 = 16;

    public static void MultiplyAT(ReadOnlySpan<float> a, ReadOnlySpan<float> bRows, Span<float> c, int m, int k, int n, float[]? bias)
    {
        if (m == 0 || n == 0) return;
        if (k == 0)
        {
            for (int i = 0; i < m; i++)
            {
                if (bias is null) c.Slice(i * n, n).Clear();
                else bias.AsSpan(0, n).CopyTo(c.Slice(i * n, n));
            }
            return;
        }

        if (Avx2.IsSupported && n >= 8 && k >= 8)
        {
            int nr = n >= 16 ? Nr16 : Nr8;
            MultiplyPacked(a, bRows, c, m, k, n, nr, bias);
            return;
        }
        if (Vector128.IsHardwareAccelerated && n >= 8 && k >= 4)
        {
            MultiplyPacked128(a, bRows, c, m, k, n, bias);
            return;
        }

        for (int i = 0; i < m; i++)
        {
            if (bias is null) c.Slice(i * n, n).Clear();
            else bias.AsSpan(0, n).CopyTo(c.Slice(i * n, n));
        }
        MultiplyVectorFallback(a, bRows, c, m, k, n);
    }

    /// <summary>Same as MultiplyAT, but B is already packed into K x nr tiles (zero-padded). Bias is fused into stores.</summary>
    public static void MultiplyATPrepacked(ReadOnlySpan<float> a, float[] packed, int nr, Span<float> c, int m, int k, int n, float[]? bias)
    {
        if (m == 0 || n == 0) return;
        if (k == 0)
        {
            for (int i = 0; i < m; i++)
            {
                if (bias is null) c.Slice(i * n, n).Clear();
                else bias.AsSpan(0, n).CopyTo(c.Slice(i * n, n));
            }
            return;
        }

        fixed (float* aPtr = a)
        fixed (float* cPtr = c)
        fixed (float* pPtr = packed)
        fixed (float* bPtr = bias)
        {
            if (!OperatingSystem.IsBrowser() && Environment.ProcessorCount > 1 && m >= 12 && (long)m * n * k >= 262_144)
            {
                int rowAlign = (Avx512F.IsSupported && nr == Nr16) ? 8 : 6;
                int maxWorkers = Math.Min(Environment.ProcessorCount, m / rowAlign);
                if (maxWorkers > 1)
                {
                    int blocks = (m + rowAlign - 1) / rowAlign;
                    int blocksPerWorker = (blocks + maxWorkers - 1) / maxWorkers;
                    int actualWorkers = (blocks + blocksPerWorker - 1) / blocksPerWorker;
                    nint aInt = (nint)aPtr, cInt = (nint)cPtr, pInt = (nint)pPtr, bInt = (nint)bPtr;
                    Parallel.For(0, actualWorkers, w =>
                    {
                        int r0 = w * blocksPerWorker * rowAlign;
                        int r1 = Math.Min(m, (w + 1) * blocksPerWorker * rowAlign);
                        if (r0 < r1)
                            MultiplyATPrepackedRange(
                                (float*)aInt + r0 * k,
                                (float*)pInt,
                                nr,
                                (float*)cInt + r0 * n,
                                (float*)bInt,
                                r1 - r0,
                                k,
                                n);
                    });
                    return;
                }
            }

            MultiplyATPrepackedRange(aPtr, pPtr, nr, cPtr, bPtr, m, k, n);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void MultiplyATPrepackedRange(float* a, float* packed, int nr, float* c, float* bias, int m, int k, int n)
    {
        bool use512 = Avx512F.IsSupported && nr == Nr16;
        bool useAvx2 = Avx2.IsSupported;
        bool fma = Fma.IsSupported;

        for (int j0 = 0; j0 < n; j0 += nr)
        {
            int width = Math.Min(nr, n - j0);
            float* panel = packed + (j0 / nr) * k * nr;
            float* bCol = bias is null ? null : bias + j0;

            if (width == Nr16 && use512)
            {
                Kernel512_16(a, c, panel, bCol, m, k, n, j0);
            }
            else if (width == Nr16 && useAvx2 && nr == Nr16)
            {
                if (fma) Kernel256_16_Fma(a, c, panel, bCol, m, k, n, j0);
                else Kernel256_16_NoFma(a, c, panel, bCol, m, k, n, j0);
            }
            else if (width == Nr8 && useAvx2 && nr == Nr8)
            {
                if (fma) Kernel256_8_Fma(a, c, panel, bCol, m, k, n, j0, Nr8);
                else Kernel256_8_NoFma(a, c, panel, bCol, m, k, n, j0, Nr8);
            }
            else if (width == Nr8 && Vector128.IsHardwareAccelerated && nr == Nr8)
            {
                Kernel128_8(a, c, panel, bCol, m, k, n, j0, Nr8);
            }
            else if (width >= Nr8 && useAvx2)
            {
                if (fma) Kernel256_8_Fma(a, c, panel, bCol, m, k, n, j0, nr);
                else Kernel256_8_NoFma(a, c, panel, bCol, m, k, n, j0, nr);
                int rem = width - Nr8;
                if (rem > 0)
                    KernelScalar(a, c, panel, bCol is null ? null : bCol + Nr8, m, k, n, j0 + Nr8, rem, nr, Nr8);
            }
            else if (width >= Nr8 && Vector128.IsHardwareAccelerated)
            {
                Kernel128_8(a, c, panel, bCol, m, k, n, j0, nr);
                int rem = width - Nr8;
                if (rem > 0)
                    KernelScalar(a, c, panel, bCol is null ? null : bCol + Nr8, m, k, n, j0 + Nr8, rem, nr, Nr8);
            }
            else
            {
                KernelScalar(a, c, panel, bCol, m, k, n, j0, width, nr, 0);
            }
        }
    }

    static void MultiplyPacked(ReadOnlySpan<float> a, ReadOnlySpan<float> bRows, Span<float> c, int m, int k, int n, int nr, float[]? bias)
    {
        float[] panel = ArrayPool<float>.Shared.Rent(k * nr);
        try
        {
            fixed (float* aPtr = a)
            fixed (float* cPtr = c)
            fixed (float* pPtr = panel)
            fixed (float* bPtr = bias)
            {
                bool use512 = Avx512F.IsSupported && nr == Nr16;
                bool fma = Fma.IsSupported;
                for (int j0 = 0; j0 < n; j0 += nr)
                {
                    int width = Math.Min(nr, n - j0);
                    PackRows(bRows, panel, j0, width, k, nr);
                    float* bCol = bPtr is null ? null : bPtr + j0;
                    if (width == Nr16 && use512)
                        Kernel512_16(aPtr, cPtr, pPtr, bCol, m, k, n, j0);
                    else if (width == Nr16 && nr == Nr16)
                    {
                        if (fma) Kernel256_16_Fma(aPtr, cPtr, pPtr, bCol, m, k, n, j0);
                        else Kernel256_16_NoFma(aPtr, cPtr, pPtr, bCol, m, k, n, j0);
                    }
                    else if (width >= Nr8)
                    {
                        if (fma) Kernel256_8_Fma(aPtr, cPtr, pPtr, bCol, m, k, n, j0, nr);
                        else Kernel256_8_NoFma(aPtr, cPtr, pPtr, bCol, m, k, n, j0, nr);
                        int rem = width - Nr8;
                        if (rem > 0)
                            KernelScalar(aPtr, cPtr, pPtr, bCol is null ? null : bCol + Nr8, m, k, n, j0 + Nr8, rem, nr, Nr8);
                    }
                    else
                        KernelScalar(aPtr, cPtr, pPtr, bCol, m, k, n, j0, width, nr, 0);
                }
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

    // ==================== AVX2+FMA 6x16 / 4x16 / 2x16 / 1x16 ====================

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Kernel256_16_Fma(float* a, float* c, float* panel, float* bias, int m, int k, int n, int j0)
    {
        Vector256<float> bias0 = bias is null ? Vector256<float>.Zero : Avx.LoadVector256(bias);
        Vector256<float> bias1 = bias is null ? Vector256<float>.Zero : Avx.LoadVector256(bias + 8);
        int i = 0;

        for (; i + 6 <= m; i += 6)
        {
            Vector256<float> z0a = bias0, z0b = bias1;
            Vector256<float> z1a = bias0, z1b = bias1;
            Vector256<float> z2a = bias0, z2b = bias1;
            Vector256<float> z3a = bias0, z3b = bias1;
            Vector256<float> z4a = bias0, z4b = bias1;
            Vector256<float> z5a = bias0, z5b = bias1;

            float* a0 = a + i * k;
            float* a1 = a0 + k;
            float* a2 = a1 + k;
            float* a3 = a2 + k;
            float* a4 = a3 + k;
            float* a5 = a4 + k;
            float* bp = panel;

            for (int p = 0; p < k; p++, bp += 16)
            {
                Vector256<float> b0 = Avx.LoadVector256(bp);
                Vector256<float> b1 = Avx.LoadVector256(bp + 8);

                Vector256<float> av = Vector256.Create(a0[p]);
                z0a = Fma.MultiplyAdd(av, b0, z0a); z0b = Fma.MultiplyAdd(av, b1, z0b);
                av = Vector256.Create(a1[p]);
                z1a = Fma.MultiplyAdd(av, b0, z1a); z1b = Fma.MultiplyAdd(av, b1, z1b);
                av = Vector256.Create(a2[p]);
                z2a = Fma.MultiplyAdd(av, b0, z2a); z2b = Fma.MultiplyAdd(av, b1, z2b);
                av = Vector256.Create(a3[p]);
                z3a = Fma.MultiplyAdd(av, b0, z3a); z3b = Fma.MultiplyAdd(av, b1, z3b);
                av = Vector256.Create(a4[p]);
                z4a = Fma.MultiplyAdd(av, b0, z4a); z4b = Fma.MultiplyAdd(av, b1, z4b);
                av = Vector256.Create(a5[p]);
                z5a = Fma.MultiplyAdd(av, b0, z5a); z5b = Fma.MultiplyAdd(av, b1, z5b);
            }

            float* cd = c + i * n + j0;
            Avx.Store(cd, z0a); Avx.Store(cd + 8, z0b); cd += n;
            Avx.Store(cd, z1a); Avx.Store(cd + 8, z1b); cd += n;
            Avx.Store(cd, z2a); Avx.Store(cd + 8, z2b); cd += n;
            Avx.Store(cd, z3a); Avx.Store(cd + 8, z3b); cd += n;
            Avx.Store(cd, z4a); Avx.Store(cd + 8, z4b); cd += n;
            Avx.Store(cd, z5a); Avx.Store(cd + 8, z5b);
        }

        if (i + 4 <= m)
        {
            Vector256<float> z0a = bias0, z0b = bias1;
            Vector256<float> z1a = bias0, z1b = bias1;
            Vector256<float> z2a = bias0, z2b = bias1;
            Vector256<float> z3a = bias0, z3b = bias1;
            float* a0 = a + i * k;
            float* a1 = a0 + k;
            float* a2 = a1 + k;
            float* a3 = a2 + k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += 16)
            {
                Vector256<float> b0 = Avx.LoadVector256(bp);
                Vector256<float> b1 = Avx.LoadVector256(bp + 8);
                Vector256<float> av = Vector256.Create(a0[p]);
                z0a = Fma.MultiplyAdd(av, b0, z0a); z0b = Fma.MultiplyAdd(av, b1, z0b);
                av = Vector256.Create(a1[p]);
                z1a = Fma.MultiplyAdd(av, b0, z1a); z1b = Fma.MultiplyAdd(av, b1, z1b);
                av = Vector256.Create(a2[p]);
                z2a = Fma.MultiplyAdd(av, b0, z2a); z2b = Fma.MultiplyAdd(av, b1, z2b);
                av = Vector256.Create(a3[p]);
                z3a = Fma.MultiplyAdd(av, b0, z3a); z3b = Fma.MultiplyAdd(av, b1, z3b);
            }
            float* cd = c + i * n + j0;
            Avx.Store(cd, z0a); Avx.Store(cd + 8, z0b); cd += n;
            Avx.Store(cd, z1a); Avx.Store(cd + 8, z1b); cd += n;
            Avx.Store(cd, z2a); Avx.Store(cd + 8, z2b); cd += n;
            Avx.Store(cd, z3a); Avx.Store(cd + 8, z3b);
            i += 4;
        }

        if (i + 2 <= m)
        {
            Vector256<float> z0a = bias0, z0b = bias1;
            Vector256<float> z1a = bias0, z1b = bias1;
            float* a0 = a + i * k;
            float* a1 = a0 + k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += 16)
            {
                Vector256<float> b0 = Avx.LoadVector256(bp);
                Vector256<float> b1 = Avx.LoadVector256(bp + 8);
                Vector256<float> av = Vector256.Create(a0[p]);
                z0a = Fma.MultiplyAdd(av, b0, z0a); z0b = Fma.MultiplyAdd(av, b1, z0b);
                av = Vector256.Create(a1[p]);
                z1a = Fma.MultiplyAdd(av, b0, z1a); z1b = Fma.MultiplyAdd(av, b1, z1b);
            }
            float* cd = c + i * n + j0;
            Avx.Store(cd, z0a); Avx.Store(cd + 8, z0b); cd += n;
            Avx.Store(cd, z1a); Avx.Store(cd + 8, z1b);
            i += 2;
        }

        if (i < m)
        {
            Vector256<float> z0a = bias0, z0b = bias1;
            float* a0 = a + i * k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += 16)
            {
                Vector256<float> av = Vector256.Create(a0[p]);
                z0a = Fma.MultiplyAdd(av, Avx.LoadVector256(bp), z0a);
                z0b = Fma.MultiplyAdd(av, Avx.LoadVector256(bp + 8), z0b);
            }
            float* cd = c + i * n + j0;
            Avx.Store(cd, z0a); Avx.Store(cd + 8, z0b);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Kernel256_16_NoFma(float* a, float* c, float* panel, float* bias, int m, int k, int n, int j0)
    {
        Vector256<float> bias0 = bias is null ? Vector256<float>.Zero : Avx.LoadVector256(bias);
        Vector256<float> bias1 = bias is null ? Vector256<float>.Zero : Avx.LoadVector256(bias + 8);
        int i = 0;
        for (; i + 4 <= m; i += 4)
        {
            Vector256<float> z0a = bias0, z0b = bias1;
            Vector256<float> z1a = bias0, z1b = bias1;
            Vector256<float> z2a = bias0, z2b = bias1;
            Vector256<float> z3a = bias0, z3b = bias1;
            float* a0 = a + i * k, a1 = a0 + k, a2 = a1 + k, a3 = a2 + k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += 16)
            {
                Vector256<float> b0 = Avx.LoadVector256(bp);
                Vector256<float> b1 = Avx.LoadVector256(bp + 8);
                Vector256<float> av = Vector256.Create(a0[p]);
                z0a = Avx.Add(Avx.Multiply(av, b0), z0a); z0b = Avx.Add(Avx.Multiply(av, b1), z0b);
                av = Vector256.Create(a1[p]);
                z1a = Avx.Add(Avx.Multiply(av, b0), z1a); z1b = Avx.Add(Avx.Multiply(av, b1), z1b);
                av = Vector256.Create(a2[p]);
                z2a = Avx.Add(Avx.Multiply(av, b0), z2a); z2b = Avx.Add(Avx.Multiply(av, b1), z2b);
                av = Vector256.Create(a3[p]);
                z3a = Avx.Add(Avx.Multiply(av, b0), z3a); z3b = Avx.Add(Avx.Multiply(av, b1), z3b);
            }
            float* cd = c + i * n + j0;
            Avx.Store(cd, z0a); Avx.Store(cd + 8, z0b); cd += n;
            Avx.Store(cd, z1a); Avx.Store(cd + 8, z1b); cd += n;
            Avx.Store(cd, z2a); Avx.Store(cd + 8, z2b); cd += n;
            Avx.Store(cd, z3a); Avx.Store(cd + 8, z3b);
        }
        for (; i < m; i++)
        {
            Vector256<float> z0a = bias0, z0b = bias1;
            float* a0 = a + i * k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += 16)
            {
                Vector256<float> av = Vector256.Create(a0[p]);
                z0a = Avx.Add(Avx.Multiply(av, Avx.LoadVector256(bp)), z0a);
                z0b = Avx.Add(Avx.Multiply(av, Avx.LoadVector256(bp + 8)), z0b);
            }
            float* cd = c + i * n + j0;
            Avx.Store(cd, z0a); Avx.Store(cd + 8, z0b);
        }
    }

    // ==================== AVX2 6x8 / 4x8 / 1x8 ====================

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Kernel256_8_Fma(float* a, float* c, float* panel, float* bias, int m, int k, int n, int j0, int panelStride)
    {
        Vector256<float> bias0 = bias is null ? Vector256<float>.Zero : Avx.LoadVector256(bias);
        int i = 0;
        for (; i + 6 <= m; i += 6)
        {
            Vector256<float> z0 = bias0, z1 = bias0, z2 = bias0, z3 = bias0, z4 = bias0, z5 = bias0;
            float* a0 = a + i * k, a1 = a0 + k, a2 = a1 + k, a3 = a2 + k, a4 = a3 + k, a5 = a4 + k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += panelStride)
            {
                Vector256<float> bv = Avx.LoadVector256(bp);
                z0 = Fma.MultiplyAdd(Vector256.Create(a0[p]), bv, z0);
                z1 = Fma.MultiplyAdd(Vector256.Create(a1[p]), bv, z1);
                z2 = Fma.MultiplyAdd(Vector256.Create(a2[p]), bv, z2);
                z3 = Fma.MultiplyAdd(Vector256.Create(a3[p]), bv, z3);
                z4 = Fma.MultiplyAdd(Vector256.Create(a4[p]), bv, z4);
                z5 = Fma.MultiplyAdd(Vector256.Create(a5[p]), bv, z5);
            }
            float* cd = c + i * n + j0;
            Avx.Store(cd, z0); cd += n;
            Avx.Store(cd, z1); cd += n;
            Avx.Store(cd, z2); cd += n;
            Avx.Store(cd, z3); cd += n;
            Avx.Store(cd, z4); cd += n;
            Avx.Store(cd, z5);
        }
        for (; i < m; i++)
        {
            Vector256<float> z0 = bias0;
            float* a0 = a + i * k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += panelStride)
                z0 = Fma.MultiplyAdd(Vector256.Create(a0[p]), Avx.LoadVector256(bp), z0);
            Avx.Store(c + i * n + j0, z0);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Kernel256_8_NoFma(float* a, float* c, float* panel, float* bias, int m, int k, int n, int j0, int panelStride)
    {
        Vector256<float> bias0 = bias is null ? Vector256<float>.Zero : Avx.LoadVector256(bias);
        int i = 0;
        for (; i + 4 <= m; i += 4)
        {
            Vector256<float> z0 = bias0, z1 = bias0, z2 = bias0, z3 = bias0;
            float* a0 = a + i * k, a1 = a0 + k, a2 = a1 + k, a3 = a2 + k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += panelStride)
            {
                Vector256<float> bv = Avx.LoadVector256(bp);
                z0 = Avx.Add(Avx.Multiply(Vector256.Create(a0[p]), bv), z0);
                z1 = Avx.Add(Avx.Multiply(Vector256.Create(a1[p]), bv), z1);
                z2 = Avx.Add(Avx.Multiply(Vector256.Create(a2[p]), bv), z2);
                z3 = Avx.Add(Avx.Multiply(Vector256.Create(a3[p]), bv), z3);
            }
            float* cd = c + i * n + j0;
            Avx.Store(cd, z0); cd += n;
            Avx.Store(cd, z1); cd += n;
            Avx.Store(cd, z2); cd += n;
            Avx.Store(cd, z3);
        }
        for (; i < m; i++)
        {
            Vector256<float> z0 = bias0;
            float* a0 = a + i * k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += panelStride)
                z0 = Avx.Add(Avx.Multiply(Vector256.Create(a0[p]), Avx.LoadVector256(bp)), z0);
            Avx.Store(c + i * n + j0, z0);
        }
    }

    // ==================== AVX-512 8x16 / 4x16 / 1x16 ====================

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Kernel512_16(float* a, float* c, float* panel, float* bias, int m, int k, int n, int j0)
    {
        Vector512<float> bias0 = bias is null ? Vector512<float>.Zero : Avx512F.LoadVector512(bias);
        int i = 0;
        for (; i + 8 <= m; i += 8)
        {
            Vector512<float> z0 = bias0, z1 = bias0, z2 = bias0, z3 = bias0;
            Vector512<float> z4 = bias0, z5 = bias0, z6 = bias0, z7 = bias0;
            float* a0 = a + i * k, a1 = a0 + k, a2 = a1 + k, a3 = a2 + k;
            float* a4 = a3 + k, a5 = a4 + k, a6 = a5 + k, a7 = a6 + k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += 16)
            {
                Vector512<float> bv = Avx512F.LoadVector512(bp);
                z0 = Avx512F.FusedMultiplyAdd(Vector512.Create(a0[p]), bv, z0);
                z1 = Avx512F.FusedMultiplyAdd(Vector512.Create(a1[p]), bv, z1);
                z2 = Avx512F.FusedMultiplyAdd(Vector512.Create(a2[p]), bv, z2);
                z3 = Avx512F.FusedMultiplyAdd(Vector512.Create(a3[p]), bv, z3);
                z4 = Avx512F.FusedMultiplyAdd(Vector512.Create(a4[p]), bv, z4);
                z5 = Avx512F.FusedMultiplyAdd(Vector512.Create(a5[p]), bv, z5);
                z6 = Avx512F.FusedMultiplyAdd(Vector512.Create(a6[p]), bv, z6);
                z7 = Avx512F.FusedMultiplyAdd(Vector512.Create(a7[p]), bv, z7);
            }
            float* cd = c + i * n + j0;
            Avx512F.Store(cd, z0); cd += n;
            Avx512F.Store(cd, z1); cd += n;
            Avx512F.Store(cd, z2); cd += n;
            Avx512F.Store(cd, z3); cd += n;
            Avx512F.Store(cd, z4); cd += n;
            Avx512F.Store(cd, z5); cd += n;
            Avx512F.Store(cd, z6); cd += n;
            Avx512F.Store(cd, z7);
        }
        for (; i + 4 <= m; i += 4)
        {
            Vector512<float> z0 = bias0, z1 = bias0, z2 = bias0, z3 = bias0;
            float* a0 = a + i * k, a1 = a0 + k, a2 = a1 + k, a3 = a2 + k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += 16)
            {
                Vector512<float> bv = Avx512F.LoadVector512(bp);
                z0 = Avx512F.FusedMultiplyAdd(Vector512.Create(a0[p]), bv, z0);
                z1 = Avx512F.FusedMultiplyAdd(Vector512.Create(a1[p]), bv, z1);
                z2 = Avx512F.FusedMultiplyAdd(Vector512.Create(a2[p]), bv, z2);
                z3 = Avx512F.FusedMultiplyAdd(Vector512.Create(a3[p]), bv, z3);
            }
            float* cd = c + i * n + j0;
            Avx512F.Store(cd, z0); cd += n;
            Avx512F.Store(cd, z1); cd += n;
            Avx512F.Store(cd, z2); cd += n;
            Avx512F.Store(cd, z3);
        }
        for (; i < m; i++)
        {
            Vector512<float> z0 = bias0;
            float* a0 = a + i * k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += 16)
                z0 = Avx512F.FusedMultiplyAdd(Vector512.Create(a0[p]), Avx512F.LoadVector512(bp), z0);
            Avx512F.Store(c + i * n + j0, z0);
        }
    }

    // ==================== Vector128 4x8 / 1x8 (WASM PackedSimd & ARM64 NEON) ====================

    static void MultiplyPacked128(ReadOnlySpan<float> a, ReadOnlySpan<float> bRows, Span<float> c, int m, int k, int n, float[]? bias)
    {
        const int nr = Nr8;
        float[] panel = ArrayPool<float>.Shared.Rent(k * nr);
        try
        {
            fixed (float* aPtr = a)
            fixed (float* cPtr = c)
            fixed (float* pPtr = panel)
            fixed (float* bPtr = bias)
            {
                for (int j0 = 0; j0 < n; j0 += nr)
                {
                    int width = Math.Min(nr, n - j0);
                    PackRows(bRows, panel, j0, width, k, nr);
                    float* bCol = bPtr is null ? null : bPtr + j0;
                    if (width == nr)
                        Kernel128_8(aPtr, cPtr, pPtr, bCol, m, k, n, j0, nr);
                    else
                        KernelScalar(aPtr, cPtr, pPtr, bCol, m, k, n, j0, width, nr, 0);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(panel);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Kernel128_8(float* a, float* c, float* panel, float* bias, int m, int k, int n, int j0, int panelStride)
    {
        Vector128<float> bias0 = bias is null ? Vector128<float>.Zero : Vector128.Load(bias);
        Vector128<float> bias1 = bias is null ? Vector128<float>.Zero : Vector128.Load(bias + 4);
        int i = 0;
        for (; i + 4 <= m; i += 4)
        {
            Vector128<float> z0a = bias0, z0b = bias1;
            Vector128<float> z1a = bias0, z1b = bias1;
            Vector128<float> z2a = bias0, z2b = bias1;
            Vector128<float> z3a = bias0, z3b = bias1;
            float* a0 = a + i * k, a1 = a0 + k, a2 = a1 + k, a3 = a2 + k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += panelStride)
            {
                Vector128<float> b0 = Vector128.Load(bp);
                Vector128<float> b1 = Vector128.Load(bp + 4);
                Vector128<float> av = Vector128.Create(a0[p]);
                z0a += av * b0; z0b += av * b1;
                av = Vector128.Create(a1[p]);
                z1a += av * b0; z1b += av * b1;
                av = Vector128.Create(a2[p]);
                z2a += av * b0; z2b += av * b1;
                av = Vector128.Create(a3[p]);
                z3a += av * b0; z3b += av * b1;
            }
            float* cd = c + i * n + j0;
            z0a.Store(cd); z0b.Store(cd + 4); cd += n;
            z1a.Store(cd); z1b.Store(cd + 4); cd += n;
            z2a.Store(cd); z2b.Store(cd + 4); cd += n;
            z3a.Store(cd); z3b.Store(cd + 4);
        }
        for (; i < m; i++)
        {
            Vector128<float> z0a = bias0, z0b = bias1;
            float* a0 = a + i * k;
            float* bp = panel;
            for (int p = 0; p < k; p++, bp += panelStride)
            {
                Vector128<float> av = Vector128.Create(a0[p]);
                z0a += av * Vector128.Load(bp);
                z0b += av * Vector128.Load(bp + 4);
            }
            float* cd = c + i * n + j0;
            z0a.Store(cd); z0b.Store(cd + 4);
        }
    }

    // ==================== Scalar tail & fallback ====================

    static void KernelScalar(float* a, float* c, float* panel, float* bias, int m, int k, int n, int j0, int width, int panelStride, int colOffset)
    {
        float* acc = stackalloc float[16];
        for (int i = 0; i < m; i++)
        {
            float* ai = a + i * k;
            float* ci = c + i * n + j0;
            if (bias is null)
            {
                for (int j = 0; j < width; j++) acc[j] = 0f;
            }
            else
            {
                for (int j = 0; j < width; j++) acc[j] = bias[j];
            }
            float* bp = panel + colOffset;
            for (int p = 0; p < k; p++, bp += panelStride)
            {
                float av = ai[p];
                for (int j = 0; j < width; j++)
                    acc[j] += av * bp[j];
            }
            for (int j = 0; j < width; j++) ci[j] = acc[j];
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
