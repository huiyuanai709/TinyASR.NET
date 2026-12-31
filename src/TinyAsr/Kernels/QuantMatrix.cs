using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TinyAsr.Kernels;

/// <summary>
/// Row-major integer weights (n x k) with one scale per group of columns.
/// Int4 codes are expanded to int8 in -8..7 at load. GEMM dequantizes a panel of
/// outputs once per Apply and reuses it across input rows (Magika / SimdPaddleOCR style),
/// with AVX2/FMA (and AVX-512 when available) broadcast-FMA microkernels.
/// </summary>
public sealed class QuantMatrix
{
    const int PanelAvx2 = 8;
    const int PanelAvx512 = 16;
    const int Mr = 8;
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
        bool use512 = Avx512F.IsSupported && N >= PanelAvx512;
        int panelW = use512 ? PanelAvx512 : PanelAvx2;
        float[] panel = ArrayPool<float>.Shared.Rent(K * panelW);
        try
        {
            bool avx2 = Avx2.IsSupported;
            bool fma = Fma.IsSupported;
            for (int j0 = 0; j0 < N; j0 += panelW)
            {
                int width = Math.Min(panelW, N - j0);
                DequantPanel(panel, j0, width, ng, panelW);

                if (width == PanelAvx512 && use512)
                    GemmPanelAvx512(a, m, y, j0, panel);
                else if (width >= PanelAvx2 && avx2)
                {
                    if (width == panelW || width == PanelAvx2)
                        GemmPanelAvx2(a, m, y, j0, panel, fma, panelW, Math.Min(width, PanelAvx2));
                    else
                    {
                        // width in (8, 16): AVX2 on first 8, scalar on rem using same panel stride
                        GemmPanelAvx2(a, m, y, j0, panel, fma, panelW, PanelAvx2);
                        GemmPanelScalar(a, m, y, j0 + PanelAvx2, width - PanelAvx2, panel, panelW, PanelAvx2);
                    }
                }
                else
                    GemmPanelScalar(a, m, y, j0, width, panel, panelW, 0);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(panel);
        }
    }

    void GemmPanelAvx2(ReadOnlySpan<float> a, int m, Span<float> y, int j0, float[] panel, bool fma, int panelStride, int width)
    {
        // width is 8 for full Vector256 store; if somehow less, fall back.
        if (width < PanelAvx2)
        {
            GemmPanelScalar(a, m, y, j0, width, panel, panelStride, 0);
            return;
        }
        int i = 0;
        for (; i + Mr <= m; i += Mr)
            KernelAvx2_Mx8(a, i, Mr, y, j0, panel, fma, panelStride);
        for (; i + 4 <= m; i += 4)
            KernelAvx2_Mx8(a, i, 4, y, j0, panel, fma, panelStride);
        for (; i < m; i++)
            KernelAvx2_Mx8(a, i, 1, y, j0, panel, fma, panelStride);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void KernelAvx2_Mx8(ReadOnlySpan<float> a, int i0, int rows, Span<float> y, int j0, float[] panel, bool fma, int panelStride)
    {
        Vector256<float> z0 = Vector256<float>.Zero, z1 = Vector256<float>.Zero, z2 = Vector256<float>.Zero, z3 = Vector256<float>.Zero;
        Vector256<float> z4 = Vector256<float>.Zero, z5 = Vector256<float>.Zero, z6 = Vector256<float>.Zero, z7 = Vector256<float>.Zero;

        ref float aBase = ref MemoryMarshal.GetReference(a);
        ref float pBase = ref panel[0];
        int k = K;

        for (int p = 0; p < k; p++)
        {
            Vector256<float> bv = Vector256.LoadUnsafe(ref Unsafe.Add(ref pBase, p * panelStride));
            if (rows > 0) z0 = Madd(Vector256.Create(Unsafe.Add(ref aBase, i0 * k + p)), bv, z0, fma);
            if (rows > 1) z1 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 1) * k + p)), bv, z1, fma);
            if (rows > 2) z2 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 2) * k + p)), bv, z2, fma);
            if (rows > 3) z3 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 3) * k + p)), bv, z3, fma);
            if (rows > 4) z4 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 4) * k + p)), bv, z4, fma);
            if (rows > 5) z5 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 5) * k + p)), bv, z5, fma);
            if (rows > 6) z6 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 6) * k + p)), bv, z6, fma);
            if (rows > 7) z7 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 7) * k + p)), bv, z7, fma);
        }

        AddStore256(y, i0 + 0, j0, z0);
        if (rows > 1) AddStore256(y, i0 + 1, j0, z1);
        if (rows > 2) AddStore256(y, i0 + 2, j0, z2);
        if (rows > 3) AddStore256(y, i0 + 3, j0, z3);
        if (rows > 4) AddStore256(y, i0 + 4, j0, z4);
        if (rows > 5) AddStore256(y, i0 + 5, j0, z5);
        if (rows > 6) AddStore256(y, i0 + 6, j0, z6);
        if (rows > 7) AddStore256(y, i0 + 7, j0, z7);
    }

    void GemmPanelAvx512(ReadOnlySpan<float> a, int m, Span<float> y, int j0, float[] panel)
    {
        int i = 0;
        for (; i + Mr <= m; i += Mr)
            KernelAvx512_Mx16(a, i, Mr, y, j0, panel);
        for (; i + 4 <= m; i += 4)
            KernelAvx512_Mx16(a, i, 4, y, j0, panel);
        for (; i < m; i++)
            KernelAvx512_Mx16(a, i, 1, y, j0, panel);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void KernelAvx512_Mx16(ReadOnlySpan<float> a, int i0, int rows, Span<float> y, int j0, float[] panel)
    {
        Vector512<float> z0 = Vector512<float>.Zero, z1 = Vector512<float>.Zero, z2 = Vector512<float>.Zero, z3 = Vector512<float>.Zero;
        Vector512<float> z4 = Vector512<float>.Zero, z5 = Vector512<float>.Zero, z6 = Vector512<float>.Zero, z7 = Vector512<float>.Zero;
        ref float aBase = ref MemoryMarshal.GetReference(a);
        ref float pBase = ref panel[0];
        int k = K;
        const int ps = PanelAvx512;
        for (int p = 0; p < k; p++)
        {
            Vector512<float> bv = Vector512.LoadUnsafe(ref Unsafe.Add(ref pBase, p * ps));
            if (rows > 0) z0 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, i0 * k + p)), bv, z0);
            if (rows > 1) z1 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 1) * k + p)), bv, z1);
            if (rows > 2) z2 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 2) * k + p)), bv, z2);
            if (rows > 3) z3 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 3) * k + p)), bv, z3);
            if (rows > 4) z4 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 4) * k + p)), bv, z4);
            if (rows > 5) z5 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 5) * k + p)), bv, z5);
            if (rows > 6) z6 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 6) * k + p)), bv, z6);
            if (rows > 7) z7 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 7) * k + p)), bv, z7);
        }
        AddStore512(y, i0 + 0, j0, z0);
        if (rows > 1) AddStore512(y, i0 + 1, j0, z1);
        if (rows > 2) AddStore512(y, i0 + 2, j0, z2);
        if (rows > 3) AddStore512(y, i0 + 3, j0, z3);
        if (rows > 4) AddStore512(y, i0 + 4, j0, z4);
        if (rows > 5) AddStore512(y, i0 + 5, j0, z5);
        if (rows > 6) AddStore512(y, i0 + 6, j0, z6);
        if (rows > 7) AddStore512(y, i0 + 7, j0, z7);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector256<float> Madd(Vector256<float> a, Vector256<float> b, Vector256<float> c, bool fma)
        => fma ? Fma.MultiplyAdd(a, b, c) : Avx.Add(Avx.Multiply(a, b), c);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<float> Madd512(Vector512<float> a, Vector512<float> b, Vector512<float> c)
        => Avx512F.FusedMultiplyAdd(a, b, c);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    void AddStore256(Span<float> y, int row, int j0, Vector256<float> z)
    {
        ref float dst = ref y[row * N + j0];
        Avx.Add(Vector256.LoadUnsafe(ref dst), z).StoreUnsafe(ref dst);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    void AddStore512(Span<float> y, int row, int j0, Vector512<float> z)
    {
        ref float dst = ref y[row * N + j0];
        Avx512F.Add(Vector512.LoadUnsafe(ref dst), z).StoreUnsafe(ref dst);
    }

    /// <summary>Scalar panel GEMM. colOffset shifts into panel columns when finishing a partial AVX2 tile.</summary>
    void GemmPanelScalar(ReadOnlySpan<float> a, int m, Span<float> y, int j0, int width, float[] panel, int panelStride, int colOffset)
    {
        Span<float> acc = stackalloc float[PanelAvx512];
        for (int i = 0; i < m; i++)
        {
            ReadOnlySpan<float> ai = a.Slice(i * K, K);
            Span<float> yi = y.Slice(i * N + j0, width);
            acc.Clear();
            for (int p = 0; p < K; p++)
            {
                float av = ai[p];
                int baseP = p * panelStride + colOffset;
                for (int j = 0; j < width; j++)
                    acc[j] += av * panel[baseP + j];
            }
            for (int j = 0; j < width; j++) yi[j] += acc[j];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    void DequantPanel(float[] panel, int j0, int width, int ng, int panelStride)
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
                    panel[(c0 + p) * panelStride + j] = _codes[codeBase + p] * scale;
            }
        }
        if (width < panelStride)
        {
            for (int j = width; j < panelStride; j++)
                for (int p = 0; p < K; p++)
                    panel[p * panelStride + j] = 0;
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
