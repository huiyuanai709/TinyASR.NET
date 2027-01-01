using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Wasm;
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
    readonly bool _isInt4;

    public QuantMatrix(int n, int k, int group, sbyte[] codes, float[] scales)
        : this(n, k, group, codes, scales, isInt4: false) { }

    QuantMatrix(int n, int k, int group, sbyte[] codes, float[] scales, bool isInt4)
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
        _isInt4 = isInt4;
    }

    public static QuantMatrix FromTzf(int rows, int cols, int rowStride, int bits, int group, ReadOnlySpan<byte> raw, ReadOnlySpan<float> scales)
    {
        if (group <= 0 || cols % group != 0)
            throw new ArgumentException("group must divide cols");
        sbyte[] codes = new sbyte[rows * cols];
        int ng = cols / group;
        float[] sc = new float[rows * ng];
        int scaleRowGroups = rowStride / group;
        if (rowStride == cols)
        {
            int total = rows * cols;
            if (bits == 8)
            {
                MemoryMarshal.Cast<byte, sbyte>(raw.Slice(0, total)).CopyTo(codes);
            }
            else
            {
                int pairs = total >> 1;
                ref byte rawRef = ref MemoryMarshal.GetReference(raw);
                ref sbyte dstRef = ref codes[0];
                for (int p = 0; p < pairs; p++)
                {
                    byte b = Unsafe.Add(ref rawRef, p);
                    Unsafe.Add(ref dstRef, p * 2) = (sbyte)((b & 15) - 8);
                    Unsafe.Add(ref dstRef, p * 2 + 1) = (sbyte)((b >> 4) - 8);
                }
                if ((total & 1) != 0)
                    codes[total - 1] = (sbyte)((raw[pairs] & 15) - 8);
            }
            scales.Slice(0, rows * ng).CopyTo(sc);
        }
        else
        {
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
        }
        return new QuantMatrix(rows, cols, group, codes, sc, isInt4: bits == 4);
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

        if (m == 0) return;

        int ng = K / Group;
        if (PackedSimd.IsSupported && (Group & 15) == 0)
        {
            GemmInt8PackedSimd(a, m, y, ng);
            return;
        }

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
                else if (width == PanelAvx2 && Vector128.IsHardwareAccelerated)
                    GemmPanel128(a, m, y, j0, panel, panelW);
                else
                    GemmPanelScalar(a, m, y, j0, width, panel, panelW, 0);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(panel);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void GemmInt8PackedSimd(ReadOnlySpan<float> a, int m, Span<float> y, int ng)
    {
        int k = K;
        int n = N;
        int group = Group;
        sbyte[] qa = ArrayPool<sbyte>.Shared.Rent(m * k);
        float[] sa = ArrayPool<float>.Shared.Rent(m * ng);
        try
        {
            // Quantize activations A (m x k) per group of 'group' columns into int8 (-127..127)
            ref float aRef = ref MemoryMarshal.GetReference(a);
            ref sbyte qaRef = ref qa[0];
            ref float saRef = ref sa[0];

            for (int i = 0; i < m; i++)
            {
                int rowA = i * k;
                int rowS = i * ng;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = rowA + g * group;
                    Vector128<float> vmax = Vector128<float>.Zero;
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<float> m0 = PackedSimd.Abs(Vector128.LoadUnsafe(ref aRef, (nuint)(c0 + p)));
                        Vector128<float> m1 = PackedSimd.Abs(Vector128.LoadUnsafe(ref aRef, (nuint)(c0 + p + 4)));
                        Vector128<float> m2 = PackedSimd.Abs(Vector128.LoadUnsafe(ref aRef, (nuint)(c0 + p + 8)));
                        Vector128<float> m3 = PackedSimd.Abs(Vector128.LoadUnsafe(ref aRef, (nuint)(c0 + p + 12)));
                        vmax = PackedSimd.PseudoMax(vmax, PackedSimd.PseudoMax(PackedSimd.PseudoMax(m0, m1), PackedSimd.PseudoMax(m2, m3)));
                    }
                    float maxAbs = MathF.Max(MathF.Max(vmax.GetElement(0), vmax.GetElement(1)), MathF.Max(vmax.GetElement(2), vmax.GetElement(3)));
                    if (maxAbs == 0f)
                    {
                        Unsafe.Add(ref saRef, rowS + g) = 0f;
                        qa.AsSpan(c0, group).Clear();
                        continue;
                    }
                    Unsafe.Add(ref saRef, rowS + g) = maxAbs * (1f / 127f);
                    Vector128<float> invV = Vector128.Create(127f / maxAbs);
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<int> q0 = PackedSimd.ConvertToInt32Saturate(PackedSimd.RoundToNearest(Vector128.LoadUnsafe(ref aRef, (nuint)(c0 + p)) * invV));
                        Vector128<int> q1 = PackedSimd.ConvertToInt32Saturate(PackedSimd.RoundToNearest(Vector128.LoadUnsafe(ref aRef, (nuint)(c0 + p + 4)) * invV));
                        Vector128<int> q2 = PackedSimd.ConvertToInt32Saturate(PackedSimd.RoundToNearest(Vector128.LoadUnsafe(ref aRef, (nuint)(c0 + p + 8)) * invV));
                        Vector128<int> q3 = PackedSimd.ConvertToInt32Saturate(PackedSimd.RoundToNearest(Vector128.LoadUnsafe(ref aRef, (nuint)(c0 + p + 12)) * invV));
                        Vector128<short> s0 = PackedSimd.ConvertNarrowingSaturateSigned(q0, q1);
                        Vector128<short> s1 = PackedSimd.ConvertNarrowingSaturateSigned(q2, q3);
                        PackedSimd.ConvertNarrowingSaturateSigned(s0, s1).StoreUnsafe(ref qaRef, (nuint)(c0 + p));
                    }
                }
            }

            ref sbyte wRef = ref _codes[0];
            ref float swRef = ref _scales[0];
            ref float yRef = ref MemoryMarshal.GetReference(y);

            int j0 = 0;
            for (; j0 <= n - 4; j0 += 4)
            {
                int wOff0 = j0 * k, wOff1 = (j0 + 1) * k, wOff2 = (j0 + 2) * k, wOff3 = (j0 + 3) * k;
                int sOff0 = j0 * ng, sOff1 = (j0 + 1) * ng, sOff2 = (j0 + 2) * ng, sOff3 = (j0 + 3) * ng;

                int i = 0;
                for (; i <= m - 2; i += 2)
                {
                    int aOff0 = i * k, aOff1 = (i + 1) * k;
                    int saOff0 = i * ng, saOff1 = (i + 1) * ng;
                    Vector128<float> f0 = Vector128<float>.Zero;
                    Vector128<float> f1 = Vector128<float>.Zero;

                    bool fastInt4 = _isInt4 && group <= 128;
                    for (int g = 0; g < ng; g++)
                    {
                        int c0 = g * group;
                        Vector128<int> d00, d01, d02, d03, d10, d11, d12, d13;
                        if (fastInt4)
                        {
                            // |a| <= 127, |w| <= 8 => |a*w| <= 1016; up to 16 steps of (lo+hi) = 32 products <= 32512 < 32767.
                            Vector128<short> s00 = Vector128<short>.Zero, s01 = Vector128<short>.Zero, s02 = Vector128<short>.Zero, s03 = Vector128<short>.Zero;
                            Vector128<short> s10 = Vector128<short>.Zero, s11 = Vector128<short>.Zero, s12 = Vector128<short>.Zero, s13 = Vector128<short>.Zero;
                            for (int p = 0; p < group; p += 16)
                            {
                                int cp = c0 + p;
                                Vector128<sbyte> va0 = Vector128.LoadUnsafe(ref qaRef, (nuint)(aOff0 + cp));
                                Vector128<sbyte> va1 = Vector128.LoadUnsafe(ref qaRef, (nuint)(aOff1 + cp));

                                Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff0 + cp));
                                s00 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                                s10 += PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw);

                                vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff1 + cp));
                                s01 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                                s11 += PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw);

                                vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff2 + cp));
                                s02 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                                s12 += PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw);

                                vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff3 + cp));
                                s03 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                                s13 += PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw);
                            }
                            d00 = PackedSimd.AddPairwiseWidening(s00); d01 = PackedSimd.AddPairwiseWidening(s01);
                            d02 = PackedSimd.AddPairwiseWidening(s02); d03 = PackedSimd.AddPairwiseWidening(s03);
                            d10 = PackedSimd.AddPairwiseWidening(s10); d11 = PackedSimd.AddPairwiseWidening(s11);
                            d12 = PackedSimd.AddPairwiseWidening(s12); d13 = PackedSimd.AddPairwiseWidening(s13);
                        }
                        else
                        {
                            d00 = Vector128<int>.Zero; d01 = Vector128<int>.Zero; d02 = Vector128<int>.Zero; d03 = Vector128<int>.Zero;
                            d10 = Vector128<int>.Zero; d11 = Vector128<int>.Zero; d12 = Vector128<int>.Zero; d13 = Vector128<int>.Zero;
                            for (int p = 0; p < group; p += 16)
                            {
                                int cp = c0 + p;
                                Vector128<sbyte> va0 = Vector128.LoadUnsafe(ref qaRef, (nuint)(aOff0 + cp));
                                Vector128<sbyte> va1 = Vector128.LoadUnsafe(ref qaRef, (nuint)(aOff1 + cp));

                                Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff0 + cp));
                                d00 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                                d10 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw));

                                vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff1 + cp));
                                d01 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                                d11 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw));

                                vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff2 + cp));
                                d02 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                                d12 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw));

                                vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff3 + cp));
                                d03 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                                d13 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw));
                            }
                        }

                        Vector128<float> sw = Vector128.Create(
                            Unsafe.Add(ref swRef, sOff0 + g),
                            Unsafe.Add(ref swRef, sOff1 + g),
                            Unsafe.Add(ref swRef, sOff2 + g),
                            Unsafe.Add(ref swRef, sOff3 + g));
                        Vector128<int> sum0 = Vector128.Create(Vector128.Sum(d00), Vector128.Sum(d01), Vector128.Sum(d02), Vector128.Sum(d03));
                        Vector128<int> sum1 = Vector128.Create(Vector128.Sum(d10), Vector128.Sum(d11), Vector128.Sum(d12), Vector128.Sum(d13));
                        f0 += PackedSimd.ConvertToSingle(sum0) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff0 + g)));
                        f1 += PackedSimd.ConvertToSingle(sum1) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff1 + g)));
                    }

                    ref float y0 = ref Unsafe.Add(ref yRef, i * n + j0);
                    (Vector128.LoadUnsafe(ref y0) + f0).StoreUnsafe(ref y0);
                    ref float y1 = ref Unsafe.Add(ref yRef, (i + 1) * n + j0);
                    (Vector128.LoadUnsafe(ref y1) + f1).StoreUnsafe(ref y1);
                }

                for (; i < m; i++)
                {
                    int aOff0 = i * k;
                    int saOff0 = i * ng;
                    Vector128<float> f0 = Vector128<float>.Zero;

                    for (int g = 0; g < ng; g++)
                    {
                        int c0 = g * group;
                        Vector128<int> d00 = Vector128<int>.Zero, d01 = Vector128<int>.Zero, d02 = Vector128<int>.Zero, d03 = Vector128<int>.Zero;

                        for (int p = 0; p < group; p += 16)
                        {
                            int cp = c0 + p;
                            Vector128<sbyte> va0 = Vector128.LoadUnsafe(ref qaRef, (nuint)(aOff0 + cp));

                            Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff0 + cp));
                            d00 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));

                            vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff1 + cp));
                            d01 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));

                            vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff2 + cp));
                            d02 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));

                            vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff3 + cp));
                            d03 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                        }

                        Vector128<float> sw = Vector128.Create(
                            Unsafe.Add(ref swRef, sOff0 + g),
                            Unsafe.Add(ref swRef, sOff1 + g),
                            Unsafe.Add(ref swRef, sOff2 + g),
                            Unsafe.Add(ref swRef, sOff3 + g));
                        Vector128<int> sum0 = Vector128.Create(Vector128.Sum(d00), Vector128.Sum(d01), Vector128.Sum(d02), Vector128.Sum(d03));
                        f0 += PackedSimd.ConvertToSingle(sum0) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff0 + g)));
                    }

                    ref float y0 = ref Unsafe.Add(ref yRef, i * n + j0);
                    (Vector128.LoadUnsafe(ref y0) + f0).StoreUnsafe(ref y0);
                }
            }

            for (; j0 < n; j0++)
            {
                int wOff = j0 * k;
                int sOff = j0 * ng;
                for (int i = 0; i < m; i++)
                {
                    int aOff = i * k;
                    int saOff = i * ng;
                    float sum = 0f;
                    for (int g = 0; g < ng; g++)
                    {
                        int c0 = g * group;
                        Vector128<int> d = Vector128<int>.Zero;
                        for (int p = 0; p < group; p += 16)
                        {
                            int cp = c0 + p;
                            Vector128<sbyte> va = Vector128.LoadUnsafe(ref qaRef, (nuint)(aOff + cp));
                            Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff + cp));
                            d += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                        }
                        sum += Vector128.Sum(d) * (Unsafe.Add(ref saRef, saOff + g) * Unsafe.Add(ref swRef, sOff + g));
                    }
                    Unsafe.Add(ref yRef, i * n + j0) += sum;
                }
            }
        }
        finally
        {
            ArrayPool<sbyte>.Shared.Return(qa);
            ArrayPool<float>.Shared.Return(sa);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void GemmPanel128(ReadOnlySpan<float> a, int m, Span<float> y, int j0, float[] panel, int panelStride)
    {
        ref float aBase = ref MemoryMarshal.GetReference(a);
        ref float pBase = ref panel[0];
        ref float yBase = ref MemoryMarshal.GetReference(y);
        int k = K;
        int n = N;
        int i = 0;
        for (; i <= m - 4; i += 4)
        {
            Vector128<float> z0a = Vector128<float>.Zero, z0b = Vector128<float>.Zero;
            Vector128<float> z1a = Vector128<float>.Zero, z1b = Vector128<float>.Zero;
            Vector128<float> z2a = Vector128<float>.Zero, z2b = Vector128<float>.Zero;
            Vector128<float> z3a = Vector128<float>.Zero, z3b = Vector128<float>.Zero;
            int r0 = i * k, r1 = (i + 1) * k, r2 = (i + 2) * k, r3 = (i + 3) * k;
            for (int p = 0; p < k; p++)
            {
                ref float bp = ref Unsafe.Add(ref pBase, p * panelStride);
                Vector128<float> b0 = Vector128.LoadUnsafe(ref bp);
                Vector128<float> b1 = Vector128.LoadUnsafe(ref Unsafe.Add(ref bp, 4));
                Vector128<float> a0 = Vector128.Create(Unsafe.Add(ref aBase, r0 + p));
                z0a += a0 * b0; z0b += a0 * b1;
                Vector128<float> a1 = Vector128.Create(Unsafe.Add(ref aBase, r1 + p));
                z1a += a1 * b0; z1b += a1 * b1;
                Vector128<float> a2 = Vector128.Create(Unsafe.Add(ref aBase, r2 + p));
                z2a += a2 * b0; z2b += a2 * b1;
                Vector128<float> a3 = Vector128.Create(Unsafe.Add(ref aBase, r3 + p));
                z3a += a3 * b0; z3b += a3 * b1;
            }
            AddStore128Pair(ref yBase, i, j0, n, z0a, z0b);
            AddStore128Pair(ref yBase, i + 1, j0, n, z1a, z1b);
            AddStore128Pair(ref yBase, i + 2, j0, n, z2a, z2b);
            AddStore128Pair(ref yBase, i + 3, j0, n, z3a, z3b);
        }
        for (; i < m; i++)
        {
            Vector128<float> z0a = Vector128<float>.Zero, z0b = Vector128<float>.Zero;
            int r0 = i * k;
            for (int p = 0; p < k; p++)
            {
                ref float bp = ref Unsafe.Add(ref pBase, p * panelStride);
                Vector128<float> a0 = Vector128.Create(Unsafe.Add(ref aBase, r0 + p));
                z0a += a0 * Vector128.LoadUnsafe(ref bp);
                z0b += a0 * Vector128.LoadUnsafe(ref Unsafe.Add(ref bp, 4));
            }
            AddStore128Pair(ref yBase, i, j0, n, z0a, z0b);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void AddStore128Pair(ref float yBase, int row, int j0, int n, Vector128<float> za, Vector128<float> zb)
    {
        ref float d0 = ref Unsafe.Add(ref yBase, row * n + j0);
        (Vector128.LoadUnsafe(ref d0) + za).StoreUnsafe(ref d0);
        ref float d1 = ref Unsafe.Add(ref d0, 4);
        (Vector128.LoadUnsafe(ref d1) + zb).StoreUnsafe(ref d1);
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

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void DequantPanel(float[] panel, int j0, int width, int ng, int panelStride)
    {
        int group = Group;
        // Contiguous dequant per output column, then transpose into K x panelStride panel.
        float[] cols = ArrayPool<float>.Shared.Rent(K * width);
        try
        {
            for (int j = 0; j < width; j++)
            {
                int src = j0 + j;
                Span<float> col = cols.AsSpan(j * K, K);
                int codeRow = src * K;
                int scaleRow = src * ng;
                for (int g = 0; g < ng; g++)
                {
                    float scale = _scales[scaleRow + g];
                    int c0 = g * group;
                    int p = 0;
                    ref sbyte code0 = ref _codes[codeRow + c0];
                    if (Avx2.IsSupported && group >= 8)
                    {
                        Vector256<float> sv = Vector256.Create(scale);
                        for (; p <= group - 8; p += 8)
                        {
                            Vector128<sbyte> vb = Vector128.LoadUnsafe(ref Unsafe.Add(ref code0, p));
                            Vector256<float> vf = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(vb));
                            Avx.Multiply(vf, sv).StoreUnsafe(ref col[c0 + p]);
                        }
                    }
                    else if (Vector128.IsHardwareAccelerated && group >= 16)
                    {
                        Vector128<float> sv = Vector128.Create(scale);
                        for (; p <= group - 16; p += 16)
                        {
                            Vector128<sbyte> vb = Vector128.LoadUnsafe(ref Unsafe.Add(ref code0, p));
                            (Vector128<short> lo16, Vector128<short> hi16) = Vector128.Widen(vb);
                            (Vector128<int> i0, Vector128<int> i1) = Vector128.Widen(lo16);
                            (Vector128<int> i2, Vector128<int> i3) = Vector128.Widen(hi16);
                            (Vector128.ConvertToSingle(i0) * sv).StoreUnsafe(ref col[c0 + p]);
                            (Vector128.ConvertToSingle(i1) * sv).StoreUnsafe(ref col[c0 + p + 4]);
                            (Vector128.ConvertToSingle(i2) * sv).StoreUnsafe(ref col[c0 + p + 8]);
                            (Vector128.ConvertToSingle(i3) * sv).StoreUnsafe(ref col[c0 + p + 12]);
                        }
                    }
                    for (; p < group; p++)
                        col[c0 + p] = Unsafe.Add(ref code0, p) * scale;
                }
            }

            // Transpose width x K -> panel (K x panelStride, first 'width' columns).
            int r = 0;
            if (Avx.IsSupported && width >= 8)
            {
                for (; r <= width - 8; r += 8)
                {
                    int c = 0;
                    for (; c <= K - 8; c += 8)
                        Transpose8x8ToPanel(cols, panel, width, K, panelStride, r, c);
                    for (; c < K; c++)
                    {
                        for (int rr = 0; rr < 8; rr++)
                            panel[c * panelStride + (r + rr)] = cols[(r + rr) * K + c];
                    }
                }
            }
            for (; r < width; r++)
            {
                ReadOnlySpan<float> col = cols.AsSpan(r * K, K);
                for (int c = 0; c < K; c++)
                    panel[c * panelStride + r] = col[c];
            }

            if (width < panelStride)
            {
                for (int j = width; j < panelStride; j++)
                    for (int p = 0; p < K; p++)
                        panel[p * panelStride + j] = 0;
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(cols);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Transpose8x8ToPanel(float[] cols, float[] panel, int width, int k, int panelStride, int r0, int c0)
    {
        Vector256<float> r0v = Vector256.LoadUnsafe(ref cols[r0 * k + c0]);
        Vector256<float> r1v = Vector256.LoadUnsafe(ref cols[(r0 + 1) * k + c0]);
        Vector256<float> r2v = Vector256.LoadUnsafe(ref cols[(r0 + 2) * k + c0]);
        Vector256<float> r3v = Vector256.LoadUnsafe(ref cols[(r0 + 3) * k + c0]);
        Vector256<float> r4v = Vector256.LoadUnsafe(ref cols[(r0 + 4) * k + c0]);
        Vector256<float> r5v = Vector256.LoadUnsafe(ref cols[(r0 + 5) * k + c0]);
        Vector256<float> r6v = Vector256.LoadUnsafe(ref cols[(r0 + 6) * k + c0]);
        Vector256<float> r7v = Vector256.LoadUnsafe(ref cols[(r0 + 7) * k + c0]);

        Vector256<float> t0 = Avx.UnpackLow(r0v, r1v);
        Vector256<float> t1 = Avx.UnpackHigh(r0v, r1v);
        Vector256<float> t2 = Avx.UnpackLow(r2v, r3v);
        Vector256<float> t3 = Avx.UnpackHigh(r2v, r3v);
        Vector256<float> t4 = Avx.UnpackLow(r4v, r5v);
        Vector256<float> t5 = Avx.UnpackHigh(r4v, r5v);
        Vector256<float> t6 = Avx.UnpackLow(r6v, r7v);
        Vector256<float> t7 = Avx.UnpackHigh(r6v, r7v);

        Vector256<float> s0 = Avx.Shuffle(t0, t2, 0x44);
        Vector256<float> s1 = Avx.Shuffle(t0, t2, 0xEE);
        Vector256<float> s2 = Avx.Shuffle(t1, t3, 0x44);
        Vector256<float> s3 = Avx.Shuffle(t1, t3, 0xEE);
        Vector256<float> s4 = Avx.Shuffle(t4, t6, 0x44);
        Vector256<float> s5 = Avx.Shuffle(t4, t6, 0xEE);
        Vector256<float> s6 = Avx.Shuffle(t5, t7, 0x44);
        Vector256<float> s7 = Avx.Shuffle(t5, t7, 0xEE);

        Vector256<float> o0 = Avx.Permute2x128(s0, s4, 0x20);
        Vector256<float> o1 = Avx.Permute2x128(s1, s5, 0x20);
        Vector256<float> o2 = Avx.Permute2x128(s2, s6, 0x20);
        Vector256<float> o3 = Avx.Permute2x128(s3, s7, 0x20);
        Vector256<float> o4 = Avx.Permute2x128(s0, s4, 0x31);
        Vector256<float> o5 = Avx.Permute2x128(s1, s5, 0x31);
        Vector256<float> o6 = Avx.Permute2x128(s2, s6, 0x31);
        Vector256<float> o7 = Avx.Permute2x128(s3, s7, 0x31);

        ref float d = ref panel[0];
        o0.StoreUnsafe(ref d, (nuint)((c0 + 0) * panelStride + r0));
        o1.StoreUnsafe(ref d, (nuint)((c0 + 1) * panelStride + r0));
        o2.StoreUnsafe(ref d, (nuint)((c0 + 2) * panelStride + r0));
        o3.StoreUnsafe(ref d, (nuint)((c0 + 3) * panelStride + r0));
        o4.StoreUnsafe(ref d, (nuint)((c0 + 4) * panelStride + r0));
        o5.StoreUnsafe(ref d, (nuint)((c0 + 5) * panelStride + r0));
        o6.StoreUnsafe(ref d, (nuint)((c0 + 6) * panelStride + r0));
        o7.StoreUnsafe(ref d, (nuint)((c0 + 7) * panelStride + r0));
    }

public QuantMatrix PermuteColumns(Func<int, int> perm)
    {
        sbyte[] codes = new sbyte[N * K];
        for (int j = 0; j < N; j++)
            for (int p = 0; p < K; p++)
                codes[j * K + p] = _codes[j * K + perm(p)];
        return new QuantMatrix(N, K, Group, codes, (float[])_scales.Clone(), _isInt4);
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
        return new QuantMatrix(n, K, Group, codes, scales, _isInt4);
    }
}
