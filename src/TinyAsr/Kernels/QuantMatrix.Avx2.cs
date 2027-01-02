using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;

namespace TinyAsr.Kernels;

public sealed partial class QuantMatrix
{
    readonly byte[]? _avx2PackedU4;
    readonly sbyte[]? _avx2PackedCodes;

    /// <summary>
    /// Prepacks INT4 weights (shifted by +8 into 0..15 unsigned bytes) and scales into contiguous 4-row 32-byte panels for x64 AVX2:
    /// - packedU4: [panel t = j0/4][p/32][row 0..3 x 32 bytes], strictly sequential 128-byte strides.
    /// - packedScales: [panel t = j0/4][g][4 floats], ready for single Vector128.LoadUnsafe per group.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void PackAvx2Int4Panels(int n, int k, int group, sbyte[] codes, float[] scales, out byte[] packedU4, out float[] packedScales)
    {
        int nPanels = n >> 2;
        int ng = k / group;
        packedU4 = new byte[nPanels * k * 4];
        packedScales = new float[nPanels * ng * 4];

        ref sbyte srcW = ref codes[0];
        ref byte dstW = ref packedU4[0];
        ref float srcS = ref scales[0];
        ref float dstS = ref packedScales[0];
        Vector256<sbyte> bias8 = Vector256.Create((sbyte)8);

        for (int t = 0; t < nPanels; t++)
        {
            int j0 = t << 2;
            int w0 = j0 * k;
            int w1 = w0 + k;
            int w2 = w1 + k;
            int w3 = w2 + k;
            int dstOff = t * k * 4;
            for (int p = 0; p < k; p += 32)
            {
                Avx2.Add(Vector256.LoadUnsafe(ref srcW, (nuint)(w0 + p)), bias8).AsByte().StoreUnsafe(ref dstW, (nuint)dstOff);
                Avx2.Add(Vector256.LoadUnsafe(ref srcW, (nuint)(w1 + p)), bias8).AsByte().StoreUnsafe(ref dstW, (nuint)(dstOff + 32));
                Avx2.Add(Vector256.LoadUnsafe(ref srcW, (nuint)(w2 + p)), bias8).AsByte().StoreUnsafe(ref dstW, (nuint)(dstOff + 64));
                Avx2.Add(Vector256.LoadUnsafe(ref srcW, (nuint)(w3 + p)), bias8).AsByte().StoreUnsafe(ref dstW, (nuint)(dstOff + 96));
                dstOff += 128;
            }

            int s0 = j0 * ng;
            int s1 = s0 + ng;
            int s2 = s1 + ng;
            int s3 = s2 + ng;
            int dsOff = t * ng * 4;
            for (int g = 0; g < ng; g++)
            {
                Unsafe.Add(ref dstS, dsOff) = Unsafe.Add(ref srcS, s0 + g);
                Unsafe.Add(ref dstS, dsOff + 1) = Unsafe.Add(ref srcS, s1 + g);
                Unsafe.Add(ref dstS, dsOff + 2) = Unsafe.Add(ref srcS, s2 + g);
                Unsafe.Add(ref dstS, dsOff + 3) = Unsafe.Add(ref srcS, s3 + g);
                dsOff += 4;
            }
        }
    }

    /// <summary>
    /// Prepacks INT8 (or large-group INT4) weights and scales into contiguous 4-row 32-byte panels for x64 AVX2:
    /// - packedCodes: [panel t = j0/4][p/32][row 0..3 x 32 bytes], strictly sequential 128-byte strides.
    /// - packedScales: [panel t = j0/4][g][4 floats], ready for single Vector128.LoadUnsafe per group.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void PackAvx2Int8Panels(int n, int k, int group, sbyte[] codes, float[] scales, out sbyte[] packedCodes, out float[] packedScales)
    {
        int nPanels = n >> 2;
        int ng = k / group;
        packedCodes = new sbyte[nPanels * k * 4];
        packedScales = new float[nPanels * ng * 4];

        ref sbyte srcW = ref codes[0];
        ref sbyte dstW = ref packedCodes[0];
        ref float srcS = ref scales[0];
        ref float dstS = ref packedScales[0];

        for (int t = 0; t < nPanels; t++)
        {
            int j0 = t << 2;
            int w0 = j0 * k;
            int w1 = w0 + k;
            int w2 = w1 + k;
            int w3 = w2 + k;
            int dstOff = t * k * 4;
            for (int p = 0; p < k; p += 32)
            {
                Vector256.LoadUnsafe(ref srcW, (nuint)(w0 + p)).StoreUnsafe(ref dstW, (nuint)dstOff);
                Vector256.LoadUnsafe(ref srcW, (nuint)(w1 + p)).StoreUnsafe(ref dstW, (nuint)(dstOff + 32));
                Vector256.LoadUnsafe(ref srcW, (nuint)(w2 + p)).StoreUnsafe(ref dstW, (nuint)(dstOff + 64));
                Vector256.LoadUnsafe(ref srcW, (nuint)(w3 + p)).StoreUnsafe(ref dstW, (nuint)(dstOff + 96));
                dstOff += 128;
            }

            int s0 = j0 * ng;
            int s1 = s0 + ng;
            int s2 = s1 + ng;
            int s3 = s2 + ng;
            int dsOff = t * ng * 4;
            for (int g = 0; g < ng; g++)
            {
                Unsafe.Add(ref dstS, dsOff) = Unsafe.Add(ref srcS, s0 + g);
                Unsafe.Add(ref dstS, dsOff + 1) = Unsafe.Add(ref srcS, s1 + g);
                Unsafe.Add(ref dstS, dsOff + 2) = Unsafe.Add(ref srcS, s2 + g);
                Unsafe.Add(ref dstS, dsOff + 3) = Unsafe.Add(ref srcS, s3 + g);
                dsOff += 4;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> HorizontalSum4Avx2(Vector256<int> d0, Vector256<int> d1, Vector256<int> d2, Vector256<int> d3)
    {
        Vector256<int> h01 = Avx2.HorizontalAdd(d0, d1);
        Vector256<int> h23 = Avx2.HorizontalAdd(d2, d3);
        Vector256<int> h = Avx2.HorizontalAdd(h01, h23);
        return Sse2.Add(h.GetLower(), h.GetUpper());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static int HorizontalSumAvx2(Vector256<int> v)
    {
        Vector128<int> s = Sse2.Add(v.GetLower(), v.GetUpper());
        s = Sse2.Add(s, Sse2.Shuffle(s, 0x4E));
        s = Sse2.Add(s, Sse2.Shuffle(s, 0xB1));
        return s.ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<float> Madd128(Vector128<float> a, Vector128<float> b, Vector128<float> c, bool fma)
        => fma ? Fma.MultiplyAdd(a, b, c) : Sse.Add(Sse.Multiply(a, b), c);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void GemmInt8Avx2(ReadOnlySpan<float> a, int m, Span<float> y, int ng)
    {
        int k = K;
        int n = N;
        int group = Group;
        bool useInt4Offset = _isInt4 && group <= 256 && _avx2PackedU4 is not null;
        bool fma = Fma.IsSupported;

        sbyte[] qa = ArrayPool<sbyte>.Shared.Rent(m * k);
        float[] sa = ArrayPool<float>.Shared.Rent(m * ng);
        int[]? qb = useInt4Offset ? ArrayPool<int>.Shared.Rent(m * ng) : null;
        try
        {
            ref float aRef = ref MemoryMarshal.GetReference(a);
            ref sbyte qaRef = ref qa[0];
            ref float saRef = ref sa[0];
            ref int qbRef = ref (qb is not null ? ref qb[0] : ref Unsafe.NullRef<int>());

            Vector256<float> signMask = Vector256.Create(-0.0f);
            Vector256<int> permIdx = Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7);

            // Quantize activations A (m x k) per group of 'group' columns into int8 (-127..127)
            for (int i = 0; i < m; i++)
            {
                int rowA = i * k;
                int rowS = i * ng;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = rowA + g * group;
                    ref float aGrp = ref Unsafe.Add(ref aRef, c0);
                    Vector256<float> vmax = Vector256<float>.Zero;
                    for (int p = 0; p < group; p += 32)
                    {
                        Vector256<float> m0 = Avx.AndNot(signMask, Vector256.LoadUnsafe(ref aGrp, (nuint)p));
                        Vector256<float> m1 = Avx.AndNot(signMask, Vector256.LoadUnsafe(ref aGrp, (nuint)(p + 8)));
                        Vector256<float> m2 = Avx.AndNot(signMask, Vector256.LoadUnsafe(ref aGrp, (nuint)(p + 16)));
                        Vector256<float> m3 = Avx.AndNot(signMask, Vector256.LoadUnsafe(ref aGrp, (nuint)(p + 24)));
                        vmax = Avx.Max(vmax, Avx.Max(Avx.Max(m0, m1), Avx.Max(m2, m3)));
                    }
                    Vector128<float> m128 = Sse.Max(vmax.GetLower(), vmax.GetUpper());
                    m128 = Sse.Max(m128, Sse.MoveHighToLow(m128, m128));
                    m128 = Sse.Max(m128, Sse.Shuffle(m128, m128, 0x55));
                    float maxAbs = m128.ToScalar();
                    if (maxAbs == 0f)
                    {
                        Unsafe.Add(ref saRef, rowS + g) = 0f;
                        if (useInt4Offset) Unsafe.Add(ref qbRef, rowS + g) = 0;
                        qa.AsSpan(c0, group).Clear();
                        continue;
                    }
                    Unsafe.Add(ref saRef, rowS + g) = maxAbs * (1f / 127f);
                    Vector256<float> invV = Vector256.Create(127f / maxAbs);
                    ref sbyte qaGrp = ref Unsafe.Add(ref qaRef, c0);
                    Vector256<int> qSum = Vector256<int>.Zero;
                    for (int p = 0; p < group; p += 32)
                    {
                        Vector256<int> q0 = Avx.ConvertToVector256Int32(Avx.Multiply(Vector256.LoadUnsafe(ref aGrp, (nuint)p), invV));
                        Vector256<int> q1 = Avx.ConvertToVector256Int32(Avx.Multiply(Vector256.LoadUnsafe(ref aGrp, (nuint)(p + 8)), invV));
                        Vector256<int> q2 = Avx.ConvertToVector256Int32(Avx.Multiply(Vector256.LoadUnsafe(ref aGrp, (nuint)(p + 16)), invV));
                        Vector256<int> q3 = Avx.ConvertToVector256Int32(Avx.Multiply(Vector256.LoadUnsafe(ref aGrp, (nuint)(p + 24)), invV));
                        if (useInt4Offset)
                            qSum = Avx2.Add(qSum, Avx2.Add(Avx2.Add(q0, q1), Avx2.Add(q2, q3)));
                        Vector256<short> p01 = Avx2.PackSignedSaturate(q0, q1);
                        Vector256<short> p23 = Avx2.PackSignedSaturate(q2, q3);
                        Vector256<sbyte> b = Avx2.PackSignedSaturate(p01, p23);
                        Avx2.PermuteVar8x32(b.AsInt32(), permIdx).AsSByte().StoreUnsafe(ref qaGrp, (nuint)p);
                    }
                    if (useInt4Offset)
                        Unsafe.Add(ref qbRef, rowS + g) = HorizontalSumAvx2(qSum) << 3;
                }
            }

            ref float yRef = ref MemoryMarshal.GetReference(y);
            int nPanels = n >> 2;
            if (nPanels > 0 && _packedScales is not null)
            {
                bool useParallel = !OperatingSystem.IsBrowser() && nPanels >= 16 && (long)m * n * k >= 1_000_000 && (m >= 16 || nPanels >= 256) && Environment.ProcessorCount > 1;
                if (useParallel)
                {
                    if (useInt4Offset)
                        GemmAvx2Int4PackedParallel(qa, sa, qb!, _avx2PackedU4!, _packedScales, y, m, n, k, group, ng, nPanels, fma);
                    else if (_avx2PackedCodes is not null)
                        GemmAvx2Int8PackedParallel(qa, sa, _avx2PackedCodes, _packedScales, y, m, n, k, group, ng, nPanels, fma);
                }
                else
                {
                    if (useInt4Offset)
                        GemmAvx2Int4PackedRange(ref qaRef, ref saRef, ref qbRef, ref _avx2PackedU4![0], ref _packedScales[0], ref yRef, m, n, k, group, ng, 0, nPanels, fma);
                    else if (_avx2PackedCodes is not null)
                        GemmAvx2Int8PackedRange(ref qaRef, ref saRef, ref _avx2PackedCodes[0], ref _packedScales[0], ref yRef, m, n, k, group, ng, 0, nPanels, fma);
                }
            }

            int j0 = nPanels << 2;
            if (j0 < n)
            {
                ref sbyte wRef = ref _codes[0];
                ref float swRef = ref _scales[0];
                int codeBase = _codesRowBase;
                Vector256<short> ones16 = Vector256.Create((short)1);
                for (; j0 < n; j0++)
                {
                    int wOff = (j0 - codeBase) * k;
                    int sOff = j0 * ng;
                    for (int i = 0; i < m; i++)
                    {
                        int aOff = i * k;
                        int saOff = i * ng;
                        float sum = 0f;
                        for (int g = 0; g < ng; g++)
                        {
                            int c0 = g * group;
                            Vector256<int> d = Vector256<int>.Zero;
                            for (int p = 0; p < group; p += 32)
                            {
                                int cp = c0 + p;
                                Vector256<sbyte> va = Vector256.LoadUnsafe(ref qaRef, (nuint)(aOff + cp));
                                Vector256<sbyte> vw = Vector256.LoadUnsafe(ref wRef, (nuint)(wOff + cp));
                                Vector256<byte> absW = Avx2.Abs(vw);
                                Vector256<sbyte> saV = Avx2.Sign(va, vw);
                                Vector256<short> prod = Avx2.MultiplyAddAdjacent(absW, saV);
                                d = Avx2.Add(d, Avx2.MultiplyAddAdjacent(prod, ones16));
                            }
                            sum += HorizontalSumAvx2(d) * (Unsafe.Add(ref saRef, saOff + g) * Unsafe.Add(ref swRef, sOff + g));
                        }
                        Unsafe.Add(ref yRef, i * n + j0) += sum;
                    }
                }
            }
        }
        finally
        {
            ArrayPool<sbyte>.Shared.Return(qa);
            ArrayPool<float>.Shared.Return(sa);
            if (qb is not null) ArrayPool<int>.Shared.Return(qb);
        }
    }

    /// <summary>
    /// Prepacked INT4 AVX2 microkernel using u = w + 8 (0..15) and single-instruction vpmaddubsw per 32 weights.
    /// Accumulates in Vector256&lt;short&gt; across the group (safe for group &lt;= 256), then widens once with vpmaddwd.
    /// Uses 3x4 register blocking for m &gt;= 3, 2x4 for m == 2, and 1x8 / 1x4 for single-row inference.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static unsafe void GemmAvx2Int4PackedParallel(
        sbyte[] qa, float[] sa, int[] qb, byte[] pw, float[] ps, Span<float> y,
        int m, int n, int k, int group, int ng, int nPanels, bool fma)
    {
        int workers = Math.Min(Environment.ProcessorCount, Math.Max(1, nPanels / 8));
        int chunk = (nPanels + workers - 1) / workers;
        fixed (sbyte* pQa = qa)
        fixed (float* pSa = sa)
        fixed (int* pQb = qb)
        fixed (byte* pW = pw)
        fixed (float* pS = ps)
        fixed (float* pY = &MemoryMarshal.GetReference(y))
        {
            nint qaPtr = (nint)pQa, saPtr = (nint)pSa, qbPtr = (nint)pQb, wPtr = (nint)pW, sPtr = (nint)pS, yPtr = (nint)pY;
            Parallel.For(0, workers, w =>
            {
                int tStart = w * chunk;
                int tEnd = Math.Min(nPanels, tStart + chunk);
                if (tStart < tEnd)
                    GemmAvx2Int4PackedRange(
                        ref Unsafe.AsRef<sbyte>((void*)qaPtr), ref Unsafe.AsRef<float>((void*)saPtr), ref Unsafe.AsRef<int>((void*)qbPtr),
                        ref Unsafe.AsRef<byte>((void*)wPtr), ref Unsafe.AsRef<float>((void*)sPtr), ref Unsafe.AsRef<float>((void*)yPtr),
                        m, n, k, group, ng, tStart, tEnd, fma);
            });
        }
    }

    static void GemmAvx2Int4PackedRange(
        ref sbyte qaRef, ref float saRef, ref int qbRef,
        ref byte pwRef, ref float psRef, ref float yRef,
        int m, int n, int k, int group, int ng, int tStart, int tEnd, bool fma)
    {
        Vector256<short> ones16 = Vector256.Create((short)1);
        int panelStrideW = k * 4;
        int panelStrideS = ng * 4;
        int i = 0;

        for (; i + 2 < m; i += 3)
        {
            int a0 = i * k, a1 = a0 + k, a2 = a1 + k;
            int sa0 = i * ng, sa1 = sa0 + ng, sa2 = sa1 + ng;
            for (int t = tStart; t < tEnd; t++)
            {
                int wOff = t * panelStrideW;
                int sOff = t * panelStrideS;
                Vector128<float> z0 = Vector128<float>.Zero;
                Vector128<float> z1 = Vector128<float>.Zero;
                Vector128<float> z2 = Vector128<float>.Zero;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = g * group;
                    Vector256<short> s00 = Vector256<short>.Zero, s01 = Vector256<short>.Zero, s02 = Vector256<short>.Zero, s03 = Vector256<short>.Zero;
                    Vector256<short> s10 = Vector256<short>.Zero, s11 = Vector256<short>.Zero, s12 = Vector256<short>.Zero, s13 = Vector256<short>.Zero;
                    Vector256<short> s20 = Vector256<short>.Zero, s21 = Vector256<short>.Zero, s22 = Vector256<short>.Zero, s23 = Vector256<short>.Zero;
                    for (int p = 0; p < group; p += 32)
                    {
                        int cp = c0 + p;
                        Vector256<sbyte> va0 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a0 + cp));
                        Vector256<sbyte> va1 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a1 + cp));
                        Vector256<sbyte> va2 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a2 + cp));

                        Vector256<byte> w0 = Vector256.LoadUnsafe(ref pwRef, (nuint)wOff);
                        s00 = Avx2.Add(s00, Avx2.MultiplyAddAdjacent(w0, va0));
                        s10 = Avx2.Add(s10, Avx2.MultiplyAddAdjacent(w0, va1));
                        s20 = Avx2.Add(s20, Avx2.MultiplyAddAdjacent(w0, va2));

                        Vector256<byte> w1 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 32));
                        s01 = Avx2.Add(s01, Avx2.MultiplyAddAdjacent(w1, va0));
                        s11 = Avx2.Add(s11, Avx2.MultiplyAddAdjacent(w1, va1));
                        s21 = Avx2.Add(s21, Avx2.MultiplyAddAdjacent(w1, va2));

                        Vector256<byte> w2 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 64));
                        s02 = Avx2.Add(s02, Avx2.MultiplyAddAdjacent(w2, va0));
                        s12 = Avx2.Add(s12, Avx2.MultiplyAddAdjacent(w2, va1));
                        s22 = Avx2.Add(s22, Avx2.MultiplyAddAdjacent(w2, va2));

                        Vector256<byte> w3 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 96));
                        s03 = Avx2.Add(s03, Avx2.MultiplyAddAdjacent(w3, va0));
                        s13 = Avx2.Add(s13, Avx2.MultiplyAddAdjacent(w3, va1));
                        s23 = Avx2.Add(s23, Avx2.MultiplyAddAdjacent(w3, va2));

                        wOff += 128;
                    }

                    Vector128<float> sw = Vector128.LoadUnsafe(ref psRef, (nuint)sOff);
                    sOff += 4;

                    Vector128<int> d0 = Sse2.Subtract(HorizontalSum4Avx2(
                        Avx2.MultiplyAddAdjacent(s00, ones16), Avx2.MultiplyAddAdjacent(s01, ones16),
                        Avx2.MultiplyAddAdjacent(s02, ones16), Avx2.MultiplyAddAdjacent(s03, ones16)),
                        Vector128.Create(Unsafe.Add(ref qbRef, sa0 + g)));
                    z0 = Madd128(Sse2.ConvertToVector128Single(d0), Sse.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa0 + g))), z0, fma);

                    Vector128<int> d1 = Sse2.Subtract(HorizontalSum4Avx2(
                        Avx2.MultiplyAddAdjacent(s10, ones16), Avx2.MultiplyAddAdjacent(s11, ones16),
                        Avx2.MultiplyAddAdjacent(s12, ones16), Avx2.MultiplyAddAdjacent(s13, ones16)),
                        Vector128.Create(Unsafe.Add(ref qbRef, sa1 + g)));
                    z1 = Madd128(Sse2.ConvertToVector128Single(d1), Sse.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa1 + g))), z1, fma);

                    Vector128<int> d2 = Sse2.Subtract(HorizontalSum4Avx2(
                        Avx2.MultiplyAddAdjacent(s20, ones16), Avx2.MultiplyAddAdjacent(s21, ones16),
                        Avx2.MultiplyAddAdjacent(s22, ones16), Avx2.MultiplyAddAdjacent(s23, ones16)),
                        Vector128.Create(Unsafe.Add(ref qbRef, sa2 + g)));
                    z2 = Madd128(Sse2.ConvertToVector128Single(d2), Sse.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa2 + g))), z2, fma);
                }
                int j0 = t << 2;
                AddStore128(ref yRef, i, j0, n, z0);
                AddStore128(ref yRef, i + 1, j0, n, z1);
                AddStore128(ref yRef, i + 2, j0, n, z2);
            }
        }

        if (i + 1 < m)
        {
            int a0 = i * k, a1 = a0 + k;
            int sa0 = i * ng, sa1 = sa0 + ng;
            for (int t = tStart; t < tEnd; t++)
            {
                int wOff = t * panelStrideW;
                int sOff = t * panelStrideS;
                Vector128<float> z0 = Vector128<float>.Zero;
                Vector128<float> z1 = Vector128<float>.Zero;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = g * group;
                    Vector256<short> s00 = Vector256<short>.Zero, s01 = Vector256<short>.Zero, s02 = Vector256<short>.Zero, s03 = Vector256<short>.Zero;
                    Vector256<short> s10 = Vector256<short>.Zero, s11 = Vector256<short>.Zero, s12 = Vector256<short>.Zero, s13 = Vector256<short>.Zero;
                    for (int p = 0; p < group; p += 32)
                    {
                        int cp = c0 + p;
                        Vector256<sbyte> va0 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a0 + cp));
                        Vector256<sbyte> va1 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a1 + cp));

                        Vector256<byte> w0 = Vector256.LoadUnsafe(ref pwRef, (nuint)wOff);
                        s00 = Avx2.Add(s00, Avx2.MultiplyAddAdjacent(w0, va0));
                        s10 = Avx2.Add(s10, Avx2.MultiplyAddAdjacent(w0, va1));

                        Vector256<byte> w1 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 32));
                        s01 = Avx2.Add(s01, Avx2.MultiplyAddAdjacent(w1, va0));
                        s11 = Avx2.Add(s11, Avx2.MultiplyAddAdjacent(w1, va1));

                        Vector256<byte> w2 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 64));
                        s02 = Avx2.Add(s02, Avx2.MultiplyAddAdjacent(w2, va0));
                        s12 = Avx2.Add(s12, Avx2.MultiplyAddAdjacent(w2, va1));

                        Vector256<byte> w3 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 96));
                        s03 = Avx2.Add(s03, Avx2.MultiplyAddAdjacent(w3, va0));
                        s13 = Avx2.Add(s13, Avx2.MultiplyAddAdjacent(w3, va1));

                        wOff += 128;
                    }

                    Vector128<float> sw = Vector128.LoadUnsafe(ref psRef, (nuint)sOff);
                    sOff += 4;

                    Vector128<int> d0 = Sse2.Subtract(HorizontalSum4Avx2(
                        Avx2.MultiplyAddAdjacent(s00, ones16), Avx2.MultiplyAddAdjacent(s01, ones16),
                        Avx2.MultiplyAddAdjacent(s02, ones16), Avx2.MultiplyAddAdjacent(s03, ones16)),
                        Vector128.Create(Unsafe.Add(ref qbRef, sa0 + g)));
                    z0 = Madd128(Sse2.ConvertToVector128Single(d0), Sse.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa0 + g))), z0, fma);

                    Vector128<int> d1 = Sse2.Subtract(HorizontalSum4Avx2(
                        Avx2.MultiplyAddAdjacent(s10, ones16), Avx2.MultiplyAddAdjacent(s11, ones16),
                        Avx2.MultiplyAddAdjacent(s12, ones16), Avx2.MultiplyAddAdjacent(s13, ones16)),
                        Vector128.Create(Unsafe.Add(ref qbRef, sa1 + g)));
                    z1 = Madd128(Sse2.ConvertToVector128Single(d1), Sse.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa1 + g))), z1, fma);
                }
                int j0 = t << 2;
                AddStore128(ref yRef, i, j0, n, z0);
                AddStore128(ref yRef, i + 1, j0, n, z1);
            }
            i += 2;
        }

        if (i < m)
        {
            int a0 = i * k;
            int sa0 = i * ng;
            int t = tStart;
            for (; t + 1 < tEnd; t += 2)
            {
                int wOffA = t * panelStrideW;
                int wOffB = wOffA + panelStrideW;
                int sOffA = t * panelStrideS;
                int sOffB = sOffA + panelStrideS;
                Vector128<float> za = Vector128<float>.Zero;
                Vector128<float> zb = Vector128<float>.Zero;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = g * group;
                    Vector256<short> sa00 = Vector256<short>.Zero, sa01 = Vector256<short>.Zero, sa02 = Vector256<short>.Zero, sa03 = Vector256<short>.Zero;
                    Vector256<short> sb00 = Vector256<short>.Zero, sb01 = Vector256<short>.Zero, sb02 = Vector256<short>.Zero, sb03 = Vector256<short>.Zero;
                    for (int p = 0; p < group; p += 32)
                    {
                        Vector256<sbyte> va0 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a0 + c0 + p));
                        sa00 = Avx2.Add(sa00, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref pwRef, (nuint)wOffA), va0));
                        sa01 = Avx2.Add(sa01, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref pwRef, (nuint)(wOffA + 32)), va0));
                        sa02 = Avx2.Add(sa02, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref pwRef, (nuint)(wOffA + 64)), va0));
                        sa03 = Avx2.Add(sa03, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref pwRef, (nuint)(wOffA + 96)), va0));
                        wOffA += 128;

                        sb00 = Avx2.Add(sb00, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref pwRef, (nuint)wOffB), va0));
                        sb01 = Avx2.Add(sb01, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref pwRef, (nuint)(wOffB + 32)), va0));
                        sb02 = Avx2.Add(sb02, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref pwRef, (nuint)(wOffB + 64)), va0));
                        sb03 = Avx2.Add(sb03, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref pwRef, (nuint)(wOffB + 96)), va0));
                        wOffB += 128;
                    }
                    Vector128<int> qbV = Vector128.Create(Unsafe.Add(ref qbRef, sa0 + g));
                    Vector128<float> saV = Vector128.Create(Unsafe.Add(ref saRef, sa0 + g));

                    Vector128<int> da = Sse2.Subtract(HorizontalSum4Avx2(
                        Avx2.MultiplyAddAdjacent(sa00, ones16), Avx2.MultiplyAddAdjacent(sa01, ones16),
                        Avx2.MultiplyAddAdjacent(sa02, ones16), Avx2.MultiplyAddAdjacent(sa03, ones16)), qbV);
                    za = Madd128(Sse2.ConvertToVector128Single(da), Sse.Multiply(Vector128.LoadUnsafe(ref psRef, (nuint)sOffA), saV), za, fma);
                    sOffA += 4;

                    Vector128<int> db = Sse2.Subtract(HorizontalSum4Avx2(
                        Avx2.MultiplyAddAdjacent(sb00, ones16), Avx2.MultiplyAddAdjacent(sb01, ones16),
                        Avx2.MultiplyAddAdjacent(sb02, ones16), Avx2.MultiplyAddAdjacent(sb03, ones16)), qbV);
                    zb = Madd128(Sse2.ConvertToVector128Single(db), Sse.Multiply(Vector128.LoadUnsafe(ref psRef, (nuint)sOffB), saV), zb, fma);
                    sOffB += 4;
                }
                AddStore128Pair(ref yRef, i, t << 2, n, za, zb);
            }
            if (t < tEnd)
            {
                int wOff = t * panelStrideW;
                int sOff = t * panelStrideS;
                Vector128<float> z0 = Vector128<float>.Zero;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = g * group;
                    Vector256<short> s00 = Vector256<short>.Zero, s01 = Vector256<short>.Zero, s02 = Vector256<short>.Zero, s03 = Vector256<short>.Zero;
                    for (int p = 0; p < group; p += 32)
                    {
                        Vector256<sbyte> va0 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a0 + c0 + p));
                        s00 = Avx2.Add(s00, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref pwRef, (nuint)wOff), va0));
                        s01 = Avx2.Add(s01, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 32)), va0));
                        s02 = Avx2.Add(s02, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 64)), va0));
                        s03 = Avx2.Add(s03, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 96)), va0));
                        wOff += 128;
                    }
                    Vector128<int> d0 = Sse2.Subtract(HorizontalSum4Avx2(
                        Avx2.MultiplyAddAdjacent(s00, ones16), Avx2.MultiplyAddAdjacent(s01, ones16),
                        Avx2.MultiplyAddAdjacent(s02, ones16), Avx2.MultiplyAddAdjacent(s03, ones16)),
                        Vector128.Create(Unsafe.Add(ref qbRef, sa0 + g)));
                    z0 = Madd128(Sse2.ConvertToVector128Single(d0), Sse.Multiply(Vector128.LoadUnsafe(ref psRef, (nuint)sOff), Vector128.Create(Unsafe.Add(ref saRef, sa0 + g))), z0, fma);
                    sOff += 4;
                }
                AddStore128(ref yRef, i, t << 2, n, z0);
            }
        }
    }

    /// <summary>
    /// Prepacked INT8 (or large-group INT4) AVX2 microkernel using vpabsb + vpsignb + vpmaddubsw + vpmaddwd.
    /// Exact for all w in [-128..127] and qa in [-127..127] without saturation.
    /// Uses 3x4 register blocking for m &gt;= 3, 2x4 for m == 2, and 1x8 / 1x4 for single-row inference.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static unsafe void GemmAvx2Int8PackedParallel(
        sbyte[] qa, float[] sa, sbyte[] pw, float[] ps, Span<float> y,
        int m, int n, int k, int group, int ng, int nPanels, bool fma)
    {
        int workers = Math.Min(Environment.ProcessorCount, Math.Max(1, nPanels / 8));
        int chunk = (nPanels + workers - 1) / workers;
        fixed (sbyte* pQa = qa)
        fixed (float* pSa = sa)
        fixed (sbyte* pW = pw)
        fixed (float* pS = ps)
        fixed (float* pY = &MemoryMarshal.GetReference(y))
        {
            nint qaPtr = (nint)pQa, saPtr = (nint)pSa, wPtr = (nint)pW, sPtr = (nint)pS, yPtr = (nint)pY;
            Parallel.For(0, workers, w =>
            {
                int tStart = w * chunk;
                int tEnd = Math.Min(nPanels, tStart + chunk);
                if (tStart < tEnd)
                    GemmAvx2Int8PackedRange(
                        ref Unsafe.AsRef<sbyte>((void*)qaPtr), ref Unsafe.AsRef<float>((void*)saPtr),
                        ref Unsafe.AsRef<sbyte>((void*)wPtr), ref Unsafe.AsRef<float>((void*)sPtr), ref Unsafe.AsRef<float>((void*)yPtr),
                        m, n, k, group, ng, tStart, tEnd, fma);
            });
        }
    }

    static void GemmAvx2Int8PackedRange(
        ref sbyte qaRef, ref float saRef,
        ref sbyte pwRef, ref float psRef, ref float yRef,
        int m, int n, int k, int group, int ng, int tStart, int tEnd, bool fma)
    {
        Vector256<short> ones16 = Vector256.Create((short)1);
        int panelStrideW = k * 4;
        int panelStrideS = ng * 4;
        int i = 0;

        for (; i + 2 < m; i += 3)
        {
            int a0 = i * k, a1 = a0 + k, a2 = a1 + k;
            int sa0 = i * ng, sa1 = sa0 + ng, sa2 = sa1 + ng;
            for (int t = tStart; t < tEnd; t++)
            {
                int wOff = t * panelStrideW;
                int sOff = t * panelStrideS;
                Vector128<float> z0 = Vector128<float>.Zero;
                Vector128<float> z1 = Vector128<float>.Zero;
                Vector128<float> z2 = Vector128<float>.Zero;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = g * group;
                    Vector256<int> d00 = Vector256<int>.Zero, d01 = Vector256<int>.Zero, d02 = Vector256<int>.Zero, d03 = Vector256<int>.Zero;
                    Vector256<int> d10 = Vector256<int>.Zero, d11 = Vector256<int>.Zero, d12 = Vector256<int>.Zero, d13 = Vector256<int>.Zero;
                    Vector256<int> d20 = Vector256<int>.Zero, d21 = Vector256<int>.Zero, d22 = Vector256<int>.Zero, d23 = Vector256<int>.Zero;
                    for (int p = 0; p < group; p += 32)
                    {
                        int cp = c0 + p;
                        Vector256<sbyte> va0 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a0 + cp));
                        Vector256<sbyte> va1 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a1 + cp));
                        Vector256<sbyte> va2 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a2 + cp));

                        Vector256<sbyte> w0 = Vector256.LoadUnsafe(ref pwRef, (nuint)wOff);
                        Vector256<byte> aw0 = Avx2.Abs(w0);
                        d00 = Avx2.Add(d00, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw0, Avx2.Sign(va0, w0)), ones16));
                        d10 = Avx2.Add(d10, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw0, Avx2.Sign(va1, w0)), ones16));
                        d20 = Avx2.Add(d20, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw0, Avx2.Sign(va2, w0)), ones16));

                        Vector256<sbyte> w1 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 32));
                        Vector256<byte> aw1 = Avx2.Abs(w1);
                        d01 = Avx2.Add(d01, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw1, Avx2.Sign(va0, w1)), ones16));
                        d11 = Avx2.Add(d11, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw1, Avx2.Sign(va1, w1)), ones16));
                        d21 = Avx2.Add(d21, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw1, Avx2.Sign(va2, w1)), ones16));

                        Vector256<sbyte> w2 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 64));
                        Vector256<byte> aw2 = Avx2.Abs(w2);
                        d02 = Avx2.Add(d02, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw2, Avx2.Sign(va0, w2)), ones16));
                        d12 = Avx2.Add(d12, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw2, Avx2.Sign(va1, w2)), ones16));
                        d22 = Avx2.Add(d22, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw2, Avx2.Sign(va2, w2)), ones16));

                        Vector256<sbyte> w3 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 96));
                        Vector256<byte> aw3 = Avx2.Abs(w3);
                        d03 = Avx2.Add(d03, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw3, Avx2.Sign(va0, w3)), ones16));
                        d13 = Avx2.Add(d13, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw3, Avx2.Sign(va1, w3)), ones16));
                        d23 = Avx2.Add(d23, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw3, Avx2.Sign(va2, w3)), ones16));

                        wOff += 128;
                    }

                    Vector128<float> sw = Vector128.LoadUnsafe(ref psRef, (nuint)sOff);
                    sOff += 4;

                    z0 = Madd128(Sse2.ConvertToVector128Single(HorizontalSum4Avx2(d00, d01, d02, d03)), Sse.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa0 + g))), z0, fma);
                    z1 = Madd128(Sse2.ConvertToVector128Single(HorizontalSum4Avx2(d10, d11, d12, d13)), Sse.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa1 + g))), z1, fma);
                    z2 = Madd128(Sse2.ConvertToVector128Single(HorizontalSum4Avx2(d20, d21, d22, d23)), Sse.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa2 + g))), z2, fma);
                }
                int j0 = t << 2;
                AddStore128(ref yRef, i, j0, n, z0);
                AddStore128(ref yRef, i + 1, j0, n, z1);
                AddStore128(ref yRef, i + 2, j0, n, z2);
            }
        }

        if (i + 1 < m)
        {
            int a0 = i * k, a1 = a0 + k;
            int sa0 = i * ng, sa1 = sa0 + ng;
            for (int t = tStart; t < tEnd; t++)
            {
                int wOff = t * panelStrideW;
                int sOff = t * panelStrideS;
                Vector128<float> z0 = Vector128<float>.Zero;
                Vector128<float> z1 = Vector128<float>.Zero;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = g * group;
                    Vector256<int> d00 = Vector256<int>.Zero, d01 = Vector256<int>.Zero, d02 = Vector256<int>.Zero, d03 = Vector256<int>.Zero;
                    Vector256<int> d10 = Vector256<int>.Zero, d11 = Vector256<int>.Zero, d12 = Vector256<int>.Zero, d13 = Vector256<int>.Zero;
                    for (int p = 0; p < group; p += 32)
                    {
                        int cp = c0 + p;
                        Vector256<sbyte> va0 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a0 + cp));
                        Vector256<sbyte> va1 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a1 + cp));

                        Vector256<sbyte> w0 = Vector256.LoadUnsafe(ref pwRef, (nuint)wOff);
                        Vector256<byte> aw0 = Avx2.Abs(w0);
                        d00 = Avx2.Add(d00, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw0, Avx2.Sign(va0, w0)), ones16));
                        d10 = Avx2.Add(d10, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw0, Avx2.Sign(va1, w0)), ones16));

                        Vector256<sbyte> w1 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 32));
                        Vector256<byte> aw1 = Avx2.Abs(w1);
                        d01 = Avx2.Add(d01, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw1, Avx2.Sign(va0, w1)), ones16));
                        d11 = Avx2.Add(d11, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw1, Avx2.Sign(va1, w1)), ones16));

                        Vector256<sbyte> w2 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 64));
                        Vector256<byte> aw2 = Avx2.Abs(w2);
                        d02 = Avx2.Add(d02, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw2, Avx2.Sign(va0, w2)), ones16));
                        d12 = Avx2.Add(d12, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw2, Avx2.Sign(va1, w2)), ones16));

                        Vector256<sbyte> w3 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 96));
                        Vector256<byte> aw3 = Avx2.Abs(w3);
                        d03 = Avx2.Add(d03, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw3, Avx2.Sign(va0, w3)), ones16));
                        d13 = Avx2.Add(d13, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw3, Avx2.Sign(va1, w3)), ones16));

                        wOff += 128;
                    }
                    Vector128<float> sw = Vector128.LoadUnsafe(ref psRef, (nuint)sOff);
                    sOff += 4;
                    z0 = Madd128(Sse2.ConvertToVector128Single(HorizontalSum4Avx2(d00, d01, d02, d03)), Sse.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa0 + g))), z0, fma);
                    z1 = Madd128(Sse2.ConvertToVector128Single(HorizontalSum4Avx2(d10, d11, d12, d13)), Sse.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa1 + g))), z1, fma);
                }
                int j0 = t << 2;
                AddStore128(ref yRef, i, j0, n, z0);
                AddStore128(ref yRef, i + 1, j0, n, z1);
            }
            i += 2;
        }

        if (i < m)
        {
            int a0 = i * k;
            int sa0 = i * ng;
            int t = tStart;
            for (; t + 1 < tEnd; t += 2)
            {
                int wOffA = t * panelStrideW;
                int wOffB = wOffA + panelStrideW;
                int sOffA = t * panelStrideS;
                int sOffB = sOffA + panelStrideS;
                Vector128<float> za = Vector128<float>.Zero;
                Vector128<float> zb = Vector128<float>.Zero;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = g * group;
                    Vector256<int> da0 = Vector256<int>.Zero, da1 = Vector256<int>.Zero, da2 = Vector256<int>.Zero, da3 = Vector256<int>.Zero;
                    Vector256<int> db0 = Vector256<int>.Zero, db1 = Vector256<int>.Zero, db2 = Vector256<int>.Zero, db3 = Vector256<int>.Zero;
                    for (int p = 0; p < group; p += 32)
                    {
                        Vector256<sbyte> va0 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a0 + c0 + p));
                        Vector256<sbyte> wa0 = Vector256.LoadUnsafe(ref pwRef, (nuint)wOffA);
                        da0 = Avx2.Add(da0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(wa0), Avx2.Sign(va0, wa0)), ones16));
                        Vector256<sbyte> wa1 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOffA + 32));
                        da1 = Avx2.Add(da1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(wa1), Avx2.Sign(va0, wa1)), ones16));
                        Vector256<sbyte> wa2 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOffA + 64));
                        da2 = Avx2.Add(da2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(wa2), Avx2.Sign(va0, wa2)), ones16));
                        Vector256<sbyte> wa3 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOffA + 96));
                        da3 = Avx2.Add(da3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(wa3), Avx2.Sign(va0, wa3)), ones16));
                        wOffA += 128;

                        Vector256<sbyte> wb0 = Vector256.LoadUnsafe(ref pwRef, (nuint)wOffB);
                        db0 = Avx2.Add(db0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(wb0), Avx2.Sign(va0, wb0)), ones16));
                        Vector256<sbyte> wb1 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOffB + 32));
                        db1 = Avx2.Add(db1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(wb1), Avx2.Sign(va0, wb1)), ones16));
                        Vector256<sbyte> wb2 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOffB + 64));
                        db2 = Avx2.Add(db2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(wb2), Avx2.Sign(va0, wb2)), ones16));
                        Vector256<sbyte> wb3 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOffB + 96));
                        db3 = Avx2.Add(db3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(wb3), Avx2.Sign(va0, wb3)), ones16));
                        wOffB += 128;
                    }
                    Vector128<float> saV = Vector128.Create(Unsafe.Add(ref saRef, sa0 + g));
                    za = Madd128(Sse2.ConvertToVector128Single(HorizontalSum4Avx2(da0, da1, da2, da3)), Sse.Multiply(Vector128.LoadUnsafe(ref psRef, (nuint)sOffA), saV), za, fma);
                    sOffA += 4;
                    zb = Madd128(Sse2.ConvertToVector128Single(HorizontalSum4Avx2(db0, db1, db2, db3)), Sse.Multiply(Vector128.LoadUnsafe(ref psRef, (nuint)sOffB), saV), zb, fma);
                    sOffB += 4;
                }
                AddStore128Pair(ref yRef, i, t << 2, n, za, zb);
            }
            if (t < tEnd)
            {
                int wOff = t * panelStrideW;
                int sOff = t * panelStrideS;
                Vector128<float> z0 = Vector128<float>.Zero;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = g * group;
                    Vector256<int> d0 = Vector256<int>.Zero, d1 = Vector256<int>.Zero, d2 = Vector256<int>.Zero, d3 = Vector256<int>.Zero;
                    for (int p = 0; p < group; p += 32)
                    {
                        Vector256<sbyte> va0 = Vector256.LoadUnsafe(ref qaRef, (nuint)(a0 + c0 + p));
                        Vector256<sbyte> w0 = Vector256.LoadUnsafe(ref pwRef, (nuint)wOff);
                        d0 = Avx2.Add(d0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(w0), Avx2.Sign(va0, w0)), ones16));
                        Vector256<sbyte> w1 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 32));
                        d1 = Avx2.Add(d1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(w1), Avx2.Sign(va0, w1)), ones16));
                        Vector256<sbyte> w2 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 64));
                        d2 = Avx2.Add(d2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(w2), Avx2.Sign(va0, w2)), ones16));
                        Vector256<sbyte> w3 = Vector256.LoadUnsafe(ref pwRef, (nuint)(wOff + 96));
                        d3 = Avx2.Add(d3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(w3), Avx2.Sign(va0, w3)), ones16));
                        wOff += 128;
                    }
                    z0 = Madd128(Sse2.ConvertToVector128Single(HorizontalSum4Avx2(d0, d1, d2, d3)), Sse.Multiply(Vector128.LoadUnsafe(ref psRef, (nuint)sOff), Vector128.Create(Unsafe.Add(ref saRef, sa0 + g))), z0, fma);
                    sOff += 4;
                }
                AddStore128(ref yRef, i, t << 2, n, z0);
            }
        }
    }
}
