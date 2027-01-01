using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace TinyAsr.Kernels;

public sealed partial class QuantMatrix
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> HorizontalSum4Arm64(Vector128<int> d0, Vector128<int> d1, Vector128<int> d2, Vector128<int> d3)
    {
        Vector128<int> p01 = AdvSimd.Arm64.AddPairwise(d0, d1);
        Vector128<int> p23 = AdvSimd.Arm64.AddPairwise(d2, d3);
        return AdvSimd.Arm64.AddPairwise(p01, p23);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> DotStepArm64(Vector128<int> acc, Vector128<sbyte> a, Vector128<sbyte> w)
    {
        if (Dp.IsSupported)
            return Dp.DotProduct(acc, a, w);
        Vector128<short> lo = AdvSimd.MultiplyWideningLower(a.GetLower(), w.GetLower());
        Vector128<short> hi = AdvSimd.MultiplyWideningUpper(a, w);
        return AdvSimd.AddPairwiseWideningAndAdd(AdvSimd.AddPairwiseWideningAndAdd(acc, lo), hi);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void GemmInt8Arm64(ReadOnlySpan<float> a, int m, Span<float> y, int ng)
    {
        int k = K;
        int n = N;
        int group = Group;
        sbyte[] qa = ArrayPool<sbyte>.Shared.Rent(m * k);
        float[] sa = ArrayPool<float>.Shared.Rent(m * ng);
        try
        {
            ref float aRef = ref MemoryMarshal.GetReference(a);
            ref sbyte qaRef = ref qa[0];
            ref float saRef = ref sa[0];

            // Quantize activations A (m x k) per group of 'group' columns into int8 (-127..127)
            for (int i = 0; i < m; i++)
            {
                int rowA = i * k;
                int rowS = i * ng;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = rowA + g * group;
                    ref float aGrp = ref Unsafe.Add(ref aRef, c0);
                    Vector128<float> vmax = Vector128<float>.Zero;
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<float> m0 = AdvSimd.Abs(Vector128.LoadUnsafe(ref aGrp, (nuint)p));
                        Vector128<float> m1 = AdvSimd.Abs(Vector128.LoadUnsafe(ref aGrp, (nuint)(p + 4)));
                        Vector128<float> m2 = AdvSimd.Abs(Vector128.LoadUnsafe(ref aGrp, (nuint)(p + 8)));
                        Vector128<float> m3 = AdvSimd.Abs(Vector128.LoadUnsafe(ref aGrp, (nuint)(p + 12)));
                        vmax = AdvSimd.Max(vmax, AdvSimd.Max(AdvSimd.Max(m0, m1), AdvSimd.Max(m2, m3)));
                    }
                    float maxAbs = AdvSimd.Arm64.MaxAcross(vmax).ToScalar();
                    if (maxAbs == 0f)
                    {
                        Unsafe.Add(ref saRef, rowS + g) = 0f;
                        qa.AsSpan(c0, group).Clear();
                        continue;
                    }
                    Unsafe.Add(ref saRef, rowS + g) = maxAbs * (1f / 127f);
                    Vector128<float> invV = Vector128.Create(127f / maxAbs);
                    ref sbyte qaGrp = ref Unsafe.Add(ref qaRef, c0);
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<int> q0 = AdvSimd.ConvertToInt32RoundToEven((AdvSimd.Multiply(Vector128.LoadUnsafe(ref aGrp, (nuint)p), invV)));
                        Vector128<int> q1 = AdvSimd.ConvertToInt32RoundToEven((AdvSimd.Multiply(Vector128.LoadUnsafe(ref aGrp, (nuint)(p + 4)), invV)));
                        Vector128<int> q2 = AdvSimd.ConvertToInt32RoundToEven((AdvSimd.Multiply(Vector128.LoadUnsafe(ref aGrp, (nuint)(p + 8)), invV)));
                        Vector128<int> q3 = AdvSimd.ConvertToInt32RoundToEven((AdvSimd.Multiply(Vector128.LoadUnsafe(ref aGrp, (nuint)(p + 12)), invV)));
                        Vector128<short> s0 = AdvSimd.ExtractNarrowingSaturateUpper(AdvSimd.ExtractNarrowingSaturateLower(q0), q1);
                        Vector128<short> s1 = AdvSimd.ExtractNarrowingSaturateUpper(AdvSimd.ExtractNarrowingSaturateLower(q2), q3);
                        Vector128<sbyte> b = AdvSimd.ExtractNarrowingSaturateUpper(AdvSimd.ExtractNarrowingSaturateLower(s0), s1);
                        b.StoreUnsafe(ref qaGrp, (nuint)p);
                    }
                }
            }

            ref float yRef = ref MemoryMarshal.GetReference(y);
            int nPanels = n >> 2;
            if (nPanels > 0 && _wasmPackedCodes is not null && _packedScales is not null)
            {
                GemmArm64Packed(ref qaRef, ref saRef, ref _wasmPackedCodes[0], ref _packedScales[0], ref yRef, m, n, k, group, ng, nPanels);
            }

            int j0 = nPanels << 2;
            if (j0 < n)
            {
                ref sbyte wRef = ref _codes[0];
                ref float swRef = ref _scales[0];
                int codeBase = _codesRowBase;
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
                            Vector128<int> d = Vector128<int>.Zero;
                            for (int p = 0; p < group; p += 16)
                            {
                                int cp = c0 + p;
                                Vector128<sbyte> va = Vector128.LoadUnsafe(ref qaRef, (nuint)(aOff + cp));
                                Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff + cp));
                                d = DotStepArm64(d, va, vw);
                            }
                            sum += AdvSimd.Arm64.AddAcross(d).ToScalar() * (Unsafe.Add(ref saRef, saOff + g) * Unsafe.Add(ref swRef, sOff + g));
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
        }
    }

    /// <summary>
    /// Prepacked 4-row 16-byte panel ARM64 NEON kernel using Dp.DotProduct (sdot) when available,
    /// with AdvSimd widening multiply-add fallback. Uses 3x4, 2x4, and 1x8 / 1x4 register blocking.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void GemmArm64Packed(
        ref sbyte qaRef, ref float saRef,
        ref sbyte pwRef, ref float psRef, ref float yRef,
        int m, int n, int k, int group, int ng, int nPanels)
    {
        int panelStrideW = k * 4;
        int panelStrideS = ng * 4;
        int i = 0;

        for (; i + 2 < m; i += 3)
        {
            int a0 = i * k, a1 = a0 + k, a2 = a1 + k;
            int sa0 = i * ng, sa1 = sa0 + ng, sa2 = sa1 + ng;
            for (int t = 0; t < nPanels; t++)
            {
                int wOff = t * panelStrideW;
                int sOff = t * panelStrideS;
                Vector128<float> z0 = Vector128<float>.Zero;
                Vector128<float> z1 = Vector128<float>.Zero;
                Vector128<float> z2 = Vector128<float>.Zero;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = g * group;
                    Vector128<int> d00 = Vector128<int>.Zero, d01 = Vector128<int>.Zero, d02 = Vector128<int>.Zero, d03 = Vector128<int>.Zero;
                    Vector128<int> d10 = Vector128<int>.Zero, d11 = Vector128<int>.Zero, d12 = Vector128<int>.Zero, d13 = Vector128<int>.Zero;
                    Vector128<int> d20 = Vector128<int>.Zero, d21 = Vector128<int>.Zero, d22 = Vector128<int>.Zero, d23 = Vector128<int>.Zero;
                    for (int p = 0; p < group; p += 16)
                    {
                        int cp = c0 + p;
                        Vector128<sbyte> va0 = Vector128.LoadUnsafe(ref qaRef, (nuint)(a0 + cp));
                        Vector128<sbyte> va1 = Vector128.LoadUnsafe(ref qaRef, (nuint)(a1 + cp));
                        Vector128<sbyte> va2 = Vector128.LoadUnsafe(ref qaRef, (nuint)(a2 + cp));

                        Vector128<sbyte> w0 = Vector128.LoadUnsafe(ref pwRef, (nuint)wOff);
                        d00 = DotStepArm64(d00, va0, w0);
                        d10 = DotStepArm64(d10, va1, w0);
                        d20 = DotStepArm64(d20, va2, w0);

                        Vector128<sbyte> w1 = Vector128.LoadUnsafe(ref pwRef, (nuint)(wOff + 16));
                        d01 = DotStepArm64(d01, va0, w1);
                        d11 = DotStepArm64(d11, va1, w1);
                        d21 = DotStepArm64(d21, va2, w1);

                        Vector128<sbyte> w2 = Vector128.LoadUnsafe(ref pwRef, (nuint)(wOff + 32));
                        d02 = DotStepArm64(d02, va0, w2);
                        d12 = DotStepArm64(d12, va1, w2);
                        d22 = DotStepArm64(d22, va2, w2);

                        Vector128<sbyte> w3 = Vector128.LoadUnsafe(ref pwRef, (nuint)(wOff + 48));
                        d03 = DotStepArm64(d03, va0, w3);
                        d13 = DotStepArm64(d13, va1, w3);
                        d23 = DotStepArm64(d23, va2, w3);

                        wOff += 64;
                    }

                    Vector128<float> sw = Vector128.LoadUnsafe(ref psRef, (nuint)sOff);
                    sOff += 4;

                    z0 = AdvSimd.FusedMultiplyAdd(z0, AdvSimd.ConvertToSingle(HorizontalSum4Arm64(d00, d01, d02, d03)), AdvSimd.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa0 + g))));
                    z1 = AdvSimd.FusedMultiplyAdd(z1, AdvSimd.ConvertToSingle(HorizontalSum4Arm64(d10, d11, d12, d13)), AdvSimd.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa1 + g))));
                    z2 = AdvSimd.FusedMultiplyAdd(z2, AdvSimd.ConvertToSingle(HorizontalSum4Arm64(d20, d21, d22, d23)), AdvSimd.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa2 + g))));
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
            for (int t = 0; t < nPanels; t++)
            {
                int wOff = t * panelStrideW;
                int sOff = t * panelStrideS;
                Vector128<float> z0 = Vector128<float>.Zero;
                Vector128<float> z1 = Vector128<float>.Zero;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = g * group;
                    Vector128<int> d00 = Vector128<int>.Zero, d01 = Vector128<int>.Zero, d02 = Vector128<int>.Zero, d03 = Vector128<int>.Zero;
                    Vector128<int> d10 = Vector128<int>.Zero, d11 = Vector128<int>.Zero, d12 = Vector128<int>.Zero, d13 = Vector128<int>.Zero;
                    for (int p = 0; p < group; p += 16)
                    {
                        int cp = c0 + p;
                        Vector128<sbyte> va0 = Vector128.LoadUnsafe(ref qaRef, (nuint)(a0 + cp));
                        Vector128<sbyte> va1 = Vector128.LoadUnsafe(ref qaRef, (nuint)(a1 + cp));

                        Vector128<sbyte> w0 = Vector128.LoadUnsafe(ref pwRef, (nuint)wOff);
                        d00 = DotStepArm64(d00, va0, w0);
                        d10 = DotStepArm64(d10, va1, w0);

                        Vector128<sbyte> w1 = Vector128.LoadUnsafe(ref pwRef, (nuint)(wOff + 16));
                        d01 = DotStepArm64(d01, va0, w1);
                        d11 = DotStepArm64(d11, va1, w1);

                        Vector128<sbyte> w2 = Vector128.LoadUnsafe(ref pwRef, (nuint)(wOff + 32));
                        d02 = DotStepArm64(d02, va0, w2);
                        d12 = DotStepArm64(d12, va1, w2);

                        Vector128<sbyte> w3 = Vector128.LoadUnsafe(ref pwRef, (nuint)(wOff + 48));
                        d03 = DotStepArm64(d03, va0, w3);
                        d13 = DotStepArm64(d13, va1, w3);

                        wOff += 64;
                    }
                    Vector128<float> sw = Vector128.LoadUnsafe(ref psRef, (nuint)sOff);
                    sOff += 4;
                    z0 = AdvSimd.FusedMultiplyAdd(z0, AdvSimd.ConvertToSingle(HorizontalSum4Arm64(d00, d01, d02, d03)), AdvSimd.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa0 + g))));
                    z1 = AdvSimd.FusedMultiplyAdd(z1, AdvSimd.ConvertToSingle(HorizontalSum4Arm64(d10, d11, d12, d13)), AdvSimd.Multiply(sw, Vector128.Create(Unsafe.Add(ref saRef, sa1 + g))));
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
            int t = 0;
            for (; t + 1 < nPanels; t += 2)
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
                    Vector128<int> da0 = Vector128<int>.Zero, da1 = Vector128<int>.Zero, da2 = Vector128<int>.Zero, da3 = Vector128<int>.Zero;
                    Vector128<int> db0 = Vector128<int>.Zero, db1 = Vector128<int>.Zero, db2 = Vector128<int>.Zero, db3 = Vector128<int>.Zero;
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<sbyte> va0 = Vector128.LoadUnsafe(ref qaRef, (nuint)(a0 + c0 + p));
                        da0 = DotStepArm64(da0, va0, Vector128.LoadUnsafe(ref pwRef, (nuint)wOffA));
                        da1 = DotStepArm64(da1, va0, Vector128.LoadUnsafe(ref pwRef, (nuint)(wOffA + 16)));
                        da2 = DotStepArm64(da2, va0, Vector128.LoadUnsafe(ref pwRef, (nuint)(wOffA + 32)));
                        da3 = DotStepArm64(da3, va0, Vector128.LoadUnsafe(ref pwRef, (nuint)(wOffA + 48)));
                        wOffA += 64;

                        db0 = DotStepArm64(db0, va0, Vector128.LoadUnsafe(ref pwRef, (nuint)wOffB));
                        db1 = DotStepArm64(db1, va0, Vector128.LoadUnsafe(ref pwRef, (nuint)(wOffB + 16)));
                        db2 = DotStepArm64(db2, va0, Vector128.LoadUnsafe(ref pwRef, (nuint)(wOffB + 32)));
                        db3 = DotStepArm64(db3, va0, Vector128.LoadUnsafe(ref pwRef, (nuint)(wOffB + 48)));
                        wOffB += 64;
                    }
                    Vector128<float> saV = Vector128.Create(Unsafe.Add(ref saRef, sa0 + g));
                    za = AdvSimd.FusedMultiplyAdd(za, AdvSimd.ConvertToSingle(HorizontalSum4Arm64(da0, da1, da2, da3)), AdvSimd.Multiply(Vector128.LoadUnsafe(ref psRef, (nuint)sOffA), saV));
                    sOffA += 4;
                    zb = AdvSimd.FusedMultiplyAdd(zb, AdvSimd.ConvertToSingle(HorizontalSum4Arm64(db0, db1, db2, db3)), AdvSimd.Multiply(Vector128.LoadUnsafe(ref psRef, (nuint)sOffB), saV));
                    sOffB += 4;
                }
                AddStore128Pair(ref yRef, i, t << 2, n, za, zb);
            }
            if (t < nPanels)
            {
                int wOff = t * panelStrideW;
                int sOff = t * panelStrideS;
                Vector128<float> z0 = Vector128<float>.Zero;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = g * group;
                    Vector128<int> d0 = Vector128<int>.Zero, d1 = Vector128<int>.Zero, d2 = Vector128<int>.Zero, d3 = Vector128<int>.Zero;
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<sbyte> va0 = Vector128.LoadUnsafe(ref qaRef, (nuint)(a0 + c0 + p));
                        d0 = DotStepArm64(d0, va0, Vector128.LoadUnsafe(ref pwRef, (nuint)wOff));
                        d1 = DotStepArm64(d1, va0, Vector128.LoadUnsafe(ref pwRef, (nuint)(wOff + 16)));
                        d2 = DotStepArm64(d2, va0, Vector128.LoadUnsafe(ref pwRef, (nuint)(wOff + 32)));
                        d3 = DotStepArm64(d3, va0, Vector128.LoadUnsafe(ref pwRef, (nuint)(wOff + 48)));
                        wOff += 64;
                    }
                    z0 = AdvSimd.FusedMultiplyAdd(z0, AdvSimd.ConvertToSingle(HorizontalSum4Arm64(d0, d1, d2, d3)), AdvSimd.Multiply(Vector128.LoadUnsafe(ref psRef, (nuint)sOff), Vector128.Create(Unsafe.Add(ref saRef, sa0 + g))));
                    sOff += 4;
                }
                AddStore128(ref yRef, i, t << 2, n, z0);
            }
        }
    }
}
