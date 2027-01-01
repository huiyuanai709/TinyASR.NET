using System.Threading.Tasks;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Wasm;
using System.Runtime.Intrinsics.X86;

namespace TinyAsr.Kernels;

/// <summary>SIMD-accelerated vector primitives with AVX-512, AVX2/FMA, Vector128 (WASM/ARM64), and scalar paths.</summary>
public static class SimdOps
{
    const float Log2E = 1.4426950408889634f;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<float> Min128(Vector128<float> a, Vector128<float> b)
        => PackedSimd.IsSupported ? PackedSimd.PseudoMin(a, b) : Vector128.Min(a, b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<float> Max128(Vector128<float> a, Vector128<float> b)
        => PackedSimd.IsSupported ? PackedSimd.PseudoMax(a, b) : Vector128.Max(a, b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<float> Exp128(Vector128<float> v)
    {
        Vector128<float> minCl = Vector128.Create(-126f);
        Vector128<float> t = Max128(Min128(v * Vector128.Create(Log2E), Vector128.Create(126f)), minCl);
        Vector128<float> fl = PackedSimd.IsSupported ? PackedSimd.Floor(t) : Vector128.Floor(t);
        Vector128<float> fr = t - fl;
        Vector128<float> p = Vector128.Create(0.001333355f);
        p = p * fr + Vector128.Create(0.009618129f);
        p = p * fr + Vector128.Create(0.05550411f);
        p = p * fr + Vector128.Create(0.2402265f);
        p = p * fr + Vector128.Create(0.6931472f);
        p = p * fr + Vector128.Create(1.0f);
        Vector128<int> ei = (PackedSimd.IsSupported ? PackedSimd.ConvertToInt32Saturate(fl) : Vector128.ConvertToInt32(fl)) + Vector128.Create(127);
        Vector128<float> pow2 = (ei << 23).AsSingle();
        Vector128<float> res = pow2 * p;
        return Vector128.ConditionalSelect(Vector128.LessThanOrEqual(t, minCl), Vector128<float>.Zero, res);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<float> Softplus128(Vector128<float> x)
    {
        Vector128<float> ax = Vector128.Abs(x);
        Vector128<float> e = Exp128(-ax);
        Vector128<float> u = e / (Vector128.Create(2f) + e);
        Vector128<float> u2 = u * u;
        Vector128<float> poly = Vector128.Create(1f / 7f) * u2 + Vector128.Create(0.2f);
        poly = poly * u2 + Vector128.Create(1f / 3f);
        poly = poly * u2 + Vector128.Create(1f);
        Vector128<float> ln1p = (Vector128.Create(2f) * u) * poly;
        return Max128(x, Vector128<float>.Zero) + ln1p;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int n = a.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> acc = Vector512<float>.Zero;
            ref float ar = ref MemoryMarshal.GetReference(a);
            ref float br = ref MemoryMarshal.GetReference(b);
            for (; i <= n - 16; i += 16)
            {
                acc = Avx512F.FusedMultiplyAdd(
                    Vector512.LoadUnsafe(ref Unsafe.Add(ref ar, i)),
                    Vector512.LoadUnsafe(ref Unsafe.Add(ref br, i)),
                    acc);
            }
            float sum = Vector512.Sum(acc);
            for (; i < n; i++) sum += Unsafe.Add(ref ar, i) * Unsafe.Add(ref br, i);
            return sum;
        }
        if (Avx2.IsSupported && n >= 8)
        {
            Vector256<float> acc = Vector256<float>.Zero;
            ref float ar = ref MemoryMarshal.GetReference(a);
            ref float br = ref MemoryMarshal.GetReference(b);
            bool fma = Fma.IsSupported;
            for (; i <= n - 8; i += 8)
            {
                Vector256<float> va = Vector256.LoadUnsafe(ref Unsafe.Add(ref ar, i));
                Vector256<float> vb = Vector256.LoadUnsafe(ref Unsafe.Add(ref br, i));
                acc = fma ? Fma.MultiplyAdd(va, vb, acc) : Avx.Add(Avx.Multiply(va, vb), acc);
            }
            float sum = Vector256.Sum(acc);
            for (; i < n; i++) sum += Unsafe.Add(ref ar, i) * Unsafe.Add(ref br, i);
            return sum;
        }
        if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> acc0 = Vector128<float>.Zero;
            Vector128<float> acc1 = Vector128<float>.Zero;
            ref float ar = ref MemoryMarshal.GetReference(a);
            ref float br = ref MemoryMarshal.GetReference(b);
            for (; i <= n - 8; i += 8)
            {
                acc0 += Vector128.LoadUnsafe(ref Unsafe.Add(ref ar, i)) * Vector128.LoadUnsafe(ref Unsafe.Add(ref br, i));
                acc1 += Vector128.LoadUnsafe(ref Unsafe.Add(ref ar, i + 4)) * Vector128.LoadUnsafe(ref Unsafe.Add(ref br, i + 4));
            }
            for (; i <= n - 4; i += 4)
                acc0 += Vector128.LoadUnsafe(ref Unsafe.Add(ref ar, i)) * Vector128.LoadUnsafe(ref Unsafe.Add(ref br, i));
            float sum = Vector128.Sum(acc0 + acc1);
            for (; i < n; i++) sum += Unsafe.Add(ref ar, i) * Unsafe.Add(ref br, i);
            return sum;
        }
        float s = 0;
        for (; i < n; i++) s += a[i] * b[i];
        return s;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void AddScaled(Span<float> y, ReadOnlySpan<float> x, float a)
    {
        int n = y.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> av = Vector512.Create(a);
            ref float yr = ref MemoryMarshal.GetReference(y);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 16; i += 16)
            {
                ref float yd = ref Unsafe.Add(ref yr, i);
                Avx512F.FusedMultiplyAdd(
                    Vector512.LoadUnsafe(ref Unsafe.Add(ref xr, i)),
                    av,
                    Vector512.LoadUnsafe(ref yd)).StoreUnsafe(ref yd);
            }
            for (; i < n; i++) Unsafe.Add(ref yr, i) += a * Unsafe.Add(ref xr, i);
            return;
        }
        if (Avx2.IsSupported && n >= 8)
        {
            Vector256<float> av = Vector256.Create(a);
            ref float yr = ref MemoryMarshal.GetReference(y);
            ref float xr = ref MemoryMarshal.GetReference(x);
            bool fma = Fma.IsSupported;
            for (; i <= n - 8; i += 8)
            {
                ref float yd = ref Unsafe.Add(ref yr, i);
                Vector256<float> prev = Vector256.LoadUnsafe(ref yd);
                Vector256<float> xv = Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                (fma ? Fma.MultiplyAdd(xv, av, prev) : Avx.Add(Avx.Multiply(xv, av), prev)).StoreUnsafe(ref yd);
            }
            for (; i < n; i++) Unsafe.Add(ref yr, i) += a * Unsafe.Add(ref xr, i);
            return;
        }
        if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> av = Vector128.Create(a);
            ref float yr = ref MemoryMarshal.GetReference(y);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                ref float y0 = ref Unsafe.Add(ref yr, i);
                (Vector128.LoadUnsafe(ref y0) + Vector128.LoadUnsafe(ref Unsafe.Add(ref xr, i)) * av).StoreUnsafe(ref y0);
                ref float y1 = ref Unsafe.Add(ref yr, i + 4);
                (Vector128.LoadUnsafe(ref y1) + Vector128.LoadUnsafe(ref Unsafe.Add(ref xr, i + 4)) * av).StoreUnsafe(ref y1);
            }
            for (; i <= n - 4; i += 4)
            {
                ref float yd = ref Unsafe.Add(ref yr, i);
                (Vector128.LoadUnsafe(ref yd) + Vector128.LoadUnsafe(ref Unsafe.Add(ref xr, i)) * av).StoreUnsafe(ref yd);
            }
            for (; i < n; i++) Unsafe.Add(ref yr, i) += a * Unsafe.Add(ref xr, i);
            return;
        }
        for (; i < n; i++) y[i] += a * x[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void AddProduct(Span<float> y, ReadOnlySpan<float> w, ReadOnlySpan<float> x)
    {
        int n = y.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            ref float yr = ref MemoryMarshal.GetReference(y);
            ref float wr = ref MemoryMarshal.GetReference(w);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 16; i += 16)
            {
                ref float yd = ref Unsafe.Add(ref yr, i);
                Avx512F.FusedMultiplyAdd(
                    Vector512.LoadUnsafe(ref Unsafe.Add(ref wr, i)),
                    Vector512.LoadUnsafe(ref Unsafe.Add(ref xr, i)),
                    Vector512.LoadUnsafe(ref yd)).StoreUnsafe(ref yd);
            }
            for (; i < n; i++) Unsafe.Add(ref yr, i) += Unsafe.Add(ref wr, i) * Unsafe.Add(ref xr, i);
            return;
        }
        if (Avx2.IsSupported && n >= 8)
        {
            ref float yr = ref MemoryMarshal.GetReference(y);
            ref float wr = ref MemoryMarshal.GetReference(w);
            ref float xr = ref MemoryMarshal.GetReference(x);
            bool fma = Fma.IsSupported;
            for (; i <= n - 8; i += 8)
            {
                ref float yd = ref Unsafe.Add(ref yr, i);
                Vector256<float> prev = Vector256.LoadUnsafe(ref yd);
                Vector256<float> wv = Vector256.LoadUnsafe(ref Unsafe.Add(ref wr, i));
                Vector256<float> xv = Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                (fma ? Fma.MultiplyAdd(wv, xv, prev) : Avx.Add(Avx.Multiply(wv, xv), prev)).StoreUnsafe(ref yd);
            }
            for (; i < n; i++) Unsafe.Add(ref yr, i) += Unsafe.Add(ref wr, i) * Unsafe.Add(ref xr, i);
            return;
        }
        if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            ref float yr = ref MemoryMarshal.GetReference(y);
            ref float wr = ref MemoryMarshal.GetReference(w);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 4; i += 4)
            {
                ref float yd = ref Unsafe.Add(ref yr, i);
                (Vector128.LoadUnsafe(ref yd) + Vector128.LoadUnsafe(ref Unsafe.Add(ref wr, i)) * Vector128.LoadUnsafe(ref Unsafe.Add(ref xr, i))).StoreUnsafe(ref yd);
            }
            for (; i < n; i++) Unsafe.Add(ref yr, i) += Unsafe.Add(ref wr, i) * Unsafe.Add(ref xr, i);
            return;
        }
        for (; i < n; i++) y[i] += w[i] * x[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Multiply(Span<float> dst, ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int n = dst.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            ref float dr = ref MemoryMarshal.GetReference(dst);
            ref float ar = ref MemoryMarshal.GetReference(a);
            ref float br = ref MemoryMarshal.GetReference(b);
            for (; i <= n - 16; i += 16)
            {
                Avx512F.Multiply(
                    Vector512.LoadUnsafe(ref Unsafe.Add(ref ar, i)),
                    Vector512.LoadUnsafe(ref Unsafe.Add(ref br, i))).StoreUnsafe(ref Unsafe.Add(ref dr, i));
            }
            for (; i < n; i++) Unsafe.Add(ref dr, i) = Unsafe.Add(ref ar, i) * Unsafe.Add(ref br, i);
            return;
        }
        if (Avx.IsSupported && n >= 8)
        {
            ref float dr = ref MemoryMarshal.GetReference(dst);
            ref float ar = ref MemoryMarshal.GetReference(a);
            ref float br = ref MemoryMarshal.GetReference(b);
            for (; i <= n - 8; i += 8)
            {
                Avx.Multiply(
                    Vector256.LoadUnsafe(ref Unsafe.Add(ref ar, i)),
                    Vector256.LoadUnsafe(ref Unsafe.Add(ref br, i))).StoreUnsafe(ref Unsafe.Add(ref dr, i));
            }
            for (; i < n; i++) Unsafe.Add(ref dr, i) = Unsafe.Add(ref ar, i) * Unsafe.Add(ref br, i);
            return;
        }
        if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            ref float dr = ref MemoryMarshal.GetReference(dst);
            ref float ar = ref MemoryMarshal.GetReference(a);
            ref float br = ref MemoryMarshal.GetReference(b);
            for (; i <= n - 4; i += 4)
            {
                (Vector128.LoadUnsafe(ref Unsafe.Add(ref ar, i)) * Vector128.LoadUnsafe(ref Unsafe.Add(ref br, i))).StoreUnsafe(ref Unsafe.Add(ref dr, i));
            }
            for (; i < n; i++) Unsafe.Add(ref dr, i) = Unsafe.Add(ref ar, i) * Unsafe.Add(ref br, i);
            return;
        }
        for (; i < n; i++) dst[i] = a[i] * b[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void AddScaledInPlace(Span<float> dst, float scale)
    {
        ScaleInPlace(dst, scale);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Max(ReadOnlySpan<float> x)
    {
        int n = x.Length;
        if (n == 0) return float.NegativeInfinity;
        int i = 0;
        float m = float.NegativeInfinity;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> vmax = Vector512.Create(float.NegativeInfinity);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 16; i += 16)
                vmax = Avx512F.Max(vmax, Vector512.LoadUnsafe(ref Unsafe.Add(ref xr, i)));
            for (int l = 0; l < 16; l++)
                if (vmax.GetElement(l) > m) m = vmax.GetElement(l);
        }
        else if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> vmax = Vector256.Create(float.NegativeInfinity);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
                vmax = Avx.Max(vmax, Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, i)));
            for (int l = 0; l < 8; l++)
                if (vmax.GetElement(l) > m) m = vmax.GetElement(l);
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> vmax = Vector128.Create(float.NegativeInfinity);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 4; i += 4)
                vmax = Max128(vmax, Vector128.LoadUnsafe(ref Unsafe.Add(ref xr, i)));
            for (int l = 0; l < 4; l++)
                if (vmax.GetElement(l) > m) m = vmax.GetElement(l);
        }
        for (; i < n; i++)
            if (x[i] > m) m = x[i];
        return m;
    }

    /// <summary>In-place softmax. Uses AVX or Vector128 exp when available.</summary>
    public static void SoftmaxInPlace(Span<float> x) => SoftmaxCore(x, allowAllMasked: false);

    /// <summary>Zipformer attention softmax: if every score is -inf, treat max as 0 and leave zeros when the sum is 0.</summary>
    public static void SoftmaxInPlaceAllowAllMasked(Span<float> x) => SoftmaxCore(x, allowAllMasked: true);

    static void SoftmaxCore(Span<float> x, bool allowAllMasked)
    {
        if (x.Length == 0) return;
        float m = Max(x);
        if (allowAllMasked && float.IsNegativeInfinity(m)) m = 0;
        float s = 0;
        int i = 0;
        int n = x.Length;
        if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> mv = Vector256.Create(m);
            Vector256<float> acc = Vector256<float>.Zero;
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                ref float d = ref Unsafe.Add(ref xr, i);
                Vector256<float> e = Vector256.Exp(Avx.Subtract(Vector256.LoadUnsafe(ref d), mv));
                e.StoreUnsafe(ref d);
                acc = Avx.Add(acc, e);
            }
            s = Vector256.Sum(acc);
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> mv = Vector128.Create(m);
            Vector128<float> acc = Vector128<float>.Zero;
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 4; i += 4)
            {
                ref float d = ref Unsafe.Add(ref xr, i);
                Vector128<float> e = Exp128(Vector128.LoadUnsafe(ref d) - mv);
                e.StoreUnsafe(ref d);
                acc += e;
            }
            s = Vector128.Sum(acc);
        }
        for (; i < n; i++)
        {
            float e = MathF.Exp(x[i] - m);
            x[i] = e;
            s += e;
        }
        if (allowAllMasked)
        {
            if (s > 0)
                ScaleInPlace(x, 1f / s);
        }
        else
        {
            float inv = 1f / s;
            ScaleInPlace(x, inv);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void ScaleInPlace(Span<float> dst, float scale)
    {
        int n = dst.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> s = Vector512.Create(scale);
            ref float dr = ref MemoryMarshal.GetReference(dst);
            for (; i <= n - 16; i += 16)
            {
                ref float d = ref Unsafe.Add(ref dr, i);
                Avx512F.Multiply(Vector512.LoadUnsafe(ref d), s).StoreUnsafe(ref d);
            }
        }
        else if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> s = Vector256.Create(scale);
            ref float dr = ref MemoryMarshal.GetReference(dst);
            for (; i <= n - 8; i += 8)
            {
                ref float d = ref Unsafe.Add(ref dr, i);
                Avx.Multiply(Vector256.LoadUnsafe(ref d), s).StoreUnsafe(ref d);
            }
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> s = Vector128.Create(scale);
            ref float dr = ref MemoryMarshal.GetReference(dst);
            for (; i <= n - 4; i += 4)
            {
                ref float d = ref Unsafe.Add(ref dr, i);
                (Vector128.LoadUnsafe(ref d) * s).StoreUnsafe(ref d);
            }
        }
        for (; i < n; i++) dst[i] *= scale;
    }

    public static void SigmoidInPlace(Span<float> x)
    {
        int n = x.Length;
        int i = 0;
        if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> one = Vector256.Create(1f);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                ref float d = ref Unsafe.Add(ref xr, i);
                Vector256<float> v = Vector256.LoadUnsafe(ref d);
                Vector256<float> e = Vector256.Exp(Avx.Subtract(Vector256<float>.Zero, v));
                Avx.Divide(one, Avx.Add(one, e)).StoreUnsafe(ref d);
            }
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> one = Vector128.Create(1f);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 4; i += 4)
            {
                ref float d = ref Unsafe.Add(ref xr, i);
                Vector128<float> v = Vector128.LoadUnsafe(ref d);
                Vector128<float> e = Exp128(-v);
                (one / (one + e)).StoreUnsafe(ref d);
            }
        }
        for (; i < n; i++) x[i] = 1f / (1f + MathF.Exp(-x[i]));
    }

    public static void Silu(Span<float> x)
    {
        int n = x.Length;
        int i = 0;
        if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> one = Vector256.Create(1f);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                ref float d = ref Unsafe.Add(ref xr, i);
                Vector256<float> v = Vector256.LoadUnsafe(ref d);
                Vector256<float> e = Vector256.Exp(Avx.Subtract(Vector256<float>.Zero, v));
                Vector256<float> sig = Avx.Divide(one, Avx.Add(one, e));
                Avx.Multiply(v, sig).StoreUnsafe(ref d);
            }
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> one = Vector128.Create(1f);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 4; i += 4)
            {
                ref float d = ref Unsafe.Add(ref xr, i);
                Vector128<float> v = Vector128.LoadUnsafe(ref d);
                Vector128<float> e = Exp128(-v);
                (v / (one + e)).StoreUnsafe(ref d);
            }
        }
        for (; i < n; i++)
        {
            float v = x[i];
            x[i] = v / (1f + MathF.Exp(-v));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector256<float> Softplus256(Vector256<float> x)
    {
        Vector256<float> ax = Vector256.Abs(x);
        Vector256<float> e = Vector256.Exp(Avx.Subtract(Vector256<float>.Zero, ax));
        Vector256<float> lg = Vector256.Log(Avx.Add(Vector256.Create(1f), e));
        Vector256<float> pos = Avx.Max(x, Vector256<float>.Zero);
        return Avx.Add(pos, lg);
    }

    public static void Swoosh(Span<float> x, float shift, float c)
    {
        int n = x.Length;
        int i = 0;
        if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> sh = Vector256.Create(shift);
            Vector256<float> cc = Vector256.Create(c);
            Vector256<float> k = Vector256.Create(0.08f);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                ref float d = ref Unsafe.Add(ref xr, i);
                Vector256<float> v = Vector256.LoadUnsafe(ref d);
                Vector256<float> sp = Softplus256(Avx.Subtract(v, sh));
                Avx.Subtract(Avx.Subtract(sp, Avx.Multiply(k, v)), cc).StoreUnsafe(ref d);
            }
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> sh = Vector128.Create(shift);
            Vector128<float> cc = Vector128.Create(c);
            Vector128<float> k = Vector128.Create(0.08f);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 4; i += 4)
            {
                ref float d = ref Unsafe.Add(ref xr, i);
                Vector128<float> v = Vector128.LoadUnsafe(ref d);
                Vector128<float> sp = Softplus128(v - sh);
                (sp - k * v - cc).StoreUnsafe(ref d);
            }
        }
        for (; i < n; i++)
        {
            float v = x[i];
            float y = v - shift;
            float sp = MathF.Max(y, 0f) + MathF.Log(1f + MathF.Exp(-MathF.Abs(y)));
            x[i] = sp - 0.08f * v - c;
        }
    }

    public static unsafe void Swash(Span<float> x)
    {
        int n = x.Length;
        if (!OperatingSystem.IsBrowser() && Environment.ProcessorCount > 1 && n >= 65_536)
        {
            int workers = Math.Min(Environment.ProcessorCount, n / 32_768);
            if (workers > 1)
            {
                int chunk = ((n + workers - 1) / workers + 7) & ~7;
                int actualWorkers = (n + chunk - 1) / chunk;
                fixed (float* ptr = x)
                {
                    nint pInt = (nint)ptr;
                    Parallel.For(0, actualWorkers, w =>
                    {
                        int off = w * chunk;
                        int len = Math.Min(chunk, n - off);
                        if (len > 0)
                            SwashCore(new Span<float>((float*)pInt + off, len));
                    });
                }
                return;
            }
        }
        SwashCore(x);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void SwashCore(Span<float> x)
    {
        int n = x.Length;
        int i = 0;
        if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> one = Vector256.Create(1f);
            Vector256<float> four = Vector256.Create(4f);
            Vector256<float> quarter = Vector256.Create(0.25f);
            Vector256<float> k = Vector256.Create(0.08f);
            Vector256<float> cc = Vector256.Create(0.07831542f);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                ref float d = ref Unsafe.Add(ref xr, i);
                Vector256<float> v = Vector256.LoadUnsafe(ref d);
                Vector256<float> sp = Softplus256(Avx.Subtract(Avx.Multiply(four, v), one));
                Avx.Subtract(Avx.Subtract(Avx.Multiply(quarter, sp), Avx.Multiply(k, v)), cc).StoreUnsafe(ref d);
            }
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> one = Vector128.Create(1f);
            Vector128<float> four = Vector128.Create(4f);
            Vector128<float> quarter = Vector128.Create(0.25f);
            Vector128<float> k = Vector128.Create(0.08f);
            Vector128<float> cc = Vector128.Create(0.07831542f);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 4; i += 4)
            {
                ref float d = ref Unsafe.Add(ref xr, i);
                Vector128<float> v = Vector128.LoadUnsafe(ref d);
                Vector128<float> sp = Softplus128(four * v - one);
                (quarter * sp - k * v - cc).StoreUnsafe(ref d);
            }
        }
        for (; i < n; i++)
        {
            float v = x[i];
            float y = 4f * v - 1f;
            float sp = MathF.Max(y, 0f) + MathF.Log(1f + MathF.Exp(-MathF.Abs(y)));
            x[i] = 0.25f * sp - 0.08f * v - 0.07831542f;
        }
    }

    public static void MulTanh(Span<float> dst, ReadOnlySpan<float> src, ReadOnlySpan<float> tanhSrc)
    {
        int n = dst.Length;
        int i = 0;
        if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> two = Vector256.Create(2f);
            Vector256<float> one = Vector256.Create(1f);
            Vector256<float> lim = Vector256.Create(9f);
            ref float dr = ref MemoryMarshal.GetReference(dst);
            ref float sr = ref MemoryMarshal.GetReference(src);
            ref float tr = ref MemoryMarshal.GetReference(tanhSrc);
            for (; i <= n - 8; i += 8)
            {
                Vector256<float> x = Vector256.LoadUnsafe(ref Unsafe.Add(ref tr, i));
                Vector256<float> ax = Vector256.Min(Vector256.Abs(x), lim);
                Vector256<float> e = Vector256.Exp(Avx.Multiply(two, ax));
                Vector256<float> th = Avx.Divide(Avx.Subtract(e, one), Avx.Add(e, one));
                Vector256<float> sign = Vector256.ConditionalSelect(
                    Vector256.LessThan(x, Vector256<float>.Zero),
                    Vector256.Create(-1f),
                    one);
                th = Avx.Multiply(th, sign);
                Vector256<float> s = Vector256.LoadUnsafe(ref Unsafe.Add(ref sr, i));
                Avx.Multiply(s, th).StoreUnsafe(ref Unsafe.Add(ref dr, i));
            }
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> two = Vector128.Create(2f);
            Vector128<float> one = Vector128.Create(1f);
            Vector128<float> negOne = Vector128.Create(-1f);
            Vector128<float> lim = Vector128.Create(9f);
            ref float dr = ref MemoryMarshal.GetReference(dst);
            ref float sr = ref MemoryMarshal.GetReference(src);
            ref float tr = ref MemoryMarshal.GetReference(tanhSrc);
            for (; i <= n - 4; i += 4)
            {
                Vector128<float> x = Vector128.LoadUnsafe(ref Unsafe.Add(ref tr, i));
                Vector128<float> ax = Min128(Vector128.Abs(x), lim);
                Vector128<float> e = Exp128(two * ax);
                Vector128<float> th = (e - one) / (e + one);
                Vector128<float> sign = Vector128.ConditionalSelect(Vector128.LessThan(x, Vector128<float>.Zero), negOne, one);
                Vector128<float> s = Vector128.LoadUnsafe(ref Unsafe.Add(ref sr, i));
                (s * (th * sign)).StoreUnsafe(ref Unsafe.Add(ref dr, i));
            }
        }
        for (; i < n; i++) dst[i] = src[i] * MathF.Tanh(tanhSrc[i]);
    }

    public static void TanhInPlace(Span<float> x)
    {
        int n = x.Length;
        int i = 0;
        if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> two = Vector256.Create(2f);
            Vector256<float> one = Vector256.Create(1f);
            Vector256<float> lim = Vector256.Create(9f);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                ref float d = ref Unsafe.Add(ref xr, i);
                Vector256<float> v = Vector256.LoadUnsafe(ref d);
                Vector256<float> ax = Vector256.Min(Vector256.Abs(v), lim);
                Vector256<float> e = Vector256.Exp(Avx.Multiply(two, ax));
                Vector256<float> th = Avx.Divide(Avx.Subtract(e, one), Avx.Add(e, one));
                Vector256<float> sign = Vector256.ConditionalSelect(
                    Vector256.LessThan(v, Vector256<float>.Zero),
                    Vector256.Create(-1f),
                    one);
                Avx.Multiply(th, sign).StoreUnsafe(ref d);
            }
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> two = Vector128.Create(2f);
            Vector128<float> one = Vector128.Create(1f);
            Vector128<float> negOne = Vector128.Create(-1f);
            Vector128<float> lim = Vector128.Create(9f);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 4; i += 4)
            {
                ref float d = ref Unsafe.Add(ref xr, i);
                Vector128<float> v = Vector128.LoadUnsafe(ref d);
                Vector128<float> ax = Min128(Vector128.Abs(v), lim);
                Vector128<float> e = Exp128(two * ax);
                Vector128<float> th = (e - one) / (e + one);
                Vector128<float> sign = Vector128.ConditionalSelect(Vector128.LessThan(v, Vector128<float>.Zero), negOne, one);
                (th * sign).StoreUnsafe(ref d);
            }
        }
        for (; i < n; i++) x[i] = MathF.Tanh(x[i]);
    }

    public static float SumExpShifted(ReadOnlySpan<float> x, float m)
    {
        int n = x.Length;
        int i = 0;
        float s = 0;
        if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> mv = Vector256.Create(m);
            Vector256<float> acc = Vector256<float>.Zero;
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                Vector256<float> v = Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                acc = Avx.Add(acc, Vector256.Exp(Avx.Subtract(v, mv)));
            }
            s = Vector256.Sum(acc);
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> mv = Vector128.Create(m);
            Vector128<float> acc = Vector128<float>.Zero;
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 4; i += 4)
            {
                Vector128<float> v = Vector128.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                acc += Exp128(v - mv);
            }
            s = Vector128.Sum(acc);
        }
        for (; i < n; i++) s += MathF.Exp(x[i] - m);
        return s;
    }

    public static float SumSquares(ReadOnlySpan<float> x)
    {
        int n = x.Length;
        int i = 0;
        float s = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> acc = Vector512<float>.Zero;
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 16; i += 16)
            {
                Vector512<float> v = Vector512.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                acc = Avx512F.FusedMultiplyAdd(v, v, acc);
            }
            s = Vector512.Sum(acc);
        }
        else if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> acc = Vector256<float>.Zero;
            ref float xr = ref MemoryMarshal.GetReference(x);
            bool fma = Fma.IsSupported;
            for (; i <= n - 8; i += 8)
            {
                Vector256<float> v = Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                acc = fma ? Fma.MultiplyAdd(v, v, acc) : Avx.Add(acc, Avx.Multiply(v, v));
            }
            s = Vector256.Sum(acc);
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> acc = Vector128<float>.Zero;
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 4; i += 4)
            {
                Vector128<float> v = Vector128.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                acc += v * v;
            }
            s = Vector128.Sum(acc);
        }
        for (; i < n; i++) s += x[i] * x[i];
        return s;
    }

    /// <summary>
    /// Finds the top <paramref name="k"/> (value, index) pairs in descending order from <paramref name="x"/>
    /// into <paramref name="dst"/> (which must have length &gt;= k). Uses SIMD threshold skipping so
    /// 99%+ of vocabulary logits are skipped 8 (AVX) or 4 (Vector128) at a time.
    /// Returns the number of entries written (min(k, x.Length)); dst[0].Val is the exact max.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int TopK(ReadOnlySpan<float> x, int k, Span<(float Val, int Idx)> dst)
    {
        int n = x.Length;
        int kk = Math.Min(k, n);
        if (kk <= 0) return 0;

        int count = 0;
        int i = 0;
        for (; i < kk; i++)
        {
            float v = x[i];
            int pos = count;
            while (pos > 0 && v > dst[pos - 1].Val)
            {
                dst[pos] = dst[pos - 1];
                pos--;
            }
            dst[pos] = (v, i);
            count++;
        }

        float thresh = dst[kk - 1].Val;
        ref float xr = ref MemoryMarshal.GetReference(x);

        if (Avx.IsSupported && n - i >= 8)
        {
            Vector256<float> tv = Vector256.Create(thresh);
            for (; i <= n - 8; i += 8)
            {
                Vector256<float> vec = Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                int mask = Avx.MoveMask(Avx.CompareGreaterThan(vec, tv));
                if (mask == 0) continue;
                while (mask != 0)
                {
                    int bit = System.Numerics.BitOperations.TrailingZeroCount(mask);
                    mask &= mask - 1;
                    int idx = i + bit;
                    float v = Unsafe.Add(ref xr, idx);
                    if (v > thresh)
                    {
                        int pos = kk - 1;
                        while (pos > 0 && v > dst[pos - 1].Val)
                        {
                            dst[pos] = dst[pos - 1];
                            pos--;
                        }
                        dst[pos] = (v, idx);
                        thresh = dst[kk - 1].Val;
                        tv = Vector256.Create(thresh);
                    }
                }
            }
        }
        else if (Vector128.IsHardwareAccelerated && n - i >= 4)
        {
            Vector128<float> tv = Vector128.Create(thresh);
            for (; i <= n - 4; i += 4)
            {
                Vector128<float> vec = Vector128.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                uint mask = Vector128.GreaterThan(vec, tv).ExtractMostSignificantBits();
                if (mask == 0) continue;
                while (mask != 0)
                {
                    int bit = System.Numerics.BitOperations.TrailingZeroCount(mask);
                    mask &= mask - 1;
                    int idx = i + bit;
                    float v = Unsafe.Add(ref xr, idx);
                    if (v > thresh)
                    {
                        int pos = kk - 1;
                        while (pos > 0 && v > dst[pos - 1].Val)
                        {
                            dst[pos] = dst[pos - 1];
                            pos--;
                        }
                        dst[pos] = (v, idx);
                        thresh = dst[kk - 1].Val;
                        tv = Vector128.Create(thresh);
                    }
                }
            }
        }

        for (; i < n; i++)
        {
            float v = Unsafe.Add(ref xr, i);
            if (v > thresh)
            {
                int pos = kk - 1;
                while (pos > 0 && v > dst[pos - 1].Val)
                {
                    dst[pos] = dst[pos - 1];
                    pos--;
                }
                dst[pos] = (v, i);
                thresh = dst[kk - 1].Val;
            }
        }
        return kk;
    }
}
