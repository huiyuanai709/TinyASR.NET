using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TinyAsr.Kernels;

/// <summary>.NET 11 SIMD helpers: AVX2/FMA baseline, AVX-512 when available.</summary>
public static class SimdOps
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int n = a.Length;
        if (n != b.Length) throw new ArgumentException("length");
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> acc = Vector512<float>.Zero;
            ref float ar = ref MemoryMarshal.GetReference(a);
            ref float br = ref MemoryMarshal.GetReference(b);
            for (; i <= n - 16; i += 16)
                acc = Avx512F.FusedMultiplyAdd(
                    Vector512.LoadUnsafe(ref Unsafe.Add(ref ar, i)),
                    Vector512.LoadUnsafe(ref Unsafe.Add(ref br, i)),
                    acc);
            float sum = Vector512.Sum(acc);
            for (; i < n; i++) sum += a[i] * b[i];
            return sum;
        }
        if (Avx2.IsSupported && n >= 8)
        {
            bool fma = Fma.IsSupported;
            Vector256<float> acc = Vector256<float>.Zero;
            ref float ar = ref MemoryMarshal.GetReference(a);
            ref float br = ref MemoryMarshal.GetReference(b);
            for (; i <= n - 8; i += 8)
            {
                Vector256<float> va = Vector256.LoadUnsafe(ref Unsafe.Add(ref ar, i));
                Vector256<float> vb = Vector256.LoadUnsafe(ref Unsafe.Add(ref br, i));
                acc = fma ? Fma.MultiplyAdd(va, vb, acc) : Avx.Add(Avx.Multiply(va, vb), acc);
            }
            float sum = Vector256.Sum(acc);
            for (; i < n; i++) sum += a[i] * b[i];
            return sum;
        }
        {
            float sum = 0;
            for (; i < n; i++) sum += a[i] * b[i];
            return sum;
        }
    }

    /// <summary>y[i] += a * x[i]</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void AddScaled(Span<float> y, ReadOnlySpan<float> x, float a)
    {
        int n = y.Length;
        if (x.Length < n) throw new ArgumentException("length");
        if (a == 0f) return;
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
            for (; i < n; i++) y[i] += a * x[i];
            return;
        }
        if (Avx2.IsSupported && n >= 8)
        {
            bool fma = Fma.IsSupported;
            Vector256<float> av = Vector256.Create(a);
            ref float yr = ref MemoryMarshal.GetReference(y);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                ref float yd = ref Unsafe.Add(ref yr, i);
                Vector256<float> prev = Vector256.LoadUnsafe(ref yd);
                Vector256<float> xv = Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                (fma ? Fma.MultiplyAdd(xv, av, prev) : Avx.Add(Avx.Multiply(xv, av), prev)).StoreUnsafe(ref yd);
            }
            for (; i < n; i++) y[i] += a * x[i];
            return;
        }
        for (; i < n; i++) y[i] += a * x[i];
    }

    /// <summary>y[i] += w[i] * x[i] (same length)</summary>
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
            for (; i < n; i++) y[i] += w[i] * x[i];
            return;
        }
        if (Avx2.IsSupported && n >= 8)
        {
            bool fma = Fma.IsSupported;
            ref float yr = ref MemoryMarshal.GetReference(y);
            ref float wr = ref MemoryMarshal.GetReference(w);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                ref float yd = ref Unsafe.Add(ref yr, i);
                Vector256<float> prev = Vector256.LoadUnsafe(ref yd);
                Vector256<float> wv = Vector256.LoadUnsafe(ref Unsafe.Add(ref wr, i));
                Vector256<float> xv = Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                (fma ? Fma.MultiplyAdd(wv, xv, prev) : Avx.Add(Avx.Multiply(wv, xv), prev)).StoreUnsafe(ref yd);
            }
            for (; i < n; i++) y[i] += w[i] * x[i];
            return;
        }
        for (; i < n; i++) y[i] += w[i] * x[i];
    }

    /// <summary>dst[i] = a[i] * b[i]</summary>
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
                Avx512F.Multiply(
                    Vector512.LoadUnsafe(ref Unsafe.Add(ref ar, i)),
                    Vector512.LoadUnsafe(ref Unsafe.Add(ref br, i))).StoreUnsafe(ref Unsafe.Add(ref dr, i));
            for (; i < n; i++) dst[i] = a[i] * b[i];
            return;
        }
        if (Avx.IsSupported && n >= 8)
        {
            ref float dr = ref MemoryMarshal.GetReference(dst);
            ref float ar = ref MemoryMarshal.GetReference(a);
            ref float br = ref MemoryMarshal.GetReference(b);
            for (; i <= n - 8; i += 8)
                Avx.Multiply(
                    Vector256.LoadUnsafe(ref Unsafe.Add(ref ar, i)),
                    Vector256.LoadUnsafe(ref Unsafe.Add(ref br, i))).StoreUnsafe(ref Unsafe.Add(ref dr, i));
            for (; i < n; i++) dst[i] = a[i] * b[i];
            return;
        }
        for (; i < n; i++) dst[i] = a[i] * b[i];
    }

    /// <summary>dst[i] += src[i] * scale</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void AddScaledInPlace(Span<float> dst, float scale)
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
            for (; i < n; i++) dst[i] *= scale;
            return;
        }
        if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> s = Vector256.Create(scale);
            ref float dr = ref MemoryMarshal.GetReference(dst);
            for (; i <= n - 8; i += 8)
            {
                ref float d = ref Unsafe.Add(ref dr, i);
                Avx.Multiply(Vector256.LoadUnsafe(ref d), s).StoreUnsafe(ref d);
            }
            for (; i < n; i++) dst[i] *= scale;
            return;
        }
        for (; i < n; i++) dst[i] *= scale;
    }

    public static float Max(ReadOnlySpan<float> x)
    {
        float m = float.NegativeInfinity;
        int i = 0;
        int n = x.Length;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> vmax = Vector512.Create(float.NegativeInfinity);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 16; i += 16)
                vmax = Avx512F.Max(vmax, Vector512.LoadUnsafe(ref Unsafe.Add(ref xr, i)));
            for (int k = 0; k < 16; k++)
                if (vmax[k] > m) m = vmax[k];
        }
        else if (Avx.IsSupported && n >= 8)
        {
            Vector256<float> vmax = Vector256.Create(float.NegativeInfinity);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
                vmax = Avx.Max(vmax, Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, i)));
            for (int k = 0; k < 8; k++)
                if (vmax[k] > m) m = vmax[k];
        }
        for (; i < n; i++)
            if (x[i] > m) m = x[i];
        return m;
    }

    /// <summary>In-place softmax. Exp uses Vector256.Exp when AVX is available.</summary>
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
        for (; i < n; i++) dst[i] *= scale;
    }

    public static void SigmoidInPlace(Span<float> x)
    {
        int i = 0;
        int n = x.Length;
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
        for (; i < n; i++)
            x[i] = 1f / (1f + MathF.Exp(-x[i]));
    }

    public static void Silu(Span<float> x)
    {
        int i = 0;
        int n = x.Length;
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
        for (; i < n; i++)
        {
            float v = x[i];
            x[i] = v * (1f / (1f + MathF.Exp(-v)));
        }
    }

    /// <summary>softplus(x) = max(x,0) + log(1 + exp(-|x|))</summary>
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
        int i = 0;
        int n = x.Length;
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
        for (; i < n; i++)
        {
            float v = x[i];
            float sp = MathF.Max(v - shift, 0f) + MathF.Log(1f + MathF.Exp(-MathF.Abs(v - shift)));
            x[i] = sp - 0.08f * v - c;
        }
    }

    public static void Swash(Span<float> x)
    {
        int i = 0;
        int n = x.Length;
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
        for (; i < n; i++)
        {
            float v = x[i];
            float sp = MathF.Max(4f * v - 1f, 0f) + MathF.Log(1f + MathF.Exp(-MathF.Abs(4f * v - 1f)));
            x[i] = 0.25f * sp - 0.08f * v - 0.07831542f;
        }
    }

    /// <summary>dst[i] = src[i] * tanh(src2[i]). Uses a stable exp form of tanh.</summary>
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
        for (; i < n; i++)
            dst[i] = src[i] * MathF.Tanh(tanhSrc[i]);
    }

    /// <summary>In-place tanh using the same stable exp form as MulTanh.</summary>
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
        for (; i < n; i++)
            x[i] = MathF.Tanh(x[i]);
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
        for (; i < n; i++) s += MathF.Exp(x[i] - m);
        return s;
    }

    /// <summary>Sum of squares. Accumulation order may differ from a scalar loop.</summary>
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
            bool fma = Fma.IsSupported;
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                Vector256<float> v = Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                acc = fma ? Fma.MultiplyAdd(v, v, acc) : Avx.Add(acc, Avx.Multiply(v, v));
            }
            s = Vector256.Sum(acc);
        }
        for (; i < n; i++) s += x[i] * x[i];
        return s;
    }

}
