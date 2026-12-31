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
}
