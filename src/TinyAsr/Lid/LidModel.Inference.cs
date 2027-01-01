using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using TinyAsr.Kernels;

namespace TinyAsr.Lid;

public sealed partial class LidModel
{
    public float[] Predict(float[] audio, LidMode mode = LidMode.Fast)
    {
        int n = Math.Min(audio.Length, MaxSamples);
        int padded = mode == LidMode.Exact
            ? MaxSamples
            : Math.Max(1, (n + 2 * Hop - 1) / (2 * Hop)) * 2 * Hop;
        int frames = padded / Hop;
        float[] x = BufPool.Rent(padded);
        float[] mel = BufPool.Rent(frames * _nMels);
        try
        {
            Array.Copy(audio, 0, x, 0, n);
            if (padded > n) Array.Clear(x, n, padded - n);
            LogMelInto(x.AsSpan(0, padded), mel.AsSpan(0, frames * _nMels), frames);
            int valid = Math.Clamp(n / (2 * Hop), 1, padded / (2 * Hop));
            return Classify(mel.AsSpan(0, frames * _nMels), frames, valid);
        }
        finally
        {
            BufPool.Return(mel);
            BufPool.Return(x);
        }
    }

    public List<(string Lang, float Prob)> Top(float[] probs, int n)
    {
        int len = Math.Min(probs.Length, _langs.Count);
        int k = Math.Min(n, len);
        var best = new List<int>(k + 1);
        for (int i = 0; i < len; i++)
        {
            float p = probs[i];
            if (best.Count < k || p > probs[best[^1]])
            {
                int pos = best.FindIndex(j => p > probs[j]);
                if (pos < 0) pos = best.Count;
                best.Insert(pos, i);
                if (best.Count > k) best.RemoveAt(best.Count - 1);
            }
        }
        var result = new List<(string, float)>(best.Count);
        for (int i = 0; i < best.Count; i++) result.Add((_langs[best[i]], probs[best[i]]));
        return result;
    }

    public (string Lang, float Prob)? Detect(float[] audio, IEnumerable<string> candidates)
    {
        string[] cand = candidates is string[] arr ? arr : candidates.ToArray();
        float[] probs = Restrict(Predict(audio, LidMode.Fast), cand);
        int best = -1; float bp = float.NegativeInfinity;
        int lim = Math.Min(probs.Length, _langs.Count);
        for (int i = 0; i < lim; i++)
        {
            string li = _langs[i];
            bool ok;
            if (cand.Length == 0)
                ok = li != "other" && li != "nospeech";
            else
            {
                ok = false;
                for (int c = 0; c < cand.Length; c++)
                    if (Allows(cand[c], li)) { ok = true; break; }
            }
            if (!ok) continue;
            if (probs[i] > bp) { bp = probs[i]; best = i; }
        }
        if (best < 0) return null;
        string lang = _langs[best];
        string? listed = null;
        for (int c = 0; c < cand.Length; c++)
            if (Allows(cand[c], lang)) { listed = cand[c]; break; }
        string code = listed is not null && listed.Length >= lang.Length ? listed : lang;
        return (code, probs[best]);
    }

    public float[] Restrict(float[] probs, string[] allowed)
    {
        int n = Math.Min(probs.Length, _langs.Count);
        Span<bool> ok = n <= 512 ? stackalloc bool[n] : new bool[n];
        bool anyOk = false;
        int other = -1;
        for (int i = 0; i < n; i++)
        {
            string li = _langs[i];
            if (li == "other") other = i;
            bool match = false;
            for (int a = 0; a < allowed.Length; a++)
                if (Allows(allowed[a], li)) { match = true; break; }
            ok[i] = match;
            anyOk |= match;
        }
        if (!anyOk) return (float[])probs.Clone();
        float[] output = new float[probs.Length];
        for (int i = 0; i < n; i++)
        {
            if (ok[i] || i == other) { output[i] += probs[i]; continue; }
            int best = -1; float bp = float.NegativeInfinity;
            int[] sis = _sisters[i];
            for (int s = 0; s < sis.Length; s++)
            {
                int j = sis[s];
                if (j < n && ok[j] && probs[j] > bp) { bp = probs[j]; best = j; }
            }
            int dest = best >= 0 ? best : other;
            if (dest >= 0) output[dest] += probs[i];
        }
        float sum = 0f;
        for (int i = 0; i < output.Length; i++) sum += output[i];
        if (sum > 0f)
        {
            float inv = 1f / sum;
            for (int i = 0; i < output.Length; i++) output[i] *= inv;
        }
        return output;
    }

    static string BaseTag(string code)
    {
        int i = code.IndexOfAny(['-', '_']);
        return i < 0 ? code : code[..i];
    }

    static bool Allows(string allowed, string lang)
    {
        if (string.Equals(allowed, lang, StringComparison.OrdinalIgnoreCase)) return true;
        string baseAllowed = BaseTag(allowed);
        if (string.Equals(baseAllowed, lang, StringComparison.OrdinalIgnoreCase)) return true;
        return baseAllowed.Length == allowed.Length && string.Equals(allowed, BaseTag(lang), StringComparison.OrdinalIgnoreCase);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void LogMelInto(ReadOnlySpan<float> audio, Span<float> mel, int frames)
    {
        long last = audio.Length - 1;
        float[] power = BufPool.Rent(frames * NBins);
        try
        {
            Span<float> powerSpan = power.AsSpan(0, frames * NBins);
            Span<float> win = stackalloc float[NFft];
            for (int t = 0; t < frames; t++)
            {
                long start = (long)t * Hop - NFft / 2;
                if (start >= 0 && start + NFft <= audio.Length)
                    audio.Slice((int)start, NFft).CopyTo(win);
                else
                {
                    for (int k = 0; k < NFft; k++)
                    {
                        long i = start + k;
                        if (i < 0) i = -i;
                        if (i > last) i = 2 * last - i;
                        win[k] = audio[(int)Math.Clamp(i, 0, last)];
                    }
                }
                _fft.Power(win, powerSpan.Slice(t * NBins, NBins));
            }
            _melProj.ApplyInto(powerSpan, frames, mel);

            const float Log10E = 0.4342944819032518f;
            float max = float.NegativeInfinity;
            for (int i = 0; i < mel.Length; i++)
            {
                float v = MathF.Log(MathF.Max(mel[i], 1e-10f)) * Log10E;
                mel[i] = v;
                if (v > max) max = v;
            }
            float floor = max - 8f;
            int idx = 0;
            if (Avx.IsSupported && mel.Length >= 8)
            {
                ref float mRef = ref MemoryMarshal.GetReference(mel);
                Vector256<float> vFloor = Vector256.Create(floor);
                Vector256<float> vFour = Vector256.Create(4f);
                Vector256<float> vQuarter = Vector256.Create(0.25f);
                for (; idx <= mel.Length - 8; idx += 8)
                {
                    Vector256<float> v = Avx.Max(Vector256.LoadUnsafe(ref mRef, (nuint)idx), vFloor);
                    Avx.Multiply(Avx.Add(v, vFour), vQuarter).StoreUnsafe(ref mRef, (nuint)idx);
                }
            }
            else if (Vector128.IsHardwareAccelerated && mel.Length >= 4)
            {
                ref float mRef = ref MemoryMarshal.GetReference(mel);
                Vector128<float> vFloor = Vector128.Create(floor);
                Vector128<float> vFour = Vector128.Create(4f);
                Vector128<float> vQuarter = Vector128.Create(0.25f);
                for (; idx <= mel.Length - 4; idx += 4)
                {
                    Vector128<float> v = Vector128.Max(Vector128.LoadUnsafe(ref mRef, (nuint)idx), vFloor);
                    ((v + vFour) * vQuarter).StoreUnsafe(ref mRef, (nuint)idx);
                }
            }
            for (; idx < mel.Length; idx++)
                mel[idx] = (MathF.Max(mel[idx], floor) + 4f) * 0.25f;
        }
        finally
        {
            BufPool.Return(power);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    float[] Classify(ReadOnlySpan<float> mel, int frames, int valid)
    {
        int d = _d;
        int t = frames / 2;
        int dh = d / _heads;
        int maxFfn = 0;
        for (int li = 0; li < _layers.Count; li++)
            if (_layers[li].Fc1.N > maxFfn) maxFfn = _layers[li].Fc1.N;

        int colSize = Math.Max(frames * _nMels * 3, t * d * 3);
        float[] col = BufPool.Rent(colSize);
        float[] hConv = BufPool.Rent(frames * d);
        float[] xBuf = BufPool.Rent(t * d);
        float[] lnBuf = BufPool.Rent(t * d);
        float[] qkvBuf = BufPool.Rent(t * 3 * d);
        float[] ctxBuf = BufPool.Rent(t * d);
        float[] oBuf = BufPool.Rent(t * d);
        float[] fBuf = BufPool.Rent(Math.Max(1, t * maxFfn));
        float[] qhBuf = BufPool.Rent(t * dh);
        float[] khBuf = BufPool.Rent(t * dh);
        float[] vtBuf = BufPool.Rent(dh * t);
        float[] attBuf = BufPool.Rent(t * t);
        float[] ctxHBuf = BufPool.Rent(t * dh);
        float[] scoreBuf = BufPool.Rent(valid);
        float[] pooledBuf = BufPool.Rent(d);
        try
        {
            int c1Len = frames * _nMels * 3;
            Im2ColInto(mel, col.AsSpan(0, c1Len), frames, _nMels, frames, 1);
            Span<float> hSpan = hConv.AsSpan(0, frames * d);
            _conv1.ApplyInto(col.AsSpan(0, c1Len), frames, hSpan);
            GeluInPlace(hSpan);

            int c2Len = t * d * 3;
            Im2ColInto(hSpan, col.AsSpan(0, c2Len), frames, d, t, 2);
            Span<float> xSpan = xBuf.AsSpan(0, t * d);
            _conv2.ApplyInto(col.AsSpan(0, c2Len), t, xSpan);
            GeluInPlace(xSpan);

            int posLen = Math.Min(xSpan.Length, _pos.Length);
            AddInPlace(xSpan.Slice(0, posLen), _pos.AsSpan(0, posLen));

            int curRows = t;
            for (int li = 0; li < _layers.Count; li++)
            {
                int rows = li + 1 == _layers.Count ? valid : t;
                LayerInPlace(
                    xBuf.AsSpan(0, curRows * d), curRows, rows, _layers[li],
                    lnBuf, qkvBuf, ctxBuf, oBuf, fBuf, qhBuf, khBuf, vtBuf, attBuf, ctxHBuf);
                curRows = rows;
            }

            Span<float> xValid = xBuf.AsSpan(0, valid * d);
            LayerNorm(xValid, d, _lnOutW, _lnOutB);

            Span<float> score = scoreBuf.AsSpan(0, valid);
            float poolB0 = _poolB[0];
            ReadOnlySpan<float> poolSpan = _pool.AsSpan(0, d);
            for (int i = 0; i < valid; i++)
                score[i] = poolB0 + SimdOps.Dot(xValid.Slice(i * d, d), poolSpan);
            SimdOps.SoftmaxInPlace(score);

            Span<float> pooled = pooledBuf.AsSpan(0, d);
            pooled.Clear();
            for (int i = 0; i < valid; i++)
                SimdOps.AddScaled(pooled, xValid.Slice(i * d, d), score[i]);

            LayerNorm(pooled, d, _normW, _normB);
            float[] probs = new float[_head.N];
            _head.ApplyInto(pooled, 1, probs);
            SimdOps.SoftmaxInPlace(probs);
            return probs;
        }
        finally
        {
            BufPool.Return(pooledBuf);
            BufPool.Return(scoreBuf);
            BufPool.Return(ctxHBuf);
            BufPool.Return(attBuf);
            BufPool.Return(vtBuf);
            BufPool.Return(khBuf);
            BufPool.Return(qhBuf);
            BufPool.Return(fBuf);
            BufPool.Return(oBuf);
            BufPool.Return(ctxBuf);
            BufPool.Return(qkvBuf);
            BufPool.Return(lnBuf);
            BufPool.Return(xBuf);
            BufPool.Return(hConv);
            BufPool.Return(col);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void LayerInPlace(
        Span<float> x, int t, int rows, LidLayer l,
        float[] lnBuf, float[] qkvBuf, float[] ctxBuf, float[] oBuf, float[] fBuf,
        float[] qhBuf, float[] khBuf, float[] vtBuf, float[] attBuf, float[] ctxHBuf)
    {
        int d = _d, heads = _heads, dh = d / heads;
        int d3 = 3 * d;

        Span<float> h = lnBuf.AsSpan(0, t * d);
        x.CopyTo(h);
        LayerNorm(h, d, l.Ln1W, l.Ln1B);

        Span<float> qkv = qkvBuf.AsSpan(0, t * d3);
        l.Qkv.ApplyInto(h, t, qkv);

        Span<float> ctx = ctxBuf.AsSpan(0, rows * d);
        Span<float> qh = qhBuf.AsSpan(0, rows * dh);
        Span<float> kh = khBuf.AsSpan(0, t * dh);
        Span<float> vt = vtBuf.AsSpan(0, dh * t);
        Span<float> att = attBuf.AsSpan(0, rows * t);
        Span<float> ctxH = ctxHBuf.AsSpan(0, rows * dh);

        for (int hd = 0; hd < heads; hd++)
        {
            int col0 = hd * dh;
            for (int i = 0; i < rows; i++)
                qkv.Slice(i * d3 + col0, dh).CopyTo(qh.Slice(i * dh, dh));
            for (int j = 0; j < t; j++)
            {
                qkv.Slice(j * d3 + d + col0, dh).CopyTo(kh.Slice(j * dh, dh));
                int vBase = j * d3 + 2 * d + col0;
                for (int c = 0; c < dh; c++)
                    vt[c * t + j] = qkv[vBase + c];
            }

            // att[rows, t] = qh[rows, dh] * kh[t, dh]^T
            Gemm.MultiplyAT(qh, kh, att, rows, dh, t, null);
            for (int i = 0; i < rows; i++)
                SimdOps.SoftmaxInPlace(att.Slice(i * t, t));

            // ctxH[rows, dh] = att[rows, t] * vt[dh, t]^T
            Gemm.MultiplyAT(att, vt, ctxH, rows, t, dh, null);
            for (int i = 0; i < rows; i++)
                ctxH.Slice(i * dh, dh).CopyTo(ctx.Slice(i * d + col0, dh));
        }

        Span<float> y = x.Slice(0, rows * d);
        Span<float> o = oBuf.AsSpan(0, rows * d);
        l.O.ApplyInto(ctx, rows, o);
        AddInPlace(y, o);

        Span<float> h2 = lnBuf.AsSpan(0, rows * d);
        y.CopyTo(h2);
        LayerNorm(h2, d, l.Ln2W, l.Ln2B);

        Span<float> f = fBuf.AsSpan(0, rows * l.Fc1.N);
        l.Fc1.ApplyInto(h2, rows, f);
        GeluInPlace(f);
        l.Fc2.ApplyInto(f, rows, o);
        AddInPlace(y, o);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Im2ColInto(ReadOnlySpan<float> x, Span<float> col, int frames, int ch, int outFrames, int stride)
    {
        col.Clear();
        int rowStride = ch * 3;
        for (int t = 0; t < outFrames; t++)
        {
            int dstRow = t * rowStride;
            for (int j = 0; j < 3; j++)
            {
                int src = t * stride + j - 1;
                if (src < 0 || src >= frames) continue;
                int srcRow = src * ch;
                for (int i = 0; i < ch; i++)
                    col[dstRow + i * 3 + j] = x[srcRow + i];
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void AddInPlace(Span<float> y, ReadOnlySpan<float> x)
    {
        int n = y.Length;
        int i = 0;
        if (Avx.IsSupported && n >= 8)
        {
            ref float yRef = ref MemoryMarshal.GetReference(y);
            ref float xRef = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
                Avx.Add(Vector256.LoadUnsafe(ref yRef, (nuint)i), Vector256.LoadUnsafe(ref xRef, (nuint)i)).StoreUnsafe(ref yRef, (nuint)i);
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            ref float yRef = ref MemoryMarshal.GetReference(y);
            ref float xRef = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 4; i += 4)
                (Vector128.LoadUnsafe(ref yRef, (nuint)i) + Vector128.LoadUnsafe(ref xRef, (nuint)i)).StoreUnsafe(ref yRef, (nuint)i);
        }
        for (; i < n; i++) y[i] += x[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void GeluInPlace(Span<float> x)
    {
        // GELU(v) = 0.5 * v * (1 + tanh(sqrt(2/pi) * (v + 0.044715 * v^3)))
        // Compute inner polynomial in SIMD into a small scratch chunk, run vectorized SimdOps.TanhInPlace, then finish.
        const int Chunk = 256;
        Span<float> tmp = stackalloc float[Chunk];
        const float K0 = 0.7978845608f;
        const float K1 = 0.044715f;
        int n = x.Length;
        int offset = 0;
        while (offset < n)
        {
            int len = Math.Min(Chunk, n - offset);
            Span<float> xs = x.Slice(offset, len);
            Span<float> ts = tmp.Slice(0, len);
            int i = 0;
            if (Avx.IsSupported && len >= 8)
            {
                ref float xRef = ref MemoryMarshal.GetReference(xs);
                ref float tRef = ref MemoryMarshal.GetReference(ts);
                Vector256<float> vk0 = Vector256.Create(K0);
                Vector256<float> vk1 = Vector256.Create(K1);
                for (; i <= len - 8; i += 8)
                {
                    Vector256<float> v = Vector256.LoadUnsafe(ref xRef, (nuint)i);
                    Vector256<float> v2 = Avx.Multiply(v, v);
                    Vector256<float> v3 = Avx.Multiply(v2, v);
                    Vector256<float> inner = Fma.IsSupported
                        ? Avx.Multiply(vk0, Fma.MultiplyAdd(vk1, v3, v))
                        : Avx.Multiply(vk0, Avx.Add(v, Avx.Multiply(vk1, v3)));
                    inner.StoreUnsafe(ref tRef, (nuint)i);
                }
            }
            else if (Vector128.IsHardwareAccelerated && len >= 4)
            {
                ref float xRef = ref MemoryMarshal.GetReference(xs);
                ref float tRef = ref MemoryMarshal.GetReference(ts);
                Vector128<float> vk0 = Vector128.Create(K0);
                Vector128<float> vk1 = Vector128.Create(K1);
                for (; i <= len - 4; i += 4)
                {
                    Vector128<float> v = Vector128.LoadUnsafe(ref xRef, (nuint)i);
                    Vector128<float> v3 = v * v * v;
                    (vk0 * (v + vk1 * v3)).StoreUnsafe(ref tRef, (nuint)i);
                }
            }
            for (; i < len; i++)
            {
                float v = xs[i];
                ts[i] = K0 * (v + K1 * v * v * v);
            }

            SimdOps.TanhInPlace(ts);

            i = 0;
            if (Avx.IsSupported && len >= 8)
            {
                ref float xRef = ref MemoryMarshal.GetReference(xs);
                ref float tRef = ref MemoryMarshal.GetReference(ts);
                Vector256<float> vHalf = Vector256.Create(0.5f);
                Vector256<float> vOne = Vector256.Create(1f);
                for (; i <= len - 8; i += 8)
                {
                    Vector256<float> v = Vector256.LoadUnsafe(ref xRef, (nuint)i);
                    Vector256<float> th = Vector256.LoadUnsafe(ref tRef, (nuint)i);
                    Avx.Multiply(Avx.Multiply(vHalf, v), Avx.Add(vOne, th)).StoreUnsafe(ref xRef, (nuint)i);
                }
            }
            else if (Vector128.IsHardwareAccelerated && len >= 4)
            {
                ref float xRef = ref MemoryMarshal.GetReference(xs);
                ref float tRef = ref MemoryMarshal.GetReference(ts);
                Vector128<float> vHalf = Vector128.Create(0.5f);
                Vector128<float> vOne = Vector128.Create(1f);
                for (; i <= len - 4; i += 4)
                {
                    Vector128<float> v = Vector128.LoadUnsafe(ref xRef, (nuint)i);
                    Vector128<float> th = Vector128.LoadUnsafe(ref tRef, (nuint)i);
                    (vHalf * v * (vOne + th)).StoreUnsafe(ref xRef, (nuint)i);
                }
            }
            for (; i < len; i++)
                xs[i] = 0.5f * xs[i] * (1f + ts[i]);

            offset += len;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void LayerNorm(Span<float> x, int d, float[] w, float[] b)
    {
        int rows = x.Length / d;
        float invD = 1f / d;
        ref float wRef = ref w[0];
        ref float bRef = ref b[0];
        for (int r = 0; r < rows; r++)
        {
            Span<float> row = x.Slice(r * d, d);
            ref float rRef = ref MemoryMarshal.GetReference(row);
            float sum = 0f;
            int i = 0;
            if (Avx.IsSupported && d >= 8)
            {
                Vector256<float> vs = Vector256<float>.Zero;
                for (; i <= d - 8; i += 8)
                    vs = Avx.Add(vs, Vector256.LoadUnsafe(ref rRef, (nuint)i));
                sum = Vector256.Sum(vs);
            }
            else if (Vector128.IsHardwareAccelerated && d >= 4)
            {
                Vector128<float> vs = Vector128<float>.Zero;
                for (; i <= d - 4; i += 4)
                    vs += Vector128.LoadUnsafe(ref rRef, (nuint)i);
                sum = Vector128.Sum(vs);
            }
            for (; i < d; i++) sum += row[i];
            float mean = sum * invD;

            float varSum = 0f;
            i = 0;
            if (Avx.IsSupported && d >= 8)
            {
                Vector256<float> vm = Vector256.Create(mean);
                Vector256<float> vv = Vector256<float>.Zero;
                for (; i <= d - 8; i += 8)
                {
                    Vector256<float> z = Avx.Subtract(Vector256.LoadUnsafe(ref rRef, (nuint)i), vm);
                    vv = Fma.IsSupported ? Fma.MultiplyAdd(z, z, vv) : Avx.Add(vv, Avx.Multiply(z, z));
                }
                varSum = Vector256.Sum(vv);
            }
            else if (Vector128.IsHardwareAccelerated && d >= 4)
            {
                Vector128<float> vm = Vector128.Create(mean);
                Vector128<float> vv = Vector128<float>.Zero;
                for (; i <= d - 4; i += 4)
                {
                    Vector128<float> z = Vector128.LoadUnsafe(ref rRef, (nuint)i) - vm;
                    vv += z * z;
                }
                varSum = Vector128.Sum(vv);
            }
            for (; i < d; i++) { float z = row[i] - mean; varSum += z * z; }

            float inv = 1f / MathF.Sqrt(varSum * invD + 1e-5f);
            i = 0;
            if (Avx.IsSupported && d >= 8)
            {
                Vector256<float> vm = Vector256.Create(mean);
                Vector256<float> vi = Vector256.Create(inv);
                for (; i <= d - 8; i += 8)
                {
                    Vector256<float> z = Avx.Multiply(Avx.Subtract(Vector256.LoadUnsafe(ref rRef, (nuint)i), vm), vi);
                    Vector256<float> vw = Vector256.LoadUnsafe(ref wRef, (nuint)i);
                    Vector256<float> vb = Vector256.LoadUnsafe(ref bRef, (nuint)i);
                    Vector256<float> res = Fma.IsSupported ? Fma.MultiplyAdd(z, vw, vb) : Avx.Add(Avx.Multiply(z, vw), vb);
                    res.StoreUnsafe(ref rRef, (nuint)i);
                }
            }
            else if (Vector128.IsHardwareAccelerated && d >= 4)
            {
                Vector128<float> vm = Vector128.Create(mean);
                Vector128<float> vi = Vector128.Create(inv);
                for (; i <= d - 4; i += 4)
                {
                    Vector128<float> z = (Vector128.LoadUnsafe(ref rRef, (nuint)i) - vm) * vi;
                    (z * Vector128.LoadUnsafe(ref wRef, (nuint)i) + Vector128.LoadUnsafe(ref bRef, (nuint)i)).StoreUnsafe(ref rRef, (nuint)i);
                }
            }
            for (; i < d; i++) row[i] = (row[i] - mean) * inv * w[i] + b[i];
        }
    }
}
