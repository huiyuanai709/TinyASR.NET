using TinyAsr.Kernels;
using TinyAsr.Tzf;

using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TinyAsr.Zipformer;

/// <summary>Streaming caches for one Zipformer layer (left-context keys / conv pads).</summary>
sealed class LayerState
{
    public float[] Key = Array.Empty<float>();
    public float[] Nonlin = Array.Empty<float>();
    public float[] Val1 = Array.Empty<float>();
    public float[] Val2 = Array.Empty<float>();
    public float[] Conv1 = Array.Empty<float>();
    public float[] Conv2 = Array.Empty<float>();

    public static LayerState[] ForStack(Stack st, int leftFull)
    {
        int left = leftFull / st.Ds;
        Layer l0 = st.Layers[0];
        int qdim = l0.Attn.Heads * l0.Attn.Qd;
        var states = new LayerState[st.Layers.Count];
        for (int i = 0; i < states.Length; i++)
        {
            states[i] = new LayerState
            {
                Key = new float[left * qdim],
                Nonlin = new float[left * l0.Nonlin.Hid],
                Val1 = new float[left * l0.Sa1.InpN],
                Val2 = new float[left * l0.Sa2.InpN],
                Conv1 = new float[(l0.Conv1.Kernel / 2) * st.Dim],
                Conv2 = new float[(l0.Conv2.Kernel / 2) * st.Dim],
            };
        }
        return states;
    }

    /// <summary>Prepend cache, return full sequence, keep last cache.Length of the result in cache.</summary>
    public static float[] CatCache(float[]? cache, float[] neu, int neuLen)
    {
        if (cache is null || cache.Length == 0) return neu;
        int keep = cache.Length;
        float[] all = BufPool.Rent(keep + neuLen);
        Array.Copy(cache, 0, all, 0, keep);
        Array.Copy(neu, 0, all, keep, neuLen);
        Array.Copy(all, keep + neuLen - keep, cache, 0, keep);
        return all;
    }
}

sealed class FeedForward
{
    readonly Linear _inp, _out;
    public FeedForward(Linear inp, Linear output) { _inp = inp; _out = output; }
    public void AddTo(Span<float> x, int t)
    {
        float[] h = _inp.ApplyPooled(x, t);
        Acts.SwooshL(h.AsSpan(0, t * _inp.N));
        float[] o = _out.ApplyPooled(h.AsSpan(0, t * _inp.N), t);
        try
        {
            TensorUtil.Add(x.Slice(0, t * _out.N), o.AsSpan(0, t * _out.N));
        }
        finally
        {
            BufPool.Return(h);
            BufPool.Return(o);
        }
    }
}

sealed class AttnWeights
{
    readonly Linear _inProj, _pos;
    public readonly int Heads, Qd, Pd;
    public AttnWeights(Linear inProj, Linear pos, int heads, int qd, int pd)
    {
        _inProj = inProj; _pos = pos; Heads = heads; Qd = qd; Pd = pd;
    }

    public float[] Apply(ReadOnlySpan<float> x, int t, int left, ReadOnlySpan<bool> masked, ReadOnlySpan<float> pe, float[]? keyCache = null)
    {
        int h = Heads, qd = Qd, pd = Pd;
        float[] y = _inProj.ApplyPooled(x, t);
        int w = _inProj.N;
        int qdim = h * qd;
        float[] k = BufPool.Rent(t * qdim);
        for (int i = 0; i < t; i++)
            Array.Copy(y, i * w + qdim, k, i * qdim, qdim);
        int tk = left + t;
        float[] keys = LayerState.CatCache(keyCache, k, t * qdim);
        int np = left + 2 * t - 1;
        float[] p = _pos.ApplyPooled(pe, np);
        float[] output = BufPool.Rent(h * t * tk);
        bool[] maskedArr = masked.ToArray();
        void HeadScores(int hh)
        {
            // content scores (SIMD dots)
            for (int i = 0; i < t; i++)
            {
                ReadOnlySpan<float> qi = y.AsSpan(i * w + hh * qd, qd);
                int row = hh * t * tk + i * tk;
                for (int j = 0; j < tk; j++)
                    output[row + j] = SimdOps.Dot(qi, keys.AsSpan(j * qdim + hh * qd, qd));
            }
            // position scores (SIMD dots)
            for (int i = 0; i < t; i++)
            {
                ReadOnlySpan<float> qi = y.AsSpan(i * w + 2 * qdim + hh * pd, pd);
                int row = hh * t * tk + i * tk;
                for (int j = 0; j < tk; j++)
                {
                    int n = t - 1 - i + j;
                    output[row + j] += SimdOps.Dot(qi, p.AsSpan(n * h * pd + hh * pd, pd));
                }
            }
            // mask + softmax
            for (int i = 0; i < t; i++)
            {
                int row = hh * t * tk + i * tk;
                Span<float> srow = output.AsSpan(row, tk);
                for (int j = 0; j < tk; j++)
                {
                    if (j < maskedArr.Length && maskedArr[j]) srow[j] = float.NegativeInfinity;
                }
                SimdOps.SoftmaxInPlaceAllowAllMasked(srow);
            }
        }
        if (!OperatingSystem.IsBrowser() && Environment.ProcessorCount > 1 && h > 1 && (long)h * t * tk * (qd + pd) >= 200_000)
            System.Threading.Tasks.Parallel.For(0, h, HeadScores);
        else
            for (int hh = 0; hh < h; hh++) HeadScores(hh);
        BufPool.Return(y);
        BufPool.Return(k);
        if (!ReferenceEquals(keys, k)) BufPool.Return(keys);
        BufPool.Return(p);
        return output;
    }
}

sealed class SelfAttn
{
    readonly Linear _inp, _out;
    readonly int _heads;
    public int InpN => _inp.N;
    public SelfAttn(Linear inp, Linear output, int heads) { _inp = inp; _out = output; _heads = heads; }

    public void AddTo(Span<float> x, int t, ReadOnlySpan<float> wts, int tk, float[]? cache = null)
    {
        float[] vin = _inp.ApplyPooled(x, t);
        float[] v = LayerState.CatCache(cache, vin, t * _inp.N);
        int d = _inp.N / _heads;
        float[] o = BufPool.Rent(t * _heads * d);
        int vd = _inp.N;
        int headsL = _heads;
        float[] wtsArr = wts.ToArray();
        void HeadMix(int hh)
        {
            for (int i = 0; i < t; i++)
            {
                Span<float> oi = o.AsSpan(i * _heads * d + hh * d, d);
                oi.Clear();
                int wBase = hh * t * tk + i * tk;
                for (int j = 0; j < tk; j++)
                {
                    float a = wtsArr[wBase + j];
                    if (a == 0f) continue;
                    SimdOps.AddScaled(oi, v.AsSpan(j * vd + hh * d, d), a);
                }
            }
        }
        if (!OperatingSystem.IsBrowser() && Environment.ProcessorCount > 1 && headsL > 1 && (long)headsL * t * tk * d >= 200_000)
            System.Threading.Tasks.Parallel.For(0, headsL, HeadMix);
        else
            for (int hh = 0; hh < headsL; hh++) HeadMix(hh);
        float[] y = _out.ApplyPooled(o.AsSpan(0, t * _heads * d), t);
        TensorUtil.Add(x.Slice(0, t * _out.N), y.AsSpan(0, t * _out.N));
        BufPool.Return(o);
        BufPool.Return(y);
        BufPool.Return(vin);
        if (!ReferenceEquals(v, vin)) BufPool.Return(v);
    }
}

sealed class NonlinAttn
{
    readonly Linear _inp, _out;
    readonly int _hid;
    public int Hid => _hid;
    public NonlinAttn(Linear inp, Linear output, int hid) { _inp = inp; _out = output; _hid = hid; }

    public void AddTo(Span<float> x, int t, ReadOnlySpan<float> wts, int tk, float[]? cache = null)
    {
        int hid = _hid;
        float[] z = _inp.ApplyPooled(x, t);
        float[] xsNew = BufPool.Rent(t * hid);
        for (int i = 0; i < t; i++)
        {
            SimdOps.MulTanh(
                xsNew.AsSpan(i * hid, hid),
                z.AsSpan(i * 3 * hid + hid, hid),
                z.AsSpan(i * 3 * hid, hid));
        }
        float[] xs = LayerState.CatCache(cache, xsNew, t * hid);
        // weighted with head 0 over full (left+t) keys (SIMD axpy)
        float[] o = BufPool.Rent(t * hid);
        for (int i = 0; i < t; i++)
        {
            Span<float> oi = o.AsSpan(i * hid, hid);
            oi.Clear();
            for (int j = 0; j < tk; j++)
            {
                float a = wts[i * tk + j];
                if (a == 0f) continue;
                SimdOps.AddScaled(oi, xs.AsSpan(j * hid, hid), a);
            }
            SimdOps.Multiply(oi, oi, z.AsSpan(i * 3 * hid + 2 * hid, hid));
        }
        float[] y = _out.ApplyPooled(o.AsSpan(0, t * hid), t);
        TensorUtil.Add(x.Slice(0, t * _out.N), y.AsSpan(0, t * _out.N));
        BufPool.Return(z);
        BufPool.Return(xsNew);
        if (!ReferenceEquals(xs, xsNew)) BufPool.Return(xs);
        BufPool.Return(o);
        BufPool.Return(y);
    }
}

sealed class ConvModule
{
    readonly Linear _inp, _out;
    readonly float[] _causalW, _causalB, _chunkW, _chunkB, _scale;
    readonly int _dim, _kernel;

    public int Dim => _dim;
    public int Kernel => _kernel;
    public ConvModule(Linear inp, Linear output, float[] causalW, float[] causalB, float[] chunkW, float[] chunkB, float[] scale, int dim, int kernel)
    {
        _inp = inp; _out = output;
        _causalW = causalW; _causalB = causalB; _chunkW = chunkW; _chunkB = chunkB; _scale = scale;
        _dim = dim; _kernel = kernel;
    }

    public void AddTo(Span<float> x, int t, float[]? cache = null)
    {
        int d = _dim, k = _kernel, lp = k / 2;
        float[] g = ArrayPool<float>.Shared.Rent(t * d);
        float[] pad = ArrayPool<float>.Shared.Rent((lp + t) * d);
        float[] yo = ArrayPool<float>.Shared.Rent(t * d);
        float[] btmp = ArrayPool<float>.Shared.Rent(d);
        float[] z = _inp.ApplyPooled(x, t);
        try
        {
        for (int i = 0; i < t; i++)
        {
            Span<float> gi = g.AsSpan(i * d, d);
            z.AsSpan(i * 2 * d + d, d).CopyTo(gi);
            SimdOps.SigmoidInPlace(gi);
            SimdOps.Multiply(gi, gi, z.AsSpan(i * 2 * d, d));
        }
        pad.AsSpan(0, (lp + t) * d).Clear();
        if (cache is not null && cache.Length >= lp * d)
            Array.Copy(cache, 0, pad, 0, lp * d);
        Array.Copy(g, 0, pad, lp * d, t * d);
        if (cache is not null)
            Array.Copy(pad, (lp + t) * d - lp * d, cache, 0, lp * d);
        int half = lp + 1;
        yo.AsSpan(0, t * d).Clear();
        float[] scaleTmp = BufPool.Rent(d);
        for (int i = 0; i < t; i++)
        {
            Span<float> yi = yo.AsSpan(i * d, d);
            _causalB.AsSpan(0, d).CopyTo(yi);
            for (int u = 0; u < half; u++)
                SimdOps.AddProduct(yi, _causalW.AsSpan(u * d, d), pad.AsSpan((i + u) * d, d));

            _chunkB.AsSpan(0, d).CopyTo(btmp);
            int u0 = Math.Max(0, lp - i);
            int u1 = Math.Min(k, t + lp - i);
            for (int u = u0; u < u1; u++)
                SimdOps.AddProduct(btmp.AsSpan(0, d), _chunkW.AsSpan(u * d, d), g.AsSpan((i + u - lp) * d, d));

            int? l;
            int? rr;
            if (t < k) { l = i; rr = k - t + i; }
            else { l = i < k ? i : null; rr = i >= t - k ? i - (t - k) : null; }

            Span<float> scv = btmp.AsSpan(0, d); // reuse after chunk conv is folded below
            // Build per-channel scale, multiply by chunk output, then add into yi.
            scaleTmp.AsSpan(0, d).Fill(1f);
            if (l is int lj)
                SimdOps.AddScaled(scaleTmp.AsSpan(0, d), _scale.AsSpan((0 * k + lj) * d, d), 1f);
            if (rr is int rj)
                SimdOps.AddScaled(scaleTmp.AsSpan(0, d), _scale.AsSpan((1 * k + rj) * d, d), 1f);
            SimdOps.Multiply(scv, btmp.AsSpan(0, d), scaleTmp.AsSpan(0, d));
            SimdOps.AddScaled(yi, scv, 1f);
        }
        BufPool.Return(scaleTmp);
        Acts.SwooshR(yo.AsSpan(0, t * d));
        float[] y = _out.ApplyPooled(yo.AsSpan(0, t * d), t);
        TensorUtil.Add(x.Slice(0, t * _out.N), y.AsSpan(0, t * _out.N));
        BufPool.Return(y);
        }
        finally
        {
            BufPool.Return(z);
            ArrayPool<float>.Shared.Return(g);
            ArrayPool<float>.Shared.Return(pad);
            ArrayPool<float>.Shared.Return(yo);
            ArrayPool<float>.Shared.Return(btmp);
        }
    }
}

sealed class Layer
{
    readonly AttnWeights _attn;
    readonly FeedForward _ff1, _ff2, _ff3;
    readonly NonlinAttn _nonlin;
    readonly SelfAttn _sa1, _sa2;
    readonly ConvModule _conv1, _conv2;
    readonly BiasNorm _norm;
    readonly float[] _bypass, _bypassMid;

    public Layer(AttnWeights attn, FeedForward ff1, FeedForward ff2, FeedForward ff3, NonlinAttn nonlin,
        SelfAttn sa1, SelfAttn sa2, ConvModule conv1, ConvModule conv2, BiasNorm norm, float[] bypass, float[] bypassMid)
    {
        _attn = attn; _ff1 = ff1; _ff2 = ff2; _ff3 = ff3; _nonlin = nonlin;
        _sa1 = sa1; _sa2 = sa2; _conv1 = conv1; _conv2 = conv2; _norm = norm;
        _bypass = bypass; _bypassMid = bypassMid;
    }

    public AttnWeights Attn => _attn;
    public NonlinAttn Nonlin => _nonlin;
    public SelfAttn Sa1 => _sa1;
    public SelfAttn Sa2 => _sa2;
    public ConvModule Conv1 => _conv1;
    public ConvModule Conv2 => _conv2;

    public void Forward(float[] x, int t, int left, ReadOnlySpan<bool> masked, ReadOnlySpan<float> pe, LayerState? st = null)
    {
        int n = t * _bypass.Length;
        float[] orig = BufPool.Rent(n);
        x.AsSpan(0, n).CopyTo(orig);
        int tk = left + t;
        float[] w = _attn.Apply(x, t, left, masked, pe, st?.Key);
        try
        {
            _ff1.AddTo(x, t);
            _nonlin.AddTo(x, t, w.AsSpan(0, t * tk), tk, st?.Nonlin);
            _sa1.AddTo(x, t, w, tk, st?.Val1);
            _conv1.AddTo(x, t, st?.Conv1);
            _ff2.AddTo(x, t);
            TensorUtil.Bypass(orig.AsSpan(0, n), x.AsSpan(0, n), _bypassMid);
            _sa2.AddTo(x, t, w, tk, st?.Val2);
            _conv2.AddTo(x, t, st?.Conv2);
            _ff3.AddTo(x, t);
            _norm.Apply(x.AsSpan(0, n));
            TensorUtil.Bypass(orig.AsSpan(0, n), x.AsSpan(0, n), _bypass);
        }
        finally
        {
            BufPool.Return(orig);
            BufPool.Return(w);
        }
    }
}

sealed class Stack
{
    public readonly List<Layer> Layers = new();
    public int Dim, Ds;
    public float[] Down = Array.Empty<float>();
    public float[] Combine = Array.Empty<float>();

    public void Forward(float[] x, int t, int leftFull, ReadOnlySpan<bool> maskedFull, int posDim, LayerState[]? states = null)
    {
        int d = Dim;
        int left = leftFull / Ds;
        int tEff = Ds == 1 ? t : (t + Ds - 1) / Ds;
        bool[] masked = new bool[left + tEff];
        for (int j = 0; j < left; j++)
            masked[j] = j * Ds < maskedFull.Length && maskedFull[j * Ds];

        if (Ds == 1)
        {
            Run(Layers, x, t, left, masked, posDim, states);
            return;
        }
        int nFull = t * d;
        float[] orig = BufPool.Rent(nFull);
        x.AsSpan(0, nFull).CopyTo(orig);
        var (y, dt, yPooled) = Downsample(x, t, d, Down);
        bool[] m2 = new bool[left + dt];
        Array.Copy(masked, 0, m2, 0, left);
        Run(Layers, y, dt, left, m2, posDim, states);
        float[] up = BufPool.Rent(t * d);
        for (int i = 0; i < t; i++)
            Array.Copy(y, (i / Ds) * d, up, i * d, d);
        TensorUtil.Bypass(orig.AsSpan(0, nFull), up.AsSpan(0, t * d), Combine);
        up.AsSpan(0, nFull).CopyTo(x.AsSpan(0, nFull));
        BufPool.Return(up);
        BufPool.Return(orig);
        if (yPooled) BufPool.Return(y);
    }

    static void Run(List<Layer> layers, float[] x, int t, int left, bool[] masked, int posDim, LayerState[]? states)
    {
        int np = left + 2 * t - 1;
        float[] pe = BufPool.Rent(np * posDim);
        for (int i = 0; i < np; i++)
            Acts.RelPe(i - (left + t - 1), posDim, pe.AsSpan(i * posDim, posDim));
        for (int i = 0; i < layers.Count; i++)
            layers[i].Forward(x, t, left, masked, pe.AsSpan(0, np * posDim), states is null ? null : states[i]);
        BufPool.Return(pe);
    }

    static (float[] y, int dt, bool pooled) Downsample(float[] x, int t, int d, float[] w)
    {
        int ds = w.Length;
        int dt = (t + ds - 1) / ds;
        float[] y = BufPool.Rent(dt * d);
        y.AsSpan(0, dt * d).Clear();
        for (int i = 0; i < dt; i++)
        {
            Span<float> yi = y.AsSpan(i * d, d);
            for (int u = 0; u < ds; u++)
            {
                int src = Math.Min(i * ds + u, t - 1);
                SimdOps.AddScaled(yi, x.AsSpan(src * d, d), w[u]);
            }
        }
        return (y, dt, true);
    }
}

sealed class Embed
{
    readonly Linear _c0, _c1, _c2, _pw1, _pw2, _out;
    readonly float[] _dwW, _dwB;
    readonly BiasNorm _norm;
    public const int Fw = 19, C3 = 128;

    public Embed(Linear c0, Linear c1, Linear c2, float[] dwW, float[] dwB, Linear pw1, Linear pw2, Linear output, BiasNorm norm)
    {
        _c0 = c0; _c1 = c1; _c2 = c2; _dwW = dwW; _dwB = dwB; _pw1 = pw1; _pw2 = pw2; _out = output; _norm = norm;
    }

    internal Linear OutLinear => _out;

    public static Embed Load(TzfArchive w, int d0)
    {
        int ok = Fw * C3;
        // Keep encoder_embed.out in its original (c, f) weight column order so INT8 weights stay
        // prepacked in QuantMatrix with zero dequantization; ConvNeXt writes z directly in (c, f) order.
        Linear output = TensorUtil.Linear(w, "encoder_embed.out", true, d0, ok);
        var pw1 = TensorUtil.Linear(w, "encoder_embed.convnext.pointwise_conv1", true, null, C3);
        return new Embed(
            TensorUtil.ConvLinear(w, "encoder_embed.conv.0", 8, 1),
            TensorUtil.ConvLinear(w, "encoder_embed.conv.4", 32, 8),
            TensorUtil.ConvLinear(w, "encoder_embed.conv.7", C3, 32),
            TensorUtil.Transpose(w.Vec("encoder_embed.convnext.depthwise_conv.weight", C3 * 49), C3, 49),
            w.Vec("encoder_embed.convnext.depthwise_conv.bias", C3),
            pw1,
            TensorUtil.Linear(w, "encoder_embed.convnext.pointwise_conv2", true, C3, pw1.N),
            output,
            BiasNorm.Load(w, "encoder_embed.out_norm", d0));
    }

    public (float[] x, int t) Forward(float[] feats, int t)
    {
        var (rows, tc) = Convs(feats, t, pad: 3);
        float[] z = ConvNeXt(rows, tc + 6);
        var result = (Finish(z, tc), tc);
        BufPool.Return(z);
        BufPool.Return(rows);
        return result;
    }

    /// <summary>Subsampling convs. pad=3 for full-context; pad=0 for streaming (cache supplies context).</summary>
    public (float[] rows, int tc) Convs(float[] feats, int t, int pad)
    {
        var (x0, t0, f0) = Conv3(feats, t, 80, 1, _c0, 1, 1, 1, 0);
        var (x1, t1, f1) = Conv3(x0, t0, f0, 8, _c1, 2, 2, 0, 0);
        BufPool.Return(x0);
        var (rows, tc, _) = Conv3(x1, t1, f1, 32, _c2, 1, 2, 0, pad);
        BufPool.Return(x1);
        return (rows, tc);
    }

    /// <summary>
    /// Streaming ConvNeXt: embedCache (3 rows) + convs output (tc rows, pad=0).
    /// Returns t=tc-3 rows and updates embedCache to the next 3-row overlap.
    /// </summary>
    public float[] ConvNeXtStream(float[] embedCache, float[] xTc, int tc, out float[] nextCache)
    {
        int row = Fw * C3;
        int rowsLen = (3 + tc) * row;
        float[] rows = BufPool.Rent(rowsLen);
        Array.Copy(embedCache, 0, rows, 0, 3 * row);
        Array.Copy(xTc, 0, rows, 3 * row, tc * row);
        int t = tc - 3;
        float[] y = ConvNeXt(rows, tc + 3); // tIn=tc+3 → out t=tc-3
        // Reuse the caller's cache buffer when it already has the right length.
        if (embedCache.Length == 3 * row)
        {
            Array.Copy(rows, t * row, embedCache, 0, 3 * row);
            nextCache = embedCache;
        }
        else
        {
            nextCache = new float[3 * row];
            Array.Copy(rows, t * row, nextCache, 0, 3 * row);
        }
        BufPool.Return(rows);
        return y;
    }

    public float[] Finish(float[] z, int t)
    {
        float[] y = _out.ApplyPooled(z, t);
        _norm.Apply(y.AsSpan(0, t * _out.N));
        return y;
    }

    float[] ConvNeXt(float[] rows, int tIn)
    {
        int t = tIn - 6;
        int row = Fw * C3;
        float[] z = BufPool.Rent(t * row);
        if (t <= 0) return z;

        const int TileT = 64;
        int tileCap = Math.Min(t, TileT);
        float[] y = BufPool.Rent(tileCap * row);
        float[] h = BufPool.Rent(tileCap * Fw * _pw1.N);
        float[] zb = BufPool.Rent(tileCap * row);
        for (int i0 = 0; i0 < t; i0 += TileT)
        {
            int tChunk = Math.Min(TileT, t - i0);
            for (int ti = 0; ti < tChunk; ti++)
            {
                int i = i0 + ti;
                int yBase = ti * row;
                for (int f = 0; f < Fw; f++)
                {
                    int f0 = Math.Max(0, 3 - f);
                    int f1 = Math.Min(7, Fw + 3 - f);
                    Span<float> a = y.AsSpan(yBase + f * C3, C3);
                    _dwB.AsSpan().CopyTo(a);
                    for (int dt = 0; dt < 7; dt++)
                    {
                        int rowBase = (i + dt) * row;
                        int wBase = dt * 7;
                        for (int df = f0; df < f1; df++)
                        {
                            int ff = f + df - 3;
                            ReadOnlySpan<float> ww = _dwW.AsSpan((wBase + df) * C3, C3);
                            ReadOnlySpan<float> xx = rows.AsSpan(rowBase + ff * C3, C3);
                            SimdOps.AddProduct(a, ww, xx);
                        }
                    }
                }
            }
            int mChunk = tChunk * Fw;
            Span<float> hSpan = h.AsSpan(0, mChunk * _pw1.N);
            Span<float> zbSpan = zb.AsSpan(0, tChunk * row);
            _pw1.ApplyInto(y.AsSpan(0, tChunk * row), mChunk, hSpan);
            Acts.SwooshL(hSpan);
            _pw2.ApplyInto(hSpan, mChunk, zbSpan);
            TensorUtil.Add(zbSpan, rows.AsSpan((3 + i0) * row, tChunk * row));

            // Transpose each frame from (f, c) to (c, f) to match encoder_embed.out's original column order.
            for (int ti = 0; ti < tChunk; ti++)
            {
                int srcBase = ti * row;
                int dstBase = (i0 + ti) * row;
                for (int f = 0; f < Fw; f++)
                {
                    int sf = srcBase + f * C3;
                    for (int c = 0; c < C3; c++)
                        z[dstBase + c * Fw + f] = zb[sf + c];
                }
            }
        }
        BufPool.Return(y);
        BufPool.Return(h);
        BufPool.Return(zb);
        return z;
    }

    static (float[] y, int to, int fo) Conv3(float[] x, int t, int f, int cin, Linear lin, int st, int sf, int pf, int pad)
    {
        int to = (t - 3) / st + 1;
        int fo = (f + 2 * pf - 3) / sf + 1;
        int n = lin.N;
        int kk = 9 * cin;
        float[] col = BufPool.Rent(to * fo * kk);
        for (int i = 0; i < to; i++)
        {
            for (int j = 0; j < fo; j++)
            {
                Span<float> row = col.AsSpan((i * fo + j) * kk, kk);
                for (int a = 0; a < 3; a++)
                {
                    for (int b = 0; b < 3; b++)
                    {
                        int tt = i * st + a;
                        int ff = j * sf + b - pf;
                        int dest = (a * 3 + b) * cin;
                        if (ff >= 0 && ff < f)
                        {
                            int s0 = (tt * f + ff) * cin;
                            Array.Copy(x, s0, col, (i * fo + j) * kk + dest, cin);
                        }
                        else
                        {
                            for (int c = 0; c < cin; c++) row[dest + c] = 0;
                        }
                    }
                }
            }
        }
        float[] yb = lin.ApplyPooled(col.AsSpan(0, to * fo * kk), to * fo);
        Acts.SwooshR(yb.AsSpan(0, to * fo * n));
        int yLen = (to + 2 * pad) * fo * n;
        float[] y = BufPool.Rent(yLen);
        y.AsSpan(0, yLen).Clear();
        Array.Copy(yb, 0, y, pad * fo * n, to * fo * n);
        BufPool.Return(col);
        BufPool.Return(yb);
        return (y, to, fo);
    }
}


static class ZipformerFactory
{
    public static Layer CreateLayer(
        AttnWeights attn, FeedForward ff1, FeedForward ff2, FeedForward ff3, NonlinAttn nonlin,
        SelfAttn sa1, SelfAttn sa2, ConvModule conv1, ConvModule conv2, BiasNorm norm, float[] bypass, float[] bypassMid)
        => new Layer(attn, ff1, ff2, ff3, nonlin, sa1, sa2, conv1, conv2, norm, bypass, bypassMid);

    public static AttnWeights CreateAttn(Linear inp, Linear pos, int heads, int qd, int pd)
        => new AttnWeights(inp, pos, heads, qd, pd);

    public static FeedForward CreateFf(Linear inp, Linear output) => new FeedForward(inp, output);
    public static NonlinAttn CreateNonlin(Linear inp, Linear output, int hid) => new NonlinAttn(inp, output, hid);
    public static SelfAttn CreateSa(Linear inp, Linear output, int heads) => new SelfAttn(inp, output, heads);
    public static ConvModule CreateConv(Linear inp, Linear output, float[] causalW, float[] causalB, float[] chunkW, float[] chunkB, float[] scale, int dim, int kernel)
        => new ConvModule(inp, output, causalW, causalB, chunkW, chunkB, scale, dim, kernel);
}
