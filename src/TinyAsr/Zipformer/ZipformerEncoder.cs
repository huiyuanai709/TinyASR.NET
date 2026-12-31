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
    public static float[] CatCache(float[]? cache, float[] neu)
    {
        if (cache is null || cache.Length == 0) return neu;
        int keep = cache.Length;
        float[] all = new float[keep + neu.Length];
        Array.Copy(cache, 0, all, 0, keep);
        Array.Copy(neu, 0, all, keep, neu.Length);
        Array.Copy(all, all.Length - keep, cache, 0, keep);
        return all;
    }
}

sealed class FeedForward
{
    readonly Linear _inp, _out;
    public FeedForward(Linear inp, Linear output) { _inp = inp; _out = output; }
    public void AddTo(Span<float> x, int t)
    {
        int k = x.Length / t;
        float[] h = _inp.Apply(x, t);
        Acts.SwooshL(h);
        float[] o = _out.Apply(h, t);
        TensorUtil.Add(x, o);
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
        float[] y = _inProj.Apply(x, t);
        int w = y.Length / t;
        int qdim = h * qd;
        float[] k = new float[t * qdim];
        for (int i = 0; i < t; i++)
            Array.Copy(y, i * w + qdim, k, i * qdim, qdim);
        int tk = left + t;
        float[] keys = LayerState.CatCache(keyCache, k);
        int np = left + 2 * t - 1;
        float[] p = _pos.Apply(pe, np);
        float[] output = new float[h * t * tk];
        for (int hh = 0; hh < h; hh++)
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
                float max = float.NegativeInfinity;
                for (int j = 0; j < tk; j++)
                {
                    if (j < masked.Length && masked[j]) output[row + j] = float.NegativeInfinity;
                    if (output[row + j] > max) max = output[row + j];
                }
                if (float.IsNegativeInfinity(max)) max = 0;
                float s = 0;
                for (int j = 0; j < tk; j++)
                {
                    float e = MathF.Exp(output[row + j] - max);
                    output[row + j] = e;
                    s += e;
                }
                if (s > 0)
                {
                    float inv = 1f / s;
                    for (int j = 0; j < tk; j++) output[row + j] *= inv;
                }
            }
        }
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
        float[] v = LayerState.CatCache(cache, _inp.Apply(x, t));
        int d = _inp.N / _heads;
        float[] o = new float[t * _heads * d];
        int vd = _inp.N;
        for (int hh = 0; hh < _heads; hh++)
        {
            for (int i = 0; i < t; i++)
            {
                Span<float> oi = o.AsSpan(i * _heads * d + hh * d, d);
                oi.Clear();
                int wBase = hh * t * tk + i * tk;
                for (int j = 0; j < tk; j++)
                {
                    float a = wts[wBase + j];
                    if (a == 0f) continue;
                    SimdOps.AddScaled(oi, v.AsSpan(j * vd + hh * d, d), a);
                }
            }
        }
        float[] y = _out.Apply(o, t);
        TensorUtil.Add(x, y);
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
        float[] z = _inp.Apply(x, t);
        float[] xsNew = new float[t * hid];
        for (int i = 0; i < t; i++)
        {
            for (int c = 0; c < hid; c++)
                xsNew[i * hid + c] = z[i * 3 * hid + hid + c] * Acts.Tanh(z[i * 3 * hid + c]);
        }
        float[] xs = LayerState.CatCache(cache, xsNew);
        // weighted with head 0 over full (left+t) keys (SIMD axpy)
        float[] o = new float[t * hid];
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
            for (int c = 0; c < hid; c++)
                oi[c] *= z[i * 3 * hid + 2 * hid + c];
        }
        float[] y = _out.Apply(o, t);
        TensorUtil.Add(x, y);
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
        float[] z = _inp.Apply(x, t);
        try
        {
        for (int i = 0; i < t; i++)
        {
            for (int c = 0; c < d; c++)
                g[i * d + c] = z[i * 2 * d + c] * Acts.Sigmoid(z[i * 2 * d + d + c]);
        }
        pad.AsSpan(0, (lp + t) * d).Clear();
        if (cache is not null && cache.Length >= lp * d)
            Array.Copy(cache, 0, pad, 0, lp * d);
        Array.Copy(g, 0, pad, lp * d, t * d);
        if (cache is not null)
            Array.Copy(pad, (lp + t) * d - lp * d, cache, 0, lp * d);
        int half = lp + 1;
        yo.AsSpan(0, t * d).Clear();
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

            for (int c = 0; c < d; c++)
            {
                float sc = 1f;
                if (l is int lj) sc += _scale[(0 * k + lj) * d + c];
                if (rr is int rj) sc += _scale[(1 * k + rj) * d + c];
                yi[c] += btmp[c] * sc;
            }
        }
        Acts.SwooshR(yo.AsSpan(0, t * d));
        float[] y = _out.Apply(yo.AsSpan(0, t * d), t);
        TensorUtil.Add(x, y);
        }
        finally
        {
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
        float[] orig = (float[])x.Clone();
        int tk = left + t;
        float[] w = _attn.Apply(x, t, left, masked, pe, st?.Key);
        _ff1.AddTo(x, t);
        _nonlin.AddTo(x, t, w.AsSpan(0, t * tk), tk, st?.Nonlin);
        _sa1.AddTo(x, t, w, tk, st?.Val1);
        _conv1.AddTo(x, t, st?.Conv1);
        _ff2.AddTo(x, t);
        TensorUtil.Bypass(orig, x, _bypassMid);
        _sa2.AddTo(x, t, w, tk, st?.Val2);
        _conv2.AddTo(x, t, st?.Conv2);
        _ff3.AddTo(x, t);
        _norm.Apply(x);
        TensorUtil.Bypass(orig, x, _bypass);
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
        float[] orig = (float[])x.Clone();
        var (y, dt) = Downsample(x, t, d, Down);
        bool[] m2 = new bool[left + dt];
        Array.Copy(masked, 0, m2, 0, left);
        Run(Layers, y, dt, left, m2, posDim, states);
        float[] up = new float[t * d];
        for (int i = 0; i < t; i++)
            Array.Copy(y, (i / Ds) * d, up, i * d, d);
        TensorUtil.Bypass(orig, up, Combine);
        Array.Copy(up, x, Math.Min(x.Length, up.Length));
    }

    static void Run(List<Layer> layers, float[] x, int t, int left, bool[] masked, int posDim, LayerState[]? states)
    {
        int np = left + 2 * t - 1;
        float[] pe = new float[np * posDim];
        for (int i = 0; i < np; i++)
            Acts.RelPe(i - (left + t - 1), posDim, pe.AsSpan(i * posDim, posDim));
        for (int i = 0; i < layers.Count; i++)
            layers[i].Forward(x, t, left, masked, pe, states is null ? null : states[i]);
    }

    static (float[] y, int dt) Downsample(float[] x, int t, int d, float[] w)
    {
        int ds = w.Length;
        int dt = (t + ds - 1) / ds;
        float[] y = new float[dt * d];
        for (int i = 0; i < dt; i++)
        {
            for (int u = 0; u < ds; u++)
            {
                int src = Math.Min(i * ds + u, t - 1);
                for (int c = 0; c < d; c++)
                    y[i * d + c] += w[u] * x[src * d + c];
            }
        }
        return (y, dt);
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

    public static Embed Load(TzfArchive w, int d0)
    {
        float[] ow = w.Take("encoder_embed.out.weight", out int[] od);
        int ok = Fw * C3;
        if (od[0] != d0 || TensorUtil.Product(od, 1) != ok) throw new TzfException("embed.out shape");
        float[] ow2 = new float[d0 * ok];
        for (int i = 0; i < d0 * ok; i++)
        {
            int p = i % ok;
            int src = (p % C3) * Fw + p / C3;
            ow2[i] = ow[(i / ok) * ok + src];
        }
        var pw1 = TensorUtil.Linear(w, "encoder_embed.convnext.pointwise_conv1", true, null, C3);
        return new Embed(
            TensorUtil.ConvLinear(w, "encoder_embed.conv.0", 8, 1),
            TensorUtil.ConvLinear(w, "encoder_embed.conv.4", 32, 8),
            TensorUtil.ConvLinear(w, "encoder_embed.conv.7", C3, 32),
            TensorUtil.Transpose(w.Vec("encoder_embed.convnext.depthwise_conv.weight", C3 * 49), C3, 49),
            w.Vec("encoder_embed.convnext.depthwise_conv.bias", C3),
            pw1,
            TensorUtil.Linear(w, "encoder_embed.convnext.pointwise_conv2", true, C3, pw1.N),
            new Linear(ow2, d0, ok, w.Vec("encoder_embed.out.bias", d0)),
            BiasNorm.Load(w, "encoder_embed.out_norm", d0));
    }

    public (float[] x, int t) Forward(float[] feats, int t)
    {
        var (rows, tc) = Convs(feats, t, pad: 3);
        float[] z = ConvNeXt(rows, tc + 6);
        return (Finish(z, tc), tc);
    }

    /// <summary>Subsampling convs. pad=3 for full-context; pad=0 for streaming (cache supplies context).</summary>
    public (float[] rows, int tc) Convs(float[] feats, int t, int pad)
    {
        var (x0, t0, f0) = Conv3(feats, t, 80, 1, _c0, 1, 1, 1, 0);
        var (x1, t1, f1) = Conv3(x0, t0, f0, 8, _c1, 2, 2, 0, 0);
        var (rows, tc, _) = Conv3(x1, t1, f1, 32, _c2, 1, 2, 0, pad);
        return (rows, tc);
    }

    /// <summary>
    /// Streaming ConvNeXt: embedCache (3 rows) + convs output (tc rows, pad=0).
    /// Returns t=tc-3 rows and updates embedCache to the next 3-row overlap.
    /// </summary>
    public float[] ConvNeXtStream(float[] embedCache, float[] xTc, int tc, out float[] nextCache)
    {
        int row = Fw * C3;
        float[] rows = new float[(3 + tc) * row];
        Array.Copy(embedCache, 0, rows, 0, 3 * row);
        Array.Copy(xTc, 0, rows, 3 * row, tc * row);
        int t = tc - 3;
        float[] y = ConvNeXt(rows, tc + 3); // tIn=tc+3 → out t=tc-3
        nextCache = new float[3 * row];
        Array.Copy(rows, t * row, nextCache, 0, 3 * row);
        return y;
    }

    public float[] Finish(float[] z, int t)
    {
        float[] y = _out.Apply(z, t);
        _norm.Apply(y);
        return y;
    }

    float[] ConvNeXt(float[] rows, int tIn)
    {
        int t = tIn - 6;
        int row = Fw * C3;
        float[] z = new float[t * row];
        float[] y = new float[row];
        for (int i = 0; i < t; i++)
        {
            for (int f = 0; f < Fw; f++)
            {
                int f0 = Math.Max(0, 3 - f);
                int f1 = Math.Min(7, Fw + 3 - f);
                Span<float> a = y.AsSpan(f * C3, C3);
                _dwB.AsSpan().CopyTo(a);
                for (int dt = 0; dt < 7; dt++)
                {
                    for (int df = f0; df < f1; df++)
                    {
                        int ff = f + df - 3;
                        ReadOnlySpan<float> ww = _dwW.AsSpan((dt * 7 + df) * C3, C3);
                        ReadOnlySpan<float> xx = rows.AsSpan((i + dt) * row + ff * C3, C3);
                        SimdOps.AddProduct(a, ww, xx);
                    }
                }
            }
            float[] h = _pw1.Apply(y, Fw);
            Acts.SwooshL(h);
            float[] zb = _pw2.Apply(h, Fw);
            ReadOnlySpan<float> skip = rows.AsSpan((3 + i) * row, row);
            for (int c = 0; c < row; c++) zb[c] += skip[c];
            Array.Copy(zb, 0, z, i * row, row);
        }
        return z;
    }

    static (float[] y, int to, int fo) Conv3(float[] x, int t, int f, int cin, Linear lin, int st, int sf, int pf, int pad)
    {
        int to = (t - 3) / st + 1;
        int fo = (f + 2 * pf - 3) / sf + 1;
        int n = lin.N;
        int kk = 9 * cin;
        float[] col = new float[to * fo * kk];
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
        float[] yb = lin.Apply(col, to * fo);
        Acts.SwooshR(yb);
        float[] y = new float[(to + 2 * pad) * fo * n];
        Array.Copy(yb, 0, y, pad * fo * n, to * fo * n);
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
