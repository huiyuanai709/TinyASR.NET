using TinyAsr.Kernels;
using TinyAsr.Tzf;

namespace TinyAsr.Zipformer;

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

    public float[] Apply(ReadOnlySpan<float> x, int t, int left, ReadOnlySpan<bool> masked, ReadOnlySpan<float> pe)
    {
        int h = Heads, qd = Qd, pd = Pd;
        float[] y = _inProj.Apply(x, t);
        int w = y.Length / t;
        int qdim = h * qd;
        float[] k = new float[t * qdim];
        for (int i = 0; i < t; i++)
            Array.Copy(y, i * w + qdim, k, i * qdim, qdim);
        int tk = left + t;
        // no streaming cache in full-context path: keys are just k
        float[] keys = k;
        int np = left + 2 * t - 1;
        float[] p = _pos.Apply(pe, np);
        float[] output = new float[h * t * tk];
        for (int hh = 0; hh < h; hh++)
        {
            // content scores
            for (int i = 0; i < t; i++)
            {
                for (int j = 0; j < tk; j++)
                {
                    float sum = 0;
                    int qBase = i * w + hh * qd;
                    int kBase = j * qdim + hh * qd;
                    for (int c = 0; c < qd; c++) sum += y[qBase + c] * keys[kBase + c];
                    output[hh * t * tk + i * tk + j] = sum;
                }
            }
            // position scores
            for (int i = 0; i < t; i++)
            {
                for (int j = 0; j < tk; j++)
                {
                    int n = t - 1 - i + j;
                    float sum = 0;
                    int qBase = i * w + 2 * qdim + hh * pd;
                    int pBase = n * h * pd + hh * pd;
                    for (int c = 0; c < pd; c++) sum += y[qBase + c] * p[pBase + c];
                    output[hh * t * tk + i * tk + j] += sum;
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
                    for (int j = 0; j < tk; j++) output[row + j] /= s;
            }
        }
        return output;
    }
}

sealed class SelfAttn
{
    readonly Linear _inp, _out;
    readonly int _heads;
    public SelfAttn(Linear inp, Linear output, int heads) { _inp = inp; _out = output; _heads = heads; }

    public void AddTo(Span<float> x, int t, ReadOnlySpan<float> wts, int tk)
    {
        float[] v = _inp.Apply(x, t);
        int d = _inp.N / _heads;
        float[] o = new float[t * _heads * d];
        int vd = v.Length / t;
        for (int hh = 0; hh < _heads; hh++)
        {
            for (int i = 0; i < t; i++)
            {
                for (int c = 0; c < d; c++)
                {
                    float sum = 0;
                    for (int j = 0; j < tk; j++)
                        sum += wts[hh * t * tk + i * tk + j] * v[j * vd + hh * d + c];
                    o[i * _heads * d + hh * d + c] = sum;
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
    public NonlinAttn(Linear inp, Linear output, int hid) { _inp = inp; _out = output; _hid = hid; }

    public void AddTo(Span<float> x, int t, ReadOnlySpan<float> wts, int tk)
    {
        int hid = _hid;
        float[] z = _inp.Apply(x, t);
        float[] xs = new float[t * hid];
        for (int i = 0; i < t; i++)
        {
            for (int c = 0; c < hid; c++)
                xs[i * hid + c] = z[i * 3 * hid + hid + c] * Acts.Tanh(z[i * 3 * hid + c]);
        }
        // weighted with head 0
        float[] o = new float[t * hid];
        for (int i = 0; i < t; i++)
        {
            for (int c = 0; c < hid; c++)
            {
                float sum = 0;
                for (int j = 0; j < tk; j++)
                    sum += wts[i * tk + j] * xs[j * hid + c];
                o[i * hid + c] = sum * z[i * 3 * hid + 2 * hid + c];
            }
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

    public ConvModule(Linear inp, Linear output, float[] causalW, float[] causalB, float[] chunkW, float[] chunkB, float[] scale, int dim, int kernel)
    {
        _inp = inp; _out = output;
        _causalW = causalW; _causalB = causalB; _chunkW = chunkW; _chunkB = chunkB; _scale = scale;
        _dim = dim; _kernel = kernel;
    }

    public void AddTo(Span<float> x, int t)
    {
        int d = _dim, k = _kernel, lp = k / 2;
        float[] g = new float[t * d];
        float[] z = _inp.Apply(x, t);
        for (int i = 0; i < t; i++)
        {
            for (int c = 0; c < d; c++)
                g[i * d + c] = z[i * 2 * d + c] * Acts.Sigmoid(z[i * 2 * d + d + c]);
        }
        float[] pad = new float[(lp + t) * d];
        Array.Copy(g, 0, pad, lp * d, t * d);
        int half = lp + 1;
        float[] yo = new float[t * d];
        float[] btmp = new float[d];
        for (int i = 0; i < t; i++)
        {
            for (int c = 0; c < d; c++) yo[i * d + c] = _causalB[c];
            for (int u = 0; u < half; u++)
                for (int c = 0; c < d; c++)
                    yo[i * d + c] += _causalW[u * d + c] * pad[(i + u) * d + c];

            Array.Clear(btmp);
            for (int c = 0; c < d; c++) btmp[c] = _chunkB[c];
            int u0 = Math.Max(0, lp - i);
            int u1 = Math.Min(k, t + lp - i);
            for (int u = u0; u < u1; u++)
                for (int c = 0; c < d; c++)
                    btmp[c] += _chunkW[u * d + c] * g[(i + u - lp) * d + c];

            int? l;
            int? rr;
            if (t < k) { l = i; rr = k - t + i; }
            else { l = i < k ? i : null; rr = i >= t - k ? i - (t - k) : null; }

            for (int c = 0; c < d; c++)
            {
                float sc = 1f;
                if (l is int lj) sc += _scale[(0 * k + lj) * d + c];
                if (rr is int rj) sc += _scale[(1 * k + rj) * d + c];
                yo[i * d + c] += btmp[c] * sc;
            }
        }
        Acts.SwooshR(yo);
        float[] y = _out.Apply(yo, t);
        TensorUtil.Add(x, y);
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

    public void Forward(float[] x, int t, int left, ReadOnlySpan<bool> masked, ReadOnlySpan<float> pe)
    {
        float[] orig = (float[])x.Clone();
        int tk = left + t;
        float[] w = _attn.Apply(x, t, left, masked, pe);
        _ff1.AddTo(x, t);
        _nonlin.AddTo(x, t, w.AsSpan(0, t * tk), tk); // head 0 weights for nonlin: first t*tk of head0
        // nonlin uses wts[..t*tk] which is head 0 — AttnWeights lays out heads x t x tk, so head0 is first
        _sa1.AddTo(x, t, w, tk);
        _conv1.AddTo(x, t);
        _ff2.AddTo(x, t);
        TensorUtil.Bypass(orig, x, _bypassMid);
        _sa2.AddTo(x, t, w, tk);
        _conv2.AddTo(x, t);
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

    public void Forward(float[] x, int t, int leftFull, ReadOnlySpan<bool> maskedFull, int posDim)
    {
        int d = Dim;
        int left = leftFull / Ds;
        bool[] masked = new bool[left + t];
        for (int j = 0; j < left; j++)
            masked[j] = j * Ds < maskedFull.Length && maskedFull[j * Ds];

        if (Ds == 1)
        {
            Run(Layers, x, t, left, masked, posDim);
            return;
        }
        float[] orig = (float[])x.Clone();
        var (y, dt) = Downsample(x, t, d, Down);
        Array.Resize(ref masked, left + dt);
        Run(Layers, y, dt, left, masked, posDim);
        float[] up = new float[t * d];
        for (int i = 0; i < t; i++)
            Array.Copy(y, (i / Ds) * d, up, i * d, d);
        TensorUtil.Bypass(orig, up, Combine);
        Array.Copy(up, x, x.Length);
    }

    static void Run(List<Layer> layers, float[] x, int t, int left, bool[] masked, int posDim)
    {
        int np = left + 2 * t - 1;
        float[] pe = new float[np * posDim];
        for (int i = 0; i < np; i++)
            Acts.RelPe(i - (left + t - 1), posDim, pe.AsSpan(i * posDim, posDim));
        foreach (var layer in layers)
            layer.Forward(x, t, left, masked, pe);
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
        var (x0, t0, f0) = Conv3(feats, t, 80, 1, _c0, 1, 1, 1, 0);
        var (x1, t1, f1) = Conv3(x0, t0, f0, 8, _c1, 2, 2, 0, 0);
        var (rows, tc, _) = Conv3(x1, t1, f1, 32, _c2, 1, 2, 0, 3);
        float[] z = ConvNeXt(rows, tc + 6);
        float[] y = _out.Apply(z, tc);
        _norm.Apply(y);
        return (y, tc);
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
                        for (int c = 0; c < C3; c++) a[c] += ww[c] * xx[c];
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
