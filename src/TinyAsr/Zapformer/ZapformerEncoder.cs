using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Buffers;
using TinyAsr.Kernels;
using TinyAsr.Tzf;

namespace TinyAsr.Zapformer;

/// <summary>Zapformer (zapformer_v10, causal) encoder — port of tinyasr zapformer.rs.</summary>
public sealed class ZapEncoder
{
    const int Fw = 19;
    const int C3 = 128;
    const int NumFreqs = 64;

    readonly ZapEmbed _embed;
    readonly List<ZapStack> _stacks;
    readonly RmsNorm _outNorm;
    public int D0 { get; }
    public int EncDim { get; }
    readonly int _dsMax;
    readonly int _outDs;

    ZapEncoder(ZapEmbed embed, List<ZapStack> stacks, RmsNorm outNorm, int d0, int encDim, int dsMax, int outDs)
    {
        _embed = embed;
        _stacks = stacks;
        _outNorm = outNorm;
        D0 = d0;
        EncDim = encDim;
        _dsMax = dsMax;
        _outDs = outDs;
    }

    public static ZapEncoder Load(TzfArchive w)
    {
        int ns = w.C("n_stacks", 1, 16);
        int d0 = w.C("encoder_dim.0", 4, 4096);
        int outDs = w.Config.ContainsKey("output_downsampling_factor")
            ? w.C("output_downsampling_factor", 1, 16)
            : 2;
        int encDim = checked(d0 * outDs);

        var stacks = new List<ZapStack>(ns);
        int dsMax = 1;
        for (int s = 0; s < ns; s++)
        {
            int dim = w.C($"encoder_dim.{s}", 4, 4096);
            int nl = w.C($"num_encoder_layers.{s}", 1, 64);
            int ds = w.C($"downsampling_factor.{s}", 1, 64);
            int heads = w.C($"num_heads.{s}", 1, 64);
            int qd = w.C($"query_head_dim.{s}", 1, 1024);
            int vd = w.C($"value_head_dim.{s}", 1, 1024);
            int pd = w.C($"pos_head_dim.{s}", 1, 1024);
            int kernel = w.C($"cnn_module_kernel.{s}", 0, 255);
            dsMax = Math.Max(dsMax, ds);

            string bas = $"encoder.encoders.{s}";
            int fullDim = checked(d0 * ds);
            Linear proj;
            Linear projT;
            if (w.TryTakeQuant(bas + ".proj.weight", out QuantMatrix qproj, out int[] pdShape))
            {
                if (pdShape[0] != dim || TensorUtil.Product(pdShape, 1) != fullDim)
                    throw new TzfException($"zap proj shape mismatch stack {s}");
                proj = new Linear(qproj, null);
                float[] pw = qproj.Materialize();
                float[] pwt = TensorUtil.Transpose(pw, dim, fullDim);
                projT = new Linear(pwt, fullDim, dim, null);
            }
            else
            {
                float[] pw = w.Take(bas + ".proj.weight", out int[] shape);
                if (shape[0] != dim || TensorUtil.Product(shape, 1) != fullDim)
                    throw new TzfException($"zap proj shape mismatch stack {s}");
                float[] pwt = TensorUtil.Transpose(pw, dim, fullDim);
                proj = new Linear(pw, dim, fullDim, null);
                projT = new Linear(pwt, fullDim, dim, null);
            }

            float inputScale = w.Scalar(bas + ".input_scale");
            if (!float.IsFinite(inputScale)) throw new TzfException("input_scale");
            float[] residualScales = w.Vec(bas + ".residual_scales", nl + 1);

            var layers = new List<ZapLayer>(nl);
            for (int l = 0; l < nl; l++)
            {
                string p = $"{bas}.layers.{l}";
                ZapFfn ff1 = ZapFfn.Load(w, p + ".feed_forward1", dim);
                ZapAttn attn = ZapAttn.Load(w, p + ".self_attn", dim, heads, qd, pd, vd);
                ZapConv? conv = null;
                ZapFfn? ff2 = null;
                if (kernel > 0)
                {
                    conv = ZapConv.Load(w, p + ".conv_module", dim, kernel);
                    ff2 = ZapFfn.Load(w, p + ".feed_forward2", dim);
                }
                CausalSeqNorm norm = CausalSeqNorm.Load(w, p + ".norm");
                layers.Add(new ZapLayer(ff1, attn, conv, ff2, norm));
            }

            stacks.Add(new ZapStack(ds, dim, proj, projT, inputScale, residualScales, layers));
        }

        if (dsMax % outDs != 0) throw new TzfException("ds_max not divisible by out_ds");
        RmsNorm outNorm = RmsNorm.Load(w, "encoder.out_norm");
        ZapEmbed embed = ZapEmbed.Load(w, d0);
        return new ZapEncoder(embed, stacks, outNorm, d0, encDim, dsMax, outDs);
    }

    /// <summary>
    /// Encode fbank (t x 80) -> (t_out x enc_dim).
    /// chunkSize==0 full context; chunkSize&gt;0 causal chunked streaming with leftFrames.
    /// </summary>

    public (float[] Enc, int T) Encode(ReadOnlySpan<float> feats, int t, ReadOnlySpan<float> langVec, int chunkSize, int leftFrames)
    {
        if (t < 7 || feats.Length < t * 80 || langVec.Length != D0)
            return (Array.Empty<float>(), 0);

        var (e, tc) = _embed.Forward(feats, t);
        if (tc == 0) return (Array.Empty<float>(), 0);

        for (int i = 0; i < tc; i++)
            TensorUtil.Add(e.AsSpan(i * D0, D0), langVec);

        int tPad = ((tc + _dsMax - 1) / _dsMax) * _dsMax;
        if (tPad > tc)
        {
            float[] padded = BufPool.Rent(tPad * D0);
            e.AsSpan(0, tc * D0).CopyTo(padded);
            for (int i = tc; i < tPad; i++)
                e.AsSpan((tc - 1) * D0, D0).CopyTo(padded.AsSpan(i * D0, D0));
            BufPool.Return(e);
            e = padded;
        }

        int leftChunks = chunkSize > 0 ? leftFrames / chunkSize : 0;
        foreach (ZapStack st in _stacks)
            st.Forward(e, tPad, D0, chunkSize, leftChunks);

        int tOut = (tc + _outDs - 1) / _outDs;
        _outNorm.Apply(e.AsSpan(0, tOut * EncDim), EncDim);
        return (e, tOut);
    }
}

sealed class RmsNorm
{
    readonly float _scale;
    readonly float _eps2;

    RmsNorm(float scale, float eps2) { _scale = scale; _eps2 = eps2; }

    public static RmsNorm Load(TzfArchive w, string key)
    {
        float scale = w.Scalar(key + ".scale");
        float eps = w.Scalar(key + ".eps");
        if (!float.IsFinite(scale) || !float.IsFinite(eps)) throw new TzfException(key);
        return new RmsNorm(scale, MathF.Max(eps * eps, 1e-12f));
    }

    public void Apply(Span<float> x, int d)
    {
        float invD = 1f / d;
        for (int i = 0; i < x.Length; i += d)
        {
            Span<float> row = x.Slice(i, d);
            float s = SimdOps.SumSquares(row);
            float mult = _scale / MathF.Sqrt(s * invD + _eps2);
            SimdOps.ScaleInPlace(row, mult);
        }
    }
}

sealed class CausalSeqNorm
{
    readonly float _scale, _offset, _ballastFrames, _ballastSum;

    CausalSeqNorm(float scale, float offset, float ballastFrames, float ballastSum)
    {
        _scale = scale; _offset = offset; _ballastFrames = ballastFrames; _ballastSum = ballastSum;
    }

    public static CausalSeqNorm Load(TzfArchive w, string key)
    {
        float scale = w.Scalar(key + ".scale");
        float offset = w.Scalar(key + ".offset");
        float ballastRms = w.Scalar(key + ".ballast_rms");
        float bfRaw = w.Scalar(key + ".ballast_frames");
        if (!float.IsFinite(scale) || !float.IsFinite(offset) || !float.IsFinite(ballastRms) || !float.IsFinite(bfRaw))
            throw new TzfException(key);
        float ballastFrames = 100f * MathF.Abs(bfRaw);
        float ballastSum = ballastFrames * ballastRms * ballastRms;
        return new CausalSeqNorm(scale, offset, ballastFrames, ballastSum);
    }

    public void Apply(Span<float> x, int d)
    {
        float invD = 1f / d;
        float run = _ballastSum;
        int t = x.Length / d;
        for (int ti = 0; ti < t; ti++)
        {
            Span<float> row = x.Slice(ti * d, d);
            float s = SimdOps.SumSquares(row);
            run += s * invD;
            float len = _ballastFrames + (ti + 1);
            float mult = _scale * MathF.Sqrt(len / MathF.Max(run, 1e-12f)) + _offset;
            SimdOps.ScaleInPlace(row, mult);
        }
    }
}

sealed class ZapEmbed
{
    const int Fw = 19, C3 = 128;
    readonly Linear _c0, _c1, _c2, _pw1, _pw2, _out;
    readonly float[] _dwW, _dwB;

    ZapEmbed(Linear c0, Linear c1, Linear c2, float[] dwW, float[] dwB, Linear pw1, Linear pw2, Linear output)
    {
        _c0 = c0; _c1 = c1; _c2 = c2; _dwW = dwW; _dwB = dwB; _pw1 = pw1; _pw2 = pw2; _out = output;
    }

    public static ZapEmbed Load(TzfArchive w, int d0)
    {
        int ok = Fw * C3;
        Linear output;
        if (w.TryTakeQuant("encoder_embed.out.weight", out QuantMatrix qout, out int[] od))
        {
            if (od[0] != d0 || TensorUtil.Product(od, 1) != ok)
                throw new TzfException("encoder_embed.out.weight shape");
            // perm: p -> (p % C3) * Fw + p / C3  (same as Zipformer)
            QuantMatrix permuted = qout.PermuteColumns(p => (p % C3) * Fw + p / C3);
            output = new Linear(permuted, w.Vec("encoder_embed.out.bias", d0));
        }
        else
        {
            float[] ow = w.Take("encoder_embed.out.weight", out int[] shape);
            if (shape[0] != d0 || TensorUtil.Product(shape, 1) != ok)
                throw new TzfException("encoder_embed.out.weight shape");
            float[] perm = new float[d0 * ok];
            for (int i = 0; i < d0 * ok; i++)
            {
                int p = i % ok;
                int j = i / ok;
                int src = (p % C3) * Fw + p / C3;
                perm[i] = ow[j * ok + src];
            }
            output = new Linear(perm, d0, ok, w.Vec("encoder_embed.out.bias", d0));
        }

        var pw1 = TensorUtil.Linear(w, "encoder_embed.convnext.pointwise_conv1", true, null, C3);
        return new ZapEmbed(
            TensorUtil.ConvLinear(w, "encoder_embed.conv.0", 16, 1),
            TensorUtil.ConvLinear(w, "encoder_embed.conv.3", 64, 16),
            TensorUtil.ConvLinear(w, "encoder_embed.conv.5", C3, 64),
            TensorUtil.Transpose(w.Vec("encoder_embed.convnext.depthwise_conv.weight", C3 * 49), C3, 49),
            w.Vec("encoder_embed.convnext.depthwise_conv.bias", C3),
            pw1,
            TensorUtil.Linear(w, "encoder_embed.convnext.pointwise_conv2", true, C3, pw1.N),
            output);
    }

    public (float[] X, int T) Forward(ReadOnlySpan<float> feats, int t)
    {
        var (x0, t0, f0) = Conv3Swash(feats, t, 80, _c0, cin: 1, st: 1, sf: 1, pf: 1, pad: 0);
        var (x1, t1, f1) = Conv3Swash(x0, t0, f0, _c1, cin: 16, st: 2, sf: 2, pf: 0, pad: 0);
        BufPool.Return(x0);
        // ConvNeXt uses symmetric padding (3,3) in time and freq
        var (rows, tc, _) = Conv3Swash(x1, t1, f1, _c2, cin: 64, st: 1, sf: 2, pf: 0, pad: 3);
        BufPool.Return(x1);

        const int TileT = 64;
        int row = Fw * C3;
        int tileCap = Math.Min(tc, TileT);
        float[] z = BufPool.Rent(tc * row);
        float[] y = BufPool.Rent(tileCap * row);
        float[] h = BufPool.Rent(tileCap * Fw * _pw1.N);
        for (int i0 = 0; i0 < tc; i0 += TileT)
        {
            int tChunk = Math.Min(TileT, tc - i0);
            for (int ti = 0; ti < tChunk; ti++)
            {
                int i = i0 + ti;
                int yBase = ti * row;
                for (int f = 0; f < Fw; f++)
                {
                    Span<float> a = y.AsSpan(yBase + f * C3, C3);
                    _dwB.AsSpan().CopyTo(a);
                    int f0b = 3 - Math.Min(3, f);
                    int f1b = Math.Min(7, Fw + 3 - f);
                    for (int dt = 0; dt < 7; dt++)
                    {
                        int rowBase = (i + dt) * row;
                        int wBase = dt * 7;
                        for (int df = f0b; df < f1b; df++)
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
            Span<float> zSpan = z.AsSpan(i0 * row, tChunk * row);
            _pw1.ApplyInto(y.AsSpan(0, tChunk * row), mChunk, hSpan);
            Acts.Swash(hSpan);
            _pw2.ApplyInto(hSpan, mChunk, zSpan);
            TensorUtil.Add(zSpan, rows.AsSpan((3 + i0) * row, tChunk * row));
        }

        float[] output = _out.ApplyPooled(z.AsSpan(0, tc * row), tc);
        SimdOps.ScaleInPlace(output.AsSpan(0, tc * _out.N), 0.15f);
        BufPool.Return(z);
        BufPool.Return(y);
        BufPool.Return(h);
        BufPool.Return(rows);
        return (output, tc);
    }

    static (float[] Y, int To, int Fo) Conv3Swash(ReadOnlySpan<float> x, int t, int f, Linear lin, int cin, int st, int sf, int pf, int pad)
    {
        int to = (t - 3) / st + 1;
        int fo = (f + 2 * pf - 3) / sf + 1;
        int n = lin.N;
        int bodyLen = to * fo * n;
        int padLen = pad * fo * n;
        int yLen = bodyLen + 2 * padLen;
        float[] y = BufPool.Rent(yLen);
        if (pad > 0)
        {
            y.AsSpan(0, padLen).Clear();
            y.AsSpan(padLen + bodyLen, padLen).Clear();
        }

        int k = 9 * cin;
        int m = to * fo;
        float[] col = BufPool.Rent(m * k);
        if (pf == 0)
        {
            int block3 = 3 * cin;
            int fStride = f * cin;
            int sfStride = sf * cin;
            for (int i = 0; i < to; i++)
            {
                int t0 = i * st;
                int xRow0 = t0 * fStride;
                int xRow1 = xRow0 + fStride;
                int xRow2 = xRow1 + fStride;
                int dstBase = i * fo * k;
                for (int j = 0; j < fo; j++)
                {
                    int xOff = j * sfStride;
                    int dOff = dstBase + j * k;
                    x.Slice(xRow0 + xOff, block3).CopyTo(col.AsSpan(dOff, block3));
                    x.Slice(xRow1 + xOff, block3).CopyTo(col.AsSpan(dOff + block3, block3));
                    x.Slice(xRow2 + xOff, block3).CopyTo(col.AsSpan(dOff + 2 * block3, block3));
                }
            }
        }
        else if (cin == 1 && pf == 1 && sf == 1)
        {
            for (int i = 0; i < to; i++)
            {
                int t0 = i * st;
                int r0 = t0 * f;
                int r1 = r0 + f;
                int r2 = r1 + f;
                int dstBase = i * fo * 9;
                // j == 0 (left edge: b=0 is padded 0)
                {
                    int d = dstBase;
                    col[d + 0] = 0f; col[d + 1] = x[r0]; col[d + 2] = x[r0 + 1];
                    col[d + 3] = 0f; col[d + 4] = x[r1]; col[d + 5] = x[r1 + 1];
                    col[d + 6] = 0f; col[d + 7] = x[r2]; col[d + 8] = x[r2 + 1];
                }
                for (int j = 1; j < fo - 1; j++)
                {
                    int d = dstBase + j * 9;
                    int fj = j - 1;
                    col[d + 0] = x[r0 + fj]; col[d + 1] = x[r0 + fj + 1]; col[d + 2] = x[r0 + fj + 2];
                    col[d + 3] = x[r1 + fj]; col[d + 4] = x[r1 + fj + 1]; col[d + 5] = x[r1 + fj + 2];
                    col[d + 6] = x[r2 + fj]; col[d + 7] = x[r2 + fj + 1]; col[d + 8] = x[r2 + fj + 2];
                }
                // j == fo - 1 (right edge: b=2 is padded 0)
                if (fo > 1)
                {
                    int j = fo - 1;
                    int d = dstBase + j * 9;
                    int fj = j - 1;
                    col[d + 0] = x[r0 + fj]; col[d + 1] = x[r0 + fj + 1]; col[d + 2] = 0f;
                    col[d + 3] = x[r1 + fj]; col[d + 4] = x[r1 + fj + 1]; col[d + 5] = 0f;
                    col[d + 6] = x[r2 + fj]; col[d + 7] = x[r2 + fj + 1]; col[d + 8] = 0f;
                }
            }
        }
        else
        {
            for (int i = 0; i < to; i++)
            {
                for (int j = 0; j < fo; j++)
                {
                    Span<float> row = col.AsSpan((i * fo + j) * k, k);
                    for (int a = 0; a < 3; a++)
                    {
                        for (int b = 0; b < 3; b++)
                        {
                            int tt = i * st + a;
                            int ff = j * sf + b - pf;
                            Span<float> d = row.Slice((a * 3 + b) * cin, cin);
                            if (ff >= 0 && ff < f)
                            {
                                int s0 = (tt * f + ff) * cin;
                                x.Slice(s0, cin).CopyTo(d);
                            }
                            else d.Clear();
                        }
                    }
                }
            }
        }

        Span<float> yBody = y.AsSpan(padLen, bodyLen);
        lin.ApplyInto(col.AsSpan(0, m * k), m, yBody);
        Acts.Swash(yBody);
        BufPool.Return(col);
        return (y, to, fo);
    }
}

sealed class ZapFfn
{
    readonly Linear _in, _out;
    ZapFfn(Linear inp, Linear output) { _in = inp; _out = output; }

    public static ZapFfn Load(TzfArchive w, string p, int dim)
    {
        Linear inp = TensorUtil.Linear(w, p + ".in_proj", true, null, dim);
        Linear output = TensorUtil.Linear(w, p + ".out_proj", true, dim, inp.N);
        return new ZapFfn(inp, output);
    }

    public float[] Forward(ReadOnlySpan<float> x, int t)
    {
        float[] h = _in.ApplyPooled(x, t);
        Acts.Silu(h.AsSpan(0, t * _in.N));
        float[] o = _out.ApplyPooled(h.AsSpan(0, t * _in.N), t);
        BufPool.Return(h);
        return o;
    }
}

sealed class ZapConv
{
    readonly Linear _inProj, _outProj;
    readonly float[] _dwW, _wmW;
    readonly int _dim, _kernel;

    ZapConv(Linear inProj, float[] dwW, float[] wmW, Linear outProj, int dim, int kernel)
    {
        _inProj = inProj; _dwW = dwW; _wmW = wmW; _outProj = outProj; _dim = dim; _kernel = kernel;
    }

    public static ZapConv Load(TzfArchive w, string p, int dim, int kernel)
    {
        return new ZapConv(
            TensorUtil.Linear(w, p + ".in_proj", true, 2 * dim, dim),
            TensorUtil.Transpose(w.Vec(p + ".depthwise_conv.weight", dim * kernel), dim, kernel),
            w.Vec(p + ".weighted_mean.weights", dim),
            TensorUtil.Linear(w, p + ".out_proj", true, dim, dim),
            dim, kernel);
    }

    public float[] Forward(ReadOnlySpan<float> x, int t)
    {
        int d = _dim, k = _kernel, leftPad = k - 1;
        float[] xs = BufPool.Rent(x.Length);
        x.CopyTo(xs);
        SimdOps.ScaleInPlace(xs.AsSpan(0, x.Length), 3f);
        float[] xy = _inProj.ApplyPooled(xs.AsSpan(0, x.Length), t);
        float[] xPart = BufPool.Rent(t * d);
        float[] yGate = BufPool.Rent(t * d);
        for (int i = 0; i < t; i++)
        {
            Array.Copy(xy, i * 2 * d, xPart, i * d, d);
            Array.Copy(xy, i * 2 * d + d, yGate, i * d, d);
        }
        Acts.SigmoidInPlace(yGate.AsSpan(0, t * d));

        float[] h = BufPool.Rent(t * d);
        float[] cumsum = BufPool.Rent(d);
        float[] meanTmp = BufPool.Rent(d);
        cumsum.AsSpan(0, d).Clear();
        for (int i = 0; i < t; i++)
        {
            SimdOps.AddScaled(cumsum.AsSpan(0, d), xPart.AsSpan(i * d, d), 1f);
            float invN = 1f / (i + 1);
            Span<float> dst = h.AsSpan(i * d, d);
            dst.Clear();
            int j0 = Math.Max(0, leftPad - i);
            for (int j = j0; j < k; j++)
            {
                int ti = i + j - leftPad;
                ReadOnlySpan<float> ww = _dwW.AsSpan(j * d, d);
                ReadOnlySpan<float> xx = xPart.AsSpan(ti * d, d);
                SimdOps.AddProduct(dst, ww, xx);
            }
            Span<float> mean = meanTmp.AsSpan(0, d);
            cumsum.AsSpan(0, d).CopyTo(mean);
            SimdOps.ScaleInPlace(mean, invN);
            SimdOps.Multiply(mean, mean, _wmW.AsSpan(0, d));
            SimdOps.AddScaled(dst, mean, 1f);
            SimdOps.Multiply(dst, dst, yGate.AsSpan(i * d, d));
        }
        Acts.Silu(h.AsSpan(0, t * d));
        float[] result = _outProj.ApplyPooled(h.AsSpan(0, t * d), t);
        BufPool.Return(xs);
        BufPool.Return(xy);
        BufPool.Return(xPart);
        BufPool.Return(yGate);
        BufPool.Return(h);
        BufPool.Return(cumsum);
        BufPool.Return(meanTmp);
        return result;
    }
}

sealed class ZapAttn
{
    const int NumFreqs = 64;
    readonly RmsNorm _inNorm;
    readonly Linear _qkp, _vg, _out;
    readonly float[] _relW, _wmW;
    readonly int _heads, _qd, _pd, _vd;

    ZapAttn(RmsNorm inNorm, Linear qkp, float[] relW, Linear vg, float[] wmW, Linear output, int heads, int qd, int pd, int vd)
    {
        _inNorm = inNorm; _qkp = qkp; _relW = relW; _vg = vg; _wmW = wmW; _out = output;
        _heads = heads; _qd = qd; _pd = pd; _vd = vd;
    }

    public static ZapAttn Load(TzfArchive w, string p, int dim, int heads, int qd, int pd, int vd)
    {
        int nf2 = 2 * NumFreqs;
        return new ZapAttn(
            RmsNorm.Load(w, p + ".in_norm"),
            TensorUtil.Linear(w, p + ".qkp_in_proj", true, heads * (2 * qd + pd), dim),
            w.Vec(p + ".rel_pos.weight", heads * pd * nf2),
            TensorUtil.Linear(w, p + ".vg_in_proj", true, 3 * heads * vd, dim),
            w.Vec(p + ".weighted_mean.weights", heads * vd),
            TensorUtil.Linear(w, p + ".out_proj", true, dim, heads * vd),
            heads, qd, pd, vd);
    }

    public float[] Forward(ReadOnlySpan<float> xQkp, ReadOnlySpan<float> xVg, int t, int dim, float[] basis, int chunkS, int leftChunks)
    {
        int h = _heads, qd = _qd, pd = _pd, vd = _vd;
        int qdim = h * qd;
        int vdim = h * vd;
        int qkpDim = 2 * qdim + h * pd;
        int nLags = 2 * t - 1;
        int nf2 = 2 * NumFreqs;

        float[] xq = BufPool.Rent(xQkp.Length);
        xQkp.CopyTo(xq);
        _inNorm.Apply(xq.AsSpan(0, xQkp.Length), dim);
        float[] qkp = _qkp.ApplyPooled(xq.AsSpan(0, xQkp.Length), t);

        // rel_w (h*pd x nf2) @ basis^T => (h*pd x n_lags); basis is n_lags x nf2 row-major
        float[] rwb = BufPool.Rent(h * pd * nLags);
        Gemm.MultiplyAT(_relW, basis, rwb, h * pd, nf2, nLags, null);

        float[] vg = _vg.ApplyPooled(xVg, t);
        float[] vAll = BufPool.Rent(t * vdim);
        float[] gIn = BufPool.Rent(t * vdim);
        float[] gOut = BufPool.Rent(t * vdim);
        for (int i = 0; i < t; i++)
        {
            Array.Copy(vg, i * 3 * vdim, vAll, i * vdim, vdim);
            Array.Copy(vg, i * 3 * vdim + vdim, gIn, i * vdim, vdim);
            Array.Copy(vg, i * 3 * vdim + 2 * vdim, gOut, i * vdim, vdim);
        }
        Acts.SigmoidInPlace(gIn.AsSpan(0, t * vdim));
        Acts.SigmoidInPlace(gOut.AsSpan(0, t * vdim));
        SimdOps.Multiply(vAll.AsSpan(0, t * vdim), vAll.AsSpan(0, t * vdim), gIn.AsSpan(0, t * vdim));

        float[] wm = BufPool.Rent(t * vdim);
        float[] cumsum = BufPool.Rent(vdim);
        cumsum.AsSpan(0, vdim).Clear();
        for (int i = 0; i < t; i++)
        {
            float invN = 1f / (i + 1);
            Span<float> vi = vAll.AsSpan(i * vdim, vdim);
            Span<float> wi = wm.AsSpan(i * vdim, vdim);
            SimdOps.AddScaled(cumsum.AsSpan(0, vdim), vi, 1f);
            cumsum.AsSpan(0, vdim).CopyTo(wi);
            SimdOps.ScaleInPlace(wi, invN);
            SimdOps.Multiply(wi, wi, _wmW.AsSpan(0, vdim));
        }

        float kScale = 1f / MathF.Sqrt(qd);
        float[] outV = BufPool.Rent(t * vdim);
        float[] headOuts = BufPool.Rent(h * t * vd);

        float[] qh = ArrayPool<float>.Shared.Rent(t * qd);
        float[] ph = ArrayPool<float>.Shared.Rent(t * pd);
        float[] scores = ArrayPool<float>.Shared.Rent(t * t);
        float[] posAll = ArrayPool<float>.Shared.Rent(t * nLags);
        float[] rwbCols = ArrayPool<float>.Shared.Rent(nLags * pd);
        float[] oh = ArrayPool<float>.Shared.Rent(t * vd);
        try
        {
            for (int hi = 0; hi < h; hi++)
            {
                for (int i = 0; i < t; i++)
                {
                    int row = i * qkpDim;
                    Span<float> qrow = qh.AsSpan(i * qd, qd);
                    qkp.AsSpan(row + hi * qd, qd).CopyTo(qrow);
                    SimdOps.ScaleInPlace(qrow, kScale);
                    Array.Copy(qkp, row + 2 * qdim + hi * pd, ph, i * pd, pd);
                }

                Acts.GemmAttnQkInto(qh.AsSpan(0, t * qd), t, qkp, t, qd, qkpDim, qdim + hi * qd, scores.AsSpan(0, t * t));

                int rwbOff = hi * pd * nLags;
                ZapTranspose.TransposeRows(rwb.AsSpan(rwbOff, pd * nLags), rwbCols.AsSpan(0, nLags * pd), pd, nLags);
                Gemm.MultiplyAT(ph.AsSpan(0, t * pd), rwbCols.AsSpan(0, nLags * pd), posAll.AsSpan(0, t * nLags), t, pd, nLags, null);

                for (int i = 0; i < t; i++)
                {
                    Span<float> srow = scores.AsSpan(i * t, t);
                    int prow0 = i * nLags + (t - 1 - i);
                    int loJ = 0, hiJ = t;
                    if (chunkS > 0)
                    {
                        int tc = i / chunkS;
                        int loC = Math.Max(0, tc - leftChunks);
                        loJ = loC * chunkS;
                        hiJ = Math.Min((tc + 1) * chunkS, t);
                    }
                    if (loJ == 0 && hiJ == t)
                    {
                        for (int j = 0; j < t; j++) srow[j] += posAll[prow0 + j];
                    }
                    else
                    {
                        for (int j = 0; j < t; j++)
                            srow[j] = (j < loJ || j >= hiJ) ? -1000f : srow[j] + posAll[prow0 + j];
                    }
                    Acts.SoftmaxInPlace(srow);
                }

                Acts.GemmAttnWvInto(scores.AsSpan(0, t * t), t, t, vAll, vd, vdim, hi * vd, oh.AsSpan(0, t * vd));
                oh.AsSpan(0, t * vd).CopyTo(headOuts.AsSpan(hi * t * vd, t * vd));
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(qh);
            ArrayPool<float>.Shared.Return(ph);
            ArrayPool<float>.Shared.Return(scores);
            ArrayPool<float>.Shared.Return(posAll);
            ArrayPool<float>.Shared.Return(rwbCols);
            ArrayPool<float>.Shared.Return(oh);
        }

        for (int hi = 0; hi < h; hi++)
        {
            ReadOnlySpan<float> head = headOuts.AsSpan(hi * t * vd, t * vd);
            for (int i = 0; i < t; i++)
                head.Slice(i * vd, vd).CopyTo(outV.AsSpan(i * vdim + hi * vd, vd));
        }

        for (int i = 0; i < t * vdim; i++)
            outV[i] += wm[i];
        SimdOps.Multiply(outV.AsSpan(0, t * vdim), outV.AsSpan(0, t * vdim), gOut.AsSpan(0, t * vdim));
        float[] result = _out.ApplyPooled(outV.AsSpan(0, t * vdim), t);
        BufPool.Return(xq);
        BufPool.Return(qkp);
        BufPool.Return(rwb);
        BufPool.Return(vg);
        BufPool.Return(vAll);
        BufPool.Return(gIn);
        BufPool.Return(gOut);
        BufPool.Return(wm);
        BufPool.Return(cumsum);
        BufPool.Return(outV);
        BufPool.Return(headOuts);
        return result;
    }
}

sealed class ZapLayer
{
    readonly ZapFfn _ff1;
    readonly ZapAttn _attn;
    readonly ZapConv? _conv;
    readonly ZapFfn? _ff2;
    readonly CausalSeqNorm _norm;

    public ZapLayer(ZapFfn ff1, ZapAttn attn, ZapConv? conv, ZapFfn? ff2, CausalSeqNorm norm)
    {
        _ff1 = ff1; _attn = attn; _conv = conv; _ff2 = ff2; _norm = norm;
    }

    public void Forward(Span<float> src, int t, int dim, float[] basis, int chunkS, int leftChunks)
    {
        float[] srcOrig = BufPool.Rent(src.Length);
        src.CopyTo(srcOrig);

        float[] f1 = _ff1.Forward(src, t);
        for (int i = 0; i < src.Length; i++) src[i] += f1[i];
        BufPool.Return(f1);

        float[] sa = _attn.Forward(srcOrig.AsSpan(0, src.Length), src, t, dim, basis, chunkS, leftChunks);
        for (int i = 0; i < src.Length; i++) src[i] += sa[i];
        BufPool.Return(sa);

        if (_conv is not null)
        {
            float[] cv = _conv.Forward(src, t);
            for (int i = 0; i < src.Length; i++) src[i] += cv[i];
            BufPool.Return(cv);
            if (_ff2 is not null)
            {
                float[] f2 = _ff2.Forward(src, t);
                for (int i = 0; i < src.Length; i++) src[i] += f2[i];
                BufPool.Return(f2);
            }
        }

        for (int i = 0; i < src.Length; i++)
            src[i] = srcOrig[i] + 0.25f * (src[i] - srcOrig[i]);
        BufPool.Return(srcOrig);

        _norm.Apply(src, dim);
        for (int i = 0; i < src.Length; i++)
            src[i] = Math.Clamp(src[i], -5f, 5f);
    }
}

sealed class ZapStack
{
    const int NumFreqs = 64;
    readonly int _ds, _dim;
    int _basisT = -1;
    float[]? _basis;
    readonly Linear _proj, _projT;
    readonly float _inputScale;
    readonly float[] _residualScales;
    readonly List<ZapLayer> _layers;

    public ZapStack(int ds, int dim, Linear proj, Linear projT, float inputScale, float[] residualScales, List<ZapLayer> layers)
    {
        _ds = ds; _dim = dim; _proj = proj; _projT = projT;
        _inputScale = inputScale; _residualScales = residualScales; _layers = layers;
    }

    public void Forward(float[] xFull, int tPad, int d0, int chunkSize, int leftChunks)
    {
        int t = tPad / _ds;
        int fullDim = d0 * _ds;
        int dim = _dim;
        int chunkS = chunkSize >= _ds ? chunkSize / _ds : 0;

        // x_full (t_pad x d0) is already row-major (t x (ds * d0))
        float[] src = _proj.ApplyPooled(xFull.AsSpan(0, t * fullDim), t);
        float[] bypass = BufPool.Rent(t * dim);
        float r0 = _residualScales[0];
        for (int i = 0; i < t * dim; i++)
        {
            bypass[i] = r0 * src[i];
            src[i] *= _inputScale;
        }

        if (_basis is null || _basisT != t)
        {
            _basis = AngularFreqBasis(t);
            _basisT = t;
        }
        float[] basis = _basis;
        for (int l = 0; l < _layers.Count; l++)
        {
            _layers[l].Forward(src.AsSpan(0, t * dim), t, dim, basis, chunkS, leftChunks);
            float rl = _residualScales[l + 1];
            for (int i = 0; i < t * dim; i++) bypass[i] += rl * src[i];
        }

        float[] delta = _projT.ApplyPooled(bypass.AsSpan(0, t * dim), t);
        for (int i = 0; i < t * fullDim; i++) xFull[i] += delta[i];
        BufPool.Return(src);
        BufPool.Return(bypass);
        BufPool.Return(delta);
    }

    /// <summary>Triangular angular-frequency basis for lags -(t-1)..=(t-1): (2t-1) x (2*NumFreqs).</summary>
    static float[] AngularFreqBasis(int t)
    {
        const double low = 0.001;
        double lo = Math.Log(low);
        double hi = Math.Log(1.0 + low);
        double[] freqs = new double[NumFreqs];
        for (int k = 1; k < NumFreqs; k++)
        {
            double a = lo + (hi - lo) * k / (NumFreqs - 1);
            freqs[k] = Math.PI * (Math.Exp(a) - low);
        }
        double[] wl = new double[NumFreqs];
        double[] wr = new double[NumFreqs];
        double[] sf = new double[NumFreqs];
        for (int k = 0; k < NumFreqs; k++)
        {
            wl[k] = k == 0 ? freqs[1] - freqs[0] : freqs[k] - freqs[k - 1];
            wr[k] = k + 1 == NumFreqs ? freqs[NumFreqs - 1] - freqs[NumFreqs - 2] : freqs[k + 1] - freqs[k];
            sf[k] = 0.5 * (wl[k] + wr[k]);
        }

        int nLags = 2 * t - 1;
        int nf2 = 2 * NumFreqs;
        float[] basis = new float[nLags * nf2];
        int zeroIdx = t - 1;
        for (int k = 0; k < NumFreqs; k++)
            basis[zeroIdx * nf2 + k] = 1f;

        for (int d = 1; d < t; d++)
        {
            double dt = d;
            double t2 = dt * dt;
            int posOff = (zeroIdx + d) * nf2;
            int negOff = (zeroIdx - d) * nf2;
            for (int k = 0; k < NumFreqs; k++)
            {
                double c = freqs[k];
                double ang = c * dt;
                double angR = (c - wr[k]) * dt;
                double angL = (c + wl[k]) * dt;
                double invSf = 1.0 / sf[k];
                float re = (float)(((Math.Cos(ang) - Math.Cos(angR)) / (wr[k] * t2) + (Math.Cos(ang) - Math.Cos(angL)) / (wl[k] * t2)) * invSf);
                float im = (float)(((Math.Sin(ang) - Math.Sin(angR)) / (wr[k] * t2) + (Math.Sin(ang) - Math.Sin(angL)) / (wl[k] * t2)) * invSf);
                basis[posOff + k] = re;
                basis[posOff + NumFreqs + k] = im;
                basis[negOff + k] = re;
                basis[negOff + NumFreqs + k] = -im;
            }
        }
        return basis;
    }
}

static class ZapTranspose
{
    public static void TransposeRows(ReadOnlySpan<float> src, Span<float> dst, int rows, int cols)
    {
        int r = 0;
        if (System.Runtime.Intrinsics.X86.Avx.IsSupported)
        {
            for (; r <= rows - 8; r += 8)
            {
                int c = 0;
                for (; c <= cols - 8; c += 8)
                    Transpose8x8(src, dst, rows, cols, r, c);
                for (; c < cols; c++)
                    for (int rr = 0; rr < 8; rr++)
                        dst[c * rows + r + rr] = src[(r + rr) * cols + c];
            }
        }
        else if (System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated)
        {
            for (; r <= rows - 4; r += 4)
            {
                int c = 0;
                for (; c <= cols - 4; c += 4)
                    Transpose4x4(src, dst, rows, cols, r, c);
                for (; c < cols; c++)
                    for (int rr = 0; rr < 4; rr++)
                        dst[c * rows + r + rr] = src[(r + rr) * cols + c];
            }
        }
        for (; r < rows; r++)
        {
            ReadOnlySpan<float> row = src.Slice(r * cols, cols);
            for (int c = 0; c < cols; c++)
                dst[c * rows + r] = row[c];
        }
    }

    static void Transpose4x4(ReadOnlySpan<float> src, Span<float> dst, int rows, int cols, int r0, int c0)
    {
        ref float s = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src);
        var v0 = System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref s, (nuint)(r0 * cols + c0));
        var v1 = System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref s, (nuint)((r0 + 1) * cols + c0));
        var v2 = System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref s, (nuint)((r0 + 2) * cols + c0));
        var v3 = System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref s, (nuint)((r0 + 3) * cols + c0));

        ref float d = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dst);
        System.Runtime.Intrinsics.Vector128.Create(v0.GetElement(0), v1.GetElement(0), v2.GetElement(0), v3.GetElement(0)).StoreUnsafe(ref d, (nuint)(c0 * rows + r0));
        System.Runtime.Intrinsics.Vector128.Create(v0.GetElement(1), v1.GetElement(1), v2.GetElement(1), v3.GetElement(1)).StoreUnsafe(ref d, (nuint)((c0 + 1) * rows + r0));
        System.Runtime.Intrinsics.Vector128.Create(v0.GetElement(2), v1.GetElement(2), v2.GetElement(2), v3.GetElement(2)).StoreUnsafe(ref d, (nuint)((c0 + 2) * rows + r0));
        System.Runtime.Intrinsics.Vector128.Create(v0.GetElement(3), v1.GetElement(3), v2.GetElement(3), v3.GetElement(3)).StoreUnsafe(ref d, (nuint)((c0 + 3) * rows + r0));
    }

    static void Transpose8x8(ReadOnlySpan<float> src, Span<float> dst, int rows, int cols, int r0, int c0)
    {
        var r0v = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src), (nuint)(r0 * cols + c0));
        var r1v = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src), (nuint)((r0 + 1) * cols + c0));
        var r2v = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src), (nuint)((r0 + 2) * cols + c0));
        var r3v = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src), (nuint)((r0 + 3) * cols + c0));
        var r4v = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src), (nuint)((r0 + 4) * cols + c0));
        var r5v = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src), (nuint)((r0 + 5) * cols + c0));
        var r6v = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src), (nuint)((r0 + 6) * cols + c0));
        var r7v = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src), (nuint)((r0 + 7) * cols + c0));

        var t0 = System.Runtime.Intrinsics.X86.Avx.UnpackLow(r0v, r1v);
        var t1 = System.Runtime.Intrinsics.X86.Avx.UnpackHigh(r0v, r1v);
        var t2 = System.Runtime.Intrinsics.X86.Avx.UnpackLow(r2v, r3v);
        var t3 = System.Runtime.Intrinsics.X86.Avx.UnpackHigh(r2v, r3v);
        var t4 = System.Runtime.Intrinsics.X86.Avx.UnpackLow(r4v, r5v);
        var t5 = System.Runtime.Intrinsics.X86.Avx.UnpackHigh(r4v, r5v);
        var t6 = System.Runtime.Intrinsics.X86.Avx.UnpackLow(r6v, r7v);
        var t7 = System.Runtime.Intrinsics.X86.Avx.UnpackHigh(r6v, r7v);

        var s0 = System.Runtime.Intrinsics.X86.Avx.Shuffle(t0, t2, 0x44);
        var s1 = System.Runtime.Intrinsics.X86.Avx.Shuffle(t0, t2, 0xEE);
        var s2 = System.Runtime.Intrinsics.X86.Avx.Shuffle(t1, t3, 0x44);
        var s3 = System.Runtime.Intrinsics.X86.Avx.Shuffle(t1, t3, 0xEE);
        var s4 = System.Runtime.Intrinsics.X86.Avx.Shuffle(t4, t6, 0x44);
        var s5 = System.Runtime.Intrinsics.X86.Avx.Shuffle(t4, t6, 0xEE);
        var s6 = System.Runtime.Intrinsics.X86.Avx.Shuffle(t5, t7, 0x44);
        var s7 = System.Runtime.Intrinsics.X86.Avx.Shuffle(t5, t7, 0xEE);

        var o0 = System.Runtime.Intrinsics.X86.Avx.Permute2x128(s0, s4, 0x20);
        var o1 = System.Runtime.Intrinsics.X86.Avx.Permute2x128(s1, s5, 0x20);
        var o2 = System.Runtime.Intrinsics.X86.Avx.Permute2x128(s2, s6, 0x20);
        var o3 = System.Runtime.Intrinsics.X86.Avx.Permute2x128(s3, s7, 0x20);
        var o4 = System.Runtime.Intrinsics.X86.Avx.Permute2x128(s0, s4, 0x31);
        var o5 = System.Runtime.Intrinsics.X86.Avx.Permute2x128(s1, s5, 0x31);
        var o6 = System.Runtime.Intrinsics.X86.Avx.Permute2x128(s2, s6, 0x31);
        var o7 = System.Runtime.Intrinsics.X86.Avx.Permute2x128(s3, s7, 0x31);

        ref float d = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dst);
        o0.StoreUnsafe(ref d, (nuint)(c0 * rows + r0));
        o1.StoreUnsafe(ref d, (nuint)((c0 + 1) * rows + r0));
        o2.StoreUnsafe(ref d, (nuint)((c0 + 2) * rows + r0));
        o3.StoreUnsafe(ref d, (nuint)((c0 + 3) * rows + r0));
        o4.StoreUnsafe(ref d, (nuint)((c0 + 4) * rows + r0));
        o5.StoreUnsafe(ref d, (nuint)((c0 + 5) * rows + r0));
        o6.StoreUnsafe(ref d, (nuint)((c0 + 6) * rows + r0));
        o7.StoreUnsafe(ref d, (nuint)((c0 + 7) * rows + r0));
    }
}
