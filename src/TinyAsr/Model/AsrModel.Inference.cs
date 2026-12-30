using TinyAsr.Audio;
using TinyAsr.Kernels;
using TinyAsr.Zipformer;

namespace TinyAsr.Model;

public sealed partial class AsrModel
{
    Embed _embed = null!;
    List<Stack> _stacks = null!;
    float[] _outDown = null!;
    List<float[]> _langVec = null!;
    List<float[]> _langDec = null!;
    float[] _decEmb = null!;
    float[] _decConv = null!;
    int _decDim, _context, _posDim;
    Linear _joinerEnc = null!, _joinerDec = null!;
    List<(Linear Out, uint[] Ids)> _joinerOut = null!;
    Linear? _dur;
    Lstm? _lstm;
    readonly Fbank _fbank = new();

    internal int LstmHidden => _lstm?.Hidden ?? 0;
    internal int ContextSize => _context;

    public List<AsrToken> Full(float[] audio, int lang)
    {
        int nFeat = Fbank.NumFrames(audio.Length);
        if (nFeat < 8) return [];
        float[] feats = _fbank.Frames(audio, 0, nFeat);
        var (enc, te) = EncodeFull(feats, nFeat, lang);
        var dec = new DecodingState(this, lang);
        return Greedy(enc, te, lang, dec, 0);
    }

    (float[] enc, int te) EncodeFull(float[] feats, int t, int lang)
    {
        var (e, tc) = _embed.Forward(feats, t);
        float[] lv = _langVec[lang];
        for (int i = 0; i < tc; i++)
            for (int c = 0; c < lv.Length; c++)
                e[i * lv.Length + c] += lv[c];
        return Encode(e, tc);
    }

    (float[] enc, int te) Encode(float[] x, int t)
    {
        var outs = new List<float[]>();
        float[] cur = x;
        int cd = _stacks[0].Dim;
        for (int s = 0; s < _stacks.Count; s++)
        {
            Stack st = _stacks[s];
            if (st.Dim != cd)
            {
                float[] y = new float[t * st.Dim];
                int m = Math.Min(st.Dim, cd);
                for (int i = 0; i < t; i++) Array.Copy(cur, i * cd, y, i * st.Dim, m);
                cur = y;
                cd = st.Dim;
            }
            st.Forward(cur, t, 0, ReadOnlySpan<bool>.Empty, _posDim);
            outs.Add((float[])cur.Clone());
        }
        int last = _stacks.Count - 1;
        var pieces = new List<(int s, int a, int b)> { (last, 0, _stacks[last].Dim) };
        int od = _stacks[last].Dim;
        for (int i = last - 1; i >= 0; i--)
        {
            int d = _stacks[i].Dim;
            if (d > od)
            {
                pieces.Add((i, od, d));
                od = d;
            }
        }
        float[] full = new float[t * od];
        for (int i = 0; i < t; i++)
        {
            int o = 0;
            foreach ((int s, int a, int b) in pieces)
            {
                int sd = _stacks[s].Dim;
                Array.Copy(outs[s], i * sd + a, full, i * od + o, b - a);
                o += b - a;
            }
        }
        return Downsample(full, t, od, _outDown);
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
                for (int c = 0; c < d; c++) y[i * d + c] += w[u] * x[src * d + c];
            }
        }
        return (y, dt);
    }

    List<AsrToken> Greedy(float[] enc, int t, int lang, DecodingState dec, uint frame0)
    {
        if (_dur is not null) return GreedyTdt(enc, t, lang, dec, frame0);
        float[] ep = _joinerEnc.Apply(enc, t);
        int jd = _joinerEnc.N;
        (Linear output, uint[] ids) = _joinerOut[lang];
        var toks = new List<AsrToken>();
        float[] h = new float[jd];
        for (int i = 0; i < t; i++)
        {
            for (int s = 0; s < 3; s++)
            {
                for (int c = 0; c < jd; c++) h[c] = MathF.Tanh(ep[i * jd + c] + dec.Out[c]);
                float[] logit = output.Apply(h, 1);
                int best = 0;
                float m = float.NegativeInfinity;
                for (int k = 0; k < logit.Length; k++)
                    if (logit[k] > m) { m = logit[k]; best = k; }
                uint id = ids[best];
                if (id == 0) break;
                toks.Add(new AsrToken { Id = id, Frame = frame0 + (uint)i, LogP = m - LogSumExp(logit, m) });
                Advance(dec, id);
            }
        }
        return toks;
    }

    List<AsrToken> GreedyTdt(float[] enc, int t, int lang, DecodingState dec, uint frame0)
    {
        float[] ep = _joinerEnc.Apply(enc, t);
        int jd = _joinerEnc.N;
        (Linear output, uint[] ids) = _joinerOut[lang];
        var toks = new List<AsrToken>();
        float[] h = new float[jd];
        int i = dec.Skip;
        while (i < t)
        {
            for (int c = 0; c < jd; c++) h[c] = MathF.Tanh(ep[i * jd + c] + dec.Out[c]);
            float[] logit = output.Apply(h, 1);
            float[] dl = _dur!.Apply(h, 1);
            int best = 0;
            float m = float.NegativeInfinity;
            for (int k = 0; k < logit.Length; k++)
                if (logit[k] > m) { m = logit[k]; best = k; }
            uint id = ids[best];
            int d;
            if (id == 0)
            {
                d = 1;
                for (int k = 1; k < dl.Length; k++) if (dl[k] > dl[d]) d = k;
                dec.Run = 0;
            }
            else
            {
                d = 0;
                for (int k = 0; k < dl.Length; k++) if (dl[k] > dl[d]) d = k;
                toks.Add(new AsrToken { Id = id, Frame = frame0 + (uint)i, LogP = m - LogSumExp(logit, m) });
                Advance(dec, id);
                dec.Run = d == 0 ? dec.Run + 1 : 0;
                if (dec.Run >= 5) { d = 1; dec.Run = 0; }
            }
            i += d;
        }
        dec.Skip = i - t;
        return toks;
    }

    void Advance(DecodingState dec, uint id)
    {
        dec.Ctx.Add(id);
        if (_lstm is not null) _lstm.Step(EmbRow(id), dec.H, dec.C);
        dec.Out = DecoderOut(dec.Ctx, dec.H, dec.Lang);
    }

    float[] EmbRow(uint id)
    {
        float[] r = new float[_decDim];
        Array.Copy(_decEmb, (int)id * _decDim, r, 0, _decDim);
        return r;
    }

    float[] DecoderY(List<uint> ctx)
    {
        int d = _decDim, c = _context;
        float[] rows = new float[c * d];
        for (int idx = 0; idx < c; idx++)
            Array.Copy(_decEmb, (int)ctx[ctx.Count - c + idx] * d, rows, idx * d, d);
        float[] y = new float[d];
        for (int o = 0; o < d; o++)
        {
            int g = o / 4;
            float a = 0;
            for (int ii = 0; ii < 4; ii++)
                for (int k = 0; k < c; k++)
                    a += _decConv[(o * 4 + ii) * c + k] * rows[k * d + g * 4 + ii];
            y[o] = MathF.Max(a, 0);
        }
        return y;
    }

    float[] DecoderOut(List<uint> ctx, float[] h, int lang)
    {
        float[] y = DecoderY(ctx);
        if (_lstm is not null)
        {
            float[] p = _lstm.Proj.Apply(h, 1);
            for (int i = 0; i < y.Length; i++) y[i] += _lstm.Gate * p[i];
        }
        if (lang < _langDec.Count) TensorUtil.Add(y, _langDec[lang]);
        return _joinerDec.Apply(y, 1);
    }

    internal void LstmStepBlank(float[] h, float[] c)
    {
        if (_lstm is not null) _lstm.Step(EmbRow(0), h, c);
    }

    internal float[] InitDecoderOut(List<uint> ctx, float[] h, int lang) => DecoderOut(ctx, h, lang);

    static float LogSumExp(float[] logit, float m)
    {
        float s = 0;
        for (int i = 0; i < logit.Length; i++) s += MathF.Exp(logit[i] - m);
        return m + MathF.Log(s);
    }
}
