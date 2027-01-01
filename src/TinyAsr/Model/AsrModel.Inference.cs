using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using TinyAsr.Audio;
using TinyAsr.Context;
using TinyAsr.Kernels;
using TinyAsr.Zapformer;
using TinyAsr.Zipformer;

namespace TinyAsr.Model;

public sealed partial class AsrModel
{
    ZapEncoder? _zap;
    Embed _embed = null!;
    List<Stack> _stacks = null!;
    float[] _outDown = null!;
    List<float[]> _langVec = null!;
    List<float[]> _langDec = null!;
    float[] _decEmb = null!;
    float[] _decConv = null!;
    DecConv2? _decConv2;
    int _decDim, _context, _posDim;
    Linear _joinerEnc = null!, _joinerDec = null!;
    List<(Linear Out, uint[] Ids)> _joinerOut = null!;
    Linear? _dur;
    Lstm? _lstm;
    EouHead? _eou;
    int _left, _chunk;

    /// <summary>Enables the per-search decoder-history cache (exact; only skips repeated work).</summary>
    internal bool DecoderCacheEnabled { get; set; } = true;
    internal DecoderCache? LastDecoderCache { get; private set; }
    readonly Fbank _fbank = new();

    internal int LstmHidden => _lstm?.Hidden ?? 0;
    internal int ContextSize => _context;
    internal int LeftContext => _left;
    internal int ChunkSize => _chunk;
    internal bool IsZapformer => _zap is not null;
    internal Embed Embed => _embed;
    internal int EncoderDim => _joinerEnc.K;
    internal IReadOnlyList<Stack> Stacks => _stacks;
    internal float[] OutDownWeights => _outDown;
    internal float[] LangVecAt(int lang) => _langVec[lang];
    internal DecodingState NewDecoder(int lang) => new DecodingState(this, lang);

    public const int DefaultBeam = 4;

    public List<AsrToken> Full(float[] audio, int lang, int beam = DefaultBeam, ContextGraph? ctx = null)
    {
        int nFeat = Fbank.NumFrames(audio.Length);
        if (nFeat < 8) return [];
        float[] feats = _fbank.Frames(audio, 0, nFeat);
        var (enc, te) = EncodeFull(feats, nFeat, lang);
        BufPool.Return(feats);
        var toks = Search(enc, te, lang, beam, ctx);
        if (enc.Length > 0) BufPool.Return(enc);
        return toks;
    }


    public bool HasEouHead => _eou is not null;

    /// <summary>Greedy tokens plus optional end-of-turn probability (None when pack has no eou_head).</summary>
    public (List<AsrToken> Tokens, float? Eou) FullHead(float[] audio, int lang)
    {
        int nFeat = Fbank.NumFrames(audio.Length);
        if (nFeat <= 0) return ([], null);
        float[] feats = _fbank.Frames(audio, 0, nFeat);
        var (enc, te) = EncodeFull(feats, nFeat, lang);
        BufPool.Return(feats);
        var head = HeadOn(enc, te, lang);
        if (enc.Length > 0) BufPool.Return(enc);
        return head;
    }

    public float? EouProb(float[] turnAudio, int lang) => FullHead(turnAudio, lang).Eou;

    (List<AsrToken> Tokens, float? Eou) HeadOn(float[] enc, int te, int lang)
    {
        if (te == 0) return ([], null);
        int d = _stacks.Max(s => s.Dim);
        if (d == 0 || enc.Length < te * d) return ([], null);
        var dec = new DecodingState(this, lang);
        List<AsrToken> toks = Greedy(enc, te, lang, dec, 0);
        if (_eou is null) return (toks, null);
        int n = Math.Min(te, EouHead.HeadK);
        float[] last = new float[EouHead.HeadK * d];
        Array.Copy(enc, (te - n) * d, last, (EouHead.HeadK - n) * d, n * d);
        var ids = toks.Where(t => t.Id != 12).Select(t => t.Id).ToList();
        var ctx = Enumerable.Repeat(0u, _context).Concat(ids).ToList();
        float[] y = DecoderY(ctx);
        if (_lstm is not null)
        {
            float[] hs = new float[_lstm.Hidden], cs = new float[_lstm.Hidden];
            _lstm.Step(EmbRow(0), hs, cs);
            foreach (uint id in ids) _lstm.Step(EmbRow(id), hs, cs);
            float[] p = BufPool.Rent(_lstm.Proj.N);
            _lstm.Project(hs, p.AsSpan(0, _lstm.Proj.N));
            for (int i = 0; i < y.Length; i++) y[i] += _lstm.Gate * p[i];
            BufPool.Return(p);
        }
        return (toks, _eou.Prob(last, n, y));
    }

    List<AsrToken> Search(float[] enc, int te, int lang, int beam, ContextGraph? ctx = null)
    {
        if (beam <= 1)
        {
            var dec = new DecodingState(this, lang);
            return Greedy(enc, te, lang, dec, 0);
        }
        if (_dur is not null) return BeamTdt(enc, te, lang, beam, ctx);
        var hyps = new List<Hyp> { Hyp.Start(this, lang) };
        DecoderCache? rnntCache = DecoderCacheEnabled ? new DecoderCache() : null;
        if (rnntCache is not null) LastDecoderCache = rnntCache;
        BeamRnnt(enc, te, lang, hyps, 0, beam, ctx, rnntCache);
        if (ctx is not null)
        {
            foreach (Hyp h in hyps) h.LogP += ctx.Finalize(h.Ctx);
        }
        return Hyp.Best(hyps);
    }

    (float[] enc, int te) EncodeFull(float[] feats, int t, int lang)
    {
        if (_zap is not null)
            return _zap.Encode(feats, t, _langVec[lang], chunkSize: 0, leftFrames: 0);

        var (e, tc) = _embed.Forward(feats, t);
        float[] lv = _langVec[lang];
        for (int i = 0; i < tc; i++)
            for (int c = 0; c < lv.Length; c++)
                e[i * lv.Length + c] += lv[c];
        var encoded = Encode(e, tc);
        BufPool.Return(e);
        return encoded;
    }

    internal (float[] enc, int te) EncodeZapStream(float[] feats, int t, int lang)
    {
        if (_zap is null) throw new InvalidOperationException("not a Zapformer model");
        return _zap.Encode(feats, t, _langVec[lang], _chunk, _left);
    }

    (float[] enc, int te) Encode(float[] x, int t, List<LayerState[]>? states = null, ReadOnlySpan<bool> masked = default)
    {
        var outs = new float[_stacks.Count][];
        var rented = new List<float[]>();
        float[] cur = x;
        int cd = _stacks[0].Dim;
        int left = states is null ? 0 : _left;
        for (int s = 0; s < _stacks.Count; s++)
        {
            Stack st = _stacks[s];
            if (st.Dim != cd)
            {
                float[] y = BufPool.Rent(t * st.Dim);
                rented.Add(y);
                y.AsSpan(0, t * st.Dim).Clear();
                int m = Math.Min(st.Dim, cd);
                for (int i = 0; i < t; i++) Array.Copy(cur, i * cd, y, i * st.Dim, m);
                cur = y;
                cd = st.Dim;
            }
            else
            {
                // Same width: Forward mutates cur in place, so earlier snapshots that alias it must be copied first.
                for (int p = 0; p < s; p++)
                {
                    if (ReferenceEquals(outs[p], cur))
                        outs[p] = (float[])cur.Clone();
                }
            }
            st.Forward(cur, t, left, masked.IsEmpty ? ReadOnlySpan<bool>.Empty : masked, _posDim, states == null ? null : states[s]);
            outs[s] = cur;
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
        float[] full = BufPool.Rent(t * od);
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
        var down = Downsample(full.AsSpan(0, t * od), t, od, _outDown);
        BufPool.Return(full);
        foreach (float[] buf in rented) BufPool.Return(buf);
        return down;
    }

    static (float[] y, int dt) Downsample(ReadOnlySpan<float> x, int t, int d, float[] w)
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
                SimdOps.AddScaled(yi, x.Slice(src * d, d), w[u]);
            }
        }
        return (y, dt);
    }

    internal List<AsrToken> GreedyStream(float[] enc, int t, int lang, DecodingState dec, uint frame0)
        => Greedy(enc, t, lang, dec, frame0);

    internal (float[] enc, int te) EncodeStreaming(float[] e, int t, List<LayerState[]> states, ReadOnlySpan<bool> masked)
        => Encode(e, t, states, masked);

    List<AsrToken> Greedy(float[] enc, int t, int lang, DecodingState dec, uint frame0)
    {
        if (_dur is not null) return GreedyTdt(enc, t, lang, dec, frame0);
        float[] ep = _joinerEnc.ApplyPooled(enc, t);
        int jd = _joinerEnc.N;
        (Linear output, uint[] ids) = _joinerOut[lang];
        var toks = new List<AsrToken>();
        float[] h = BufPool.Rent(jd);
        float[] logit = BufPool.Rent(output.N);
        for (int i = 0; i < t; i++)
        {
            for (int s = 0; s < 3; s++)
            {
                JointTanh(h.AsSpan(0, jd), ep.AsSpan(i * jd, jd), dec.Out);
                output.ApplyInto(h.AsSpan(0, jd), 1, logit.AsSpan(0, output.N));
                int best = 0;
                float m = float.NegativeInfinity;
                for (int k = 0; k < output.N; k++)
                    if (logit[k] > m) { m = logit[k]; best = k; }
                uint id = ids[best];
                if (id == 0) break;
                toks.Add(new AsrToken { Id = id, Frame = frame0 + (uint)i, LogP = m - LogSumExp(logit.AsSpan(0, output.N), m) });
                Advance(dec, id);
            }
        }
        BufPool.Return(ep);
        BufPool.Return(h);
        BufPool.Return(logit);
        return toks;
    }

    List<AsrToken> GreedyTdt(float[] enc, int t, int lang, DecodingState dec, uint frame0)
    {
        float[] ep = _joinerEnc.ApplyPooled(enc, t);
        int jd = _joinerEnc.N;
        (Linear output, uint[] ids) = _joinerOut[lang];
        var toks = new List<AsrToken>();
        float[] h = BufPool.Rent(jd);
        float[] logit = BufPool.Rent(output.N);
        float[] dl = BufPool.Rent(_dur!.N);
        int i = dec.Skip;
        while (i < t)
        {
            JointTanh(h.AsSpan(0, jd), ep.AsSpan(i * jd, jd), dec.Out);
            output.ApplyInto(h.AsSpan(0, jd), 1, logit.AsSpan(0, output.N));
            _dur.ApplyInto(h.AsSpan(0, jd), 1, dl.AsSpan(0, _dur.N));
            int best = 0;
            float m = float.NegativeInfinity;
            for (int k = 0; k < output.N; k++)
                if (logit[k] > m) { m = logit[k]; best = k; }
            uint id = ids[best];
            int d;
            if (id == 0)
            {
                d = 1;
                for (int k = 1; k < _dur.N; k++) if (dl[k] > dl[d]) d = k;
                dec.Run = 0;
            }
            else
            {
                d = 0;
                for (int k = 0; k < _dur.N; k++) if (dl[k] > dl[d]) d = k;
                toks.Add(new AsrToken { Id = id, Frame = frame0 + (uint)i, LogP = m - LogSumExp(logit.AsSpan(0, output.N), m) });
                Advance(dec, id);
                dec.Run = d == 0 ? dec.Run + 1 : 0;
                if (dec.Run >= 5) { d = 1; dec.Run = 0; }
            }
            i += d;
        }
        dec.Skip = i - t;
        BufPool.Return(ep);
        BufPool.Return(h);
        BufPool.Return(logit);
        BufPool.Return(dl);
        return toks;
    }

    /// <summary>
    /// Advances the decoder by one emitted token. Without a cache the state is updated in place and returned.
    /// With a per-search <see cref="DecoderCache"/>, the next state depends only on (previous history node, token):
    /// a repeated (node, token) returns the cached state object (treated as immutable), and a newly computed
    /// state is stored as a private clone so later in-place updates of the live state cannot alter the cache.
    /// </summary>
    DecodingState Advance(DecodingState dec, uint id, DecoderCache? cache = null)
    {
        if (cache is null)
        {
            AdvanceInPlace(dec, id);
            return dec;
        }
        cache.Lookups++;
        int parent = dec.NodeId;
        if (cache.TryGet(parent, id, out DecodingState? hit))
        {
            cache.Hits++;
            return hit!;
        }
        DecodingState next = dec.Cached ? dec.Clone() : dec;
        AdvanceInPlace(next, id);
        int node = cache.Add(parent, id, next);
        next.NodeId = node;
        return next;
    }

    void AdvanceInPlace(DecodingState dec, uint id)
    {
        dec.Ctx.Add(id);
        if (_lstm is not null)
        {
            _lstm.Step(EmbRow(id), dec.H, dec.C);
        }
        float[] prev = dec.Out;
        bool prevPooled = dec.OutPooled;
        dec.Out = DecoderOut(dec.Ctx, dec.H, dec.Lang);
        dec.OutPooled = true;
        if (prevPooled) BufPool.Return(prev);
    }

    /// <summary>
    /// Advances all pending hypotheses in <paramref name="list"/>, hitting <paramref name="cache"/>
    /// in O(1) for previously seen (parentNode, token) pairs and batching uncached LSTM + joinerDec
    /// projections when 2 or more unique states need computation in the same round.
    /// </summary>
    void AdvancePendingBatch(List<Hyp> list, DecoderCache? cache, List<Hyp>? done = null, List<Hyp>[]? buckets = null)
    {
        int n = list.Count;
        if (n == 0) return;

        // Collect unique uncached pending items (typically <= beam = 4).
        var batch = new List<(Hyp Hy, int ParentNode, uint Id, DecodingState Next)>(n);
        List<(Hyp Hy, int BatchIndex)>? dups = null;

        for (int i = 0; i < n; i++)
        {
            Hyp hy = list[i];
            if (!hy.Pending) continue;
            hy.Pending = false;
            uint id = hy.Toks[^1].Id;
            int parent = hy.Dec.NodeId;

            if (cache is not null)
            {
                cache.Lookups++;
                if (cache.TryGet(parent, id, out DecodingState? hit))
                {
                    cache.Hits++;
                    hy.Dec = hit!;
                    continue;
                }
                int dupIdx = -1;
                for (int b = 0; b < batch.Count; b++)
                {
                    if (batch[b].ParentNode == parent && batch[b].Id == id)
                    {
                        dupIdx = b;
                        break;
                    }
                }
                if (dupIdx >= 0)
                {
                    cache.Hits++;
                    (dups ??= new List<(Hyp, int)>()).Add((hy, dupIdx));
                    continue;
                }
            }

            DecodingState next;
            if (hy.Dec.Cached)
            {
                next = hy.Dec.Clone();
            }
            else
            {
                bool shared = done is not null && buckets is not null
                    ? DecShared(hy.Dec, hy, list, done, buckets)
                    : DecShared(hy.Dec, hy, list);
                next = shared ? hy.Dec.Clone() : hy.Dec;
            }
            batch.Add((hy, parent, id, next));
        }

        int bc = batch.Count;
        if (bc == 0) return;

        if (bc == 1)
        {
            var (hy, parent, id, next) = batch[0];
            AdvanceInPlace(next, id);
            if (cache is not null)
            {
                int node = cache.Add(parent, id, next);
                next.NodeId = node;
            }
            hy.Dec = next;
        }
        else
        {
            int d = _decDim;
            int jd = _joinerDec.N;
            float[] yBatch = BufPool.Rent(bc * d);
            float[] outBatch = BufPool.Rent(bc * jd);
            float[]? projBatch = null;

            if (_lstm is not null)
            {
                int H = _lstm.Hidden;
                int xk = _lstm.Ih.K;
                float[] xBatch = BufPool.Rent(bc * xk);
                float[] hBatch = BufPool.Rent(bc * H);
                float[] cBatch = BufPool.Rent(bc * H);
                projBatch = BufPool.Rent(bc * _lstm.Proj.N);
                for (int b = 0; b < bc; b++)
                {
                    var (_, _, id, next) = batch[b];
                    EmbRow(id).CopyTo(xBatch.AsSpan(b * xk, xk));
                    next.H.AsSpan(0, H).CopyTo(hBatch.AsSpan(b * H, H));
                    next.C.AsSpan(0, H).CopyTo(cBatch.AsSpan(b * H, H));
                }
                _lstm.StepBatch(xBatch.AsSpan(0, bc * xk), hBatch.AsSpan(0, bc * H), cBatch.AsSpan(0, bc * H), bc);
                for (int b = 0; b < bc; b++)
                {
                    DecodingState next = batch[b].Next;
                    hBatch.AsSpan(b * H, H).CopyTo(next.H.AsSpan(0, H));
                    cBatch.AsSpan(b * H, H).CopyTo(next.C.AsSpan(0, H));
                }
                _lstm.ProjectBatch(hBatch.AsSpan(0, bc * H), projBatch.AsSpan(0, bc * _lstm.Proj.N), bc);
                BufPool.Return(xBatch);
                BufPool.Return(hBatch);
                BufPool.Return(cBatch);
            }

            for (int b = 0; b < bc; b++)
            {
                var (_, _, id, next) = batch[b];
                next.Ctx.Add(id);
                float[] y = DecoderY(next.Ctx);
                Span<float> yb = yBatch.AsSpan(b * d, d);
                y.AsSpan(0, d).CopyTo(yb);
                BufPool.Return(y);
                if (projBatch is not null)
                {
                    int pn = _lstm!.Proj.N;
                    float gate = _lstm.Gate;
                    SimdOps.AddScaled(yb, projBatch.AsSpan(b * pn, d), gate);
                }
                if (next.Lang < _langDec.Count)
                    TensorUtil.Add(yb, _langDec[next.Lang]);
            }

            _joinerDec.ApplyInto(yBatch.AsSpan(0, bc * d), bc, outBatch.AsSpan(0, bc * jd));

            for (int b = 0; b < bc; b++)
            {
                var (hy, parent, id, next) = batch[b];
                float[] prev = next.Out;
                bool prevPooled = next.OutPooled;
                float[] outv = BufPool.Rent(jd);
                outBatch.AsSpan(b * jd, jd).CopyTo(outv.AsSpan(0, jd));
                next.Out = outv;
                next.OutPooled = true;
                if (prevPooled) BufPool.Return(prev);
                if (cache is not null)
                {
                    int node = cache.Add(parent, id, next);
                    next.NodeId = node;
                }
                hy.Dec = next;
            }

            if (projBatch is not null) BufPool.Return(projBatch);
            BufPool.Return(yBatch);
            BufPool.Return(outBatch);
        }

        if (dups is not null && cache is not null)
        {
            foreach (var (hy, bIdx) in dups)
            {
                var (_, parent, id, _) = batch[bIdx];
                if (cache.TryGet(parent, id, out DecodingState? hit))
                    hy.Dec = hit!;
            }
        }
    }

    ReadOnlySpan<float> EmbRow(uint id) => _decEmb.AsSpan((int)id * _decDim, _decDim);

    float[] DecoderY(List<uint> ctx)
    {
        int d = _decDim, c = _context;
        if (_decConv2 is DecConv2 c2)
        {
            int k2 = c2.K2;
            int k1 = c + 1 - k2;
            float[] rows = BufPool.Rent(c * d);
            for (int idx = 0; idx < c; idx++)
                Array.Copy(_decEmb, (int)ctx[ctx.Count - c + idx] * d, rows, idx * d, d);

            float[] h1 = BufPool.Rent(k2 * d);
            for (int t = 0; t < k2; t++)
            {
                for (int o = 0; o < d; o++)
                {
                    int g = o / 4;
                    float a = 0;
                    for (int ii = 0; ii < 4; ii++)
                        for (int k = 0; k < k1; k++)
                            a += _decConv[(o * 4 + ii) * k1 + k] * rows[(t + k) * d + g * 4 + ii];
                    h1[t * d + o] = MathF.Max(a, 0);
                }
            }

            float[] dw = BufPool.Rent(d);
            for (int o = 0; o < d; o++)
            {
                float a = c2.DwB[o];
                for (int t = 0; t < k2; t++)
                    a += c2.DwW[o * k2 + t] * h1[t * d + o];
                dw[o] = a;
            }

            float[] y = BufPool.Rent(d);
            Array.Copy(h1, (k2 - 1) * d, y, 0, d);
            float[] vg = c2.LinIn.ApplyPooled(dw.AsSpan(0, d), 1);
            int half = d / 2;
            float[] mid = BufPool.Rent(half);
            for (int j = 0; j < half; j++)
            {
                float g = vg[half + j];
                mid[j] = vg[j] * (g * Acts.Sigmoid(g));
            }
            float[] res = c2.LinOut.ApplyPooled(mid.AsSpan(0, half), 1);
            for (int o = 0; o < d; o++)
                y[o] += c2.Gate * res[o];
            BufPool.Return(rows);
            BufPool.Return(h1);
            BufPool.Return(dw);
            BufPool.Return(vg);
            BufPool.Return(mid);
            BufPool.Return(res);
            return y;
        }

        float[] rowsPlain = BufPool.Rent(c * d);
        for (int idx = 0; idx < c; idx++)
            Array.Copy(_decEmb, (int)ctx[ctx.Count - c + idx] * d, rowsPlain, idx * d, d);
        float[] yPlain = BufPool.Rent(d);
        for (int o = 0; o < d; o++)
        {
            int g = o / 4;
            float a = 0;
            for (int ii = 0; ii < 4; ii++)
                for (int k = 0; k < c; k++)
                    a += _decConv[(o * 4 + ii) * c + k] * rowsPlain[k * d + g * 4 + ii];
            yPlain[o] = MathF.Max(a, 0);
        }
        BufPool.Return(rowsPlain);
        return yPlain;
    }

    float[] DecoderOut(List<uint> ctx, float[] h, int lang)
    {
        float[] y = DecoderY(ctx);
        int d = _decDim;
        if (_lstm is not null)
        {
            float[] pb = BufPool.Rent(_lstm.Proj.N);
            Span<float> p = pb.AsSpan(0, _lstm.Proj.N);
            _lstm.Project(h, p);
            for (int i = 0; i < d; i++) y[i] += _lstm.Gate * p[i];
            BufPool.Return(pb);
        }
        if (lang < _langDec.Count) TensorUtil.Add(y.AsSpan(0, d), _langDec[lang]);
        float[] outv = _joinerDec.ApplyPooled(y.AsSpan(0, d), 1);
        BufPool.Return(y);
        return outv;
    }

    internal void LstmStepBlank(float[] h, float[] c)
    {
        if (_lstm is not null)
        {
            _lstm.Step(EmbRow(0), h, c);
        }
    }

    internal float[] InitDecoderOut(List<uint> ctx, float[] h, int lang) => DecoderOut(ctx, h, lang);

    static float LogSumExp(ReadOnlySpan<float> logit, float m) => LogSumExpSpan(logit, m);

    static float LogSumExpSpan(ReadOnlySpan<float> logit, float m)
    {
        float s = SimdOps.SumExpShifted(logit, m);
        return m + MathF.Log(s);
    }


    static void JointTanh(Span<float> h, ReadOnlySpan<float> ep, ReadOnlySpan<float> dec)
    {
        int n = h.Length;
        int c = 0;
        if (System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated && n >= 8)
        {
            ref float hr = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(h);
            ref float er = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(ep);
            ref float dr = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dec);
            for (; c <= n - 8; c += 8)
            {
                var sum = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref System.Runtime.CompilerServices.Unsafe.Add(ref er, c))
                    + System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref System.Runtime.CompilerServices.Unsafe.Add(ref dr, c));
                sum.StoreUnsafe(ref System.Runtime.CompilerServices.Unsafe.Add(ref hr, c));
            }
        }
        else if (System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated && n >= 4)
        {
            ref float hr = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(h);
            ref float er = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(ep);
            ref float dr = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dec);
            for (; c <= n - 4; c += 4)
            {
                var sum = System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref System.Runtime.CompilerServices.Unsafe.Add(ref er, c))
                    + System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref System.Runtime.CompilerServices.Unsafe.Add(ref dr, c));
                sum.StoreUnsafe(ref System.Runtime.CompilerServices.Unsafe.Add(ref hr, c));
            }
        }
        for (; c < n; c++) h[c] = ep[c] + dec[c];
        SimdOps.TanhInPlace(h);
    }

    float[] JointRows(float[] ep, int i, List<Hyp> hyps)
    {
        int jd = _joinerEnc.N;
        float[] h = BufPool.Rent(hyps.Count * jd);
        for (int hi = 0; hi < hyps.Count; hi++)
        {
            float[] o = hyps[hi].Dec.Out;
            JointTanh(h.AsSpan(hi * jd, jd), ep.AsSpan(i * jd, jd), o);
        }
        return h;
    }

    void BeamRnnt(float[] enc, int t, int lang, List<Hyp> hyps, uint frame0, int beam, ContextGraph? ctx, DecoderCache? cache)
    {
        float[] ep = _joinerEnc.ApplyPooled(enc, t);
        (Linear output, uint[] ids) = _joinerOut[lang];
        var cand = new List<(float score, int hi, int k, float lp)>(beam + 1);
        (float Val, int Idx)[]? topRent = beam > 16 ? new (float, int)[beam] : null;
        Span<(float Val, int Idx)> topBuf = topRent is not null ? topRent : stackalloc (float, int)[beam];
        for (int i = 0; i < t; i++)
        {
            cand.Clear();
            int nh = hyps.Count;
            float[] hrows = JointRows(ep, i, hyps);
            float[] lg = output.ApplyPooled(hrows.AsSpan(0, nh * _joinerEnc.N), nh);
            int vn = output.N;
            // returned after the candidate loop below
            for (int hi = 0; hi < nh; hi++)
            {
                ReadOnlySpan<float> logit = lg.AsSpan(hi * vn, vn);
                float baseLp = hyps[hi].LogP;
                if (ctx is null)
                {
                    int kk = SimdOps.TopK(logit, beam, topBuf);
                    float lse = LogSumExpSpan(logit, topBuf[0].Val);
                    for (int t0 = 0; t0 < kk; t0++)
                    {
                        (float raw, int k) = topBuf[t0];
                        float lp = raw - lse;
                        float score = baseLp + lp;
                        if (cand.Count != beam || score > cand[^1].score)
                        {
                            int pos = cand.Count;
                            while (pos > 0 && score > cand[pos - 1].score) pos--;
                            cand.Insert(pos, (score, hi, k, lp));
                            if (cand.Count > beam) cand.RemoveAt(cand.Count - 1);
                        }
                    }
                }
                else
                {
                    float m = SimdOps.Max(logit);
                    float lse = LogSumExpSpan(logit, m);
                    for (int k = 0; k < vn; k++)
                    {
                        float lp = logit[k] - lse;
                        float score = baseLp + lp;
                        uint id0 = ids[k];
                        if (id0 != 0) score += ctx.Delta(hyps[hi].Ctx, id0);
                        if (cand.Count != beam || score > cand[^1].score)
                        {
                            int pos = cand.Count;
                            while (pos > 0 && score > cand[pos - 1].score) pos--;
                            cand.Insert(pos, (score, hi, k, lp));
                            if (cand.Count > beam) cand.RemoveAt(cand.Count - 1);
                        }
                    }
                }
            }
            var next = new List<Hyp>(cand.Count);
            foreach ((float score, int hi, int k, float lp) in cand)
            {
                uint id = ids[k];
                // Blank and non-blank both start by sharing the parent decoder. Non-blank
                // clones only when Advance would mutate a Dec still referenced elsewhere.
                Hyp hy = new Hyp
                {
                    Dec = hyps[hi].Dec,
                    LogP = hyps[hi].LogP,
                    Toks = new List<AsrToken>(hyps[hi].Toks),
                    Pending = hyps[hi].Pending,
                    Ctx = hyps[hi].Ctx,
                };
                hy.LogP = score;
                if (id != 0)
                {
                    if (ctx is not null)
                    {
                        var (ns, _) = ctx.Step(hy.Ctx, id);
                        hy.Ctx = ns;
                    }
                    hy.Toks.Add(new AsrToken { Id = id, Frame = frame0 + (uint)i, LogP = lp });
                    hy.Pending = true;
                }
                Hyp? merge = next.Find(o => o.SameText(hy));
                if (merge is not null)
                {
                    float a = MathF.Max(merge.LogP, hy.LogP);
                    float b = MathF.Min(merge.LogP, hy.LogP);
                    merge.LogP = a + MathF.Log(1f + MathF.Exp(b - a));
                }
                else next.Add(hy);
            }
            // Drop parents before Advance so they are not treated as Dec sharers.
            hyps.Clear();
            hyps.AddRange(next);
            AdvancePendingBatch(next, cache);
            BufPool.Return(hrows);
            BufPool.Return(lg);
        }
        BufPool.Return(ep);
    }

    List<AsrToken> BeamTdt(float[] enc, int t, int lang, int beam, ContextGraph? ctx)
    {
        if (t == 0) return [];
        DecoderCache? cache = DecoderCacheEnabled ? new DecoderCache() : null;
        if (cache is not null) LastDecoderCache = cache;
        float[] ep = _joinerEnc.ApplyPooled(enc, t);
        (Linear output, uint[] ids) = _joinerOut[lang];
        var buckets = new List<Hyp>[t];
        for (int i = 0; i < t; i++) buckets[i] = new List<Hyp>();
        var done = new List<Hyp>();
        buckets[0].Add(Hyp.Start(this, lang));
        var cand = new List<(float score, int k, int d, float tokLp)>(beam + 1);
        (float Val, int Idx)[]? topRent = beam > 16 ? new (float, int)[beam] : null;
        Span<(float Val, int Idx)> topBuf = topRent is not null ? topRent : stackalloc (float, int)[beam];
        int dnMax = _dur!.N;
        float[]? ldRent = dnMax > 16 ? new float[dnMax] : null;
        Span<float> ld = ldRent is not null ? ldRent : stackalloc float[dnMax];

        void Push(List<Hyp> list, Hyp hy)
        {
            Hyp? o = list.Find(x => x.SameText(hy));
            if (o is not null)
            {
                float a = MathF.Max(o.LogP, hy.LogP);
                float b = MathF.Min(o.LogP, hy.LogP);
                o.LogP = a + MathF.Log(1f + MathF.Exp(b - a));
            }
            else list.Add(hy);
        }

        for (int i = 0; i < t; i++)
        {
            List<Hyp> cur = buckets[i];
            buckets[i] = new List<Hyp>();
            for (int round = 0; round <= 5; round++)
            {
                if (cur.Count == 0) break;
                int keep = Math.Min(beam, cur.Count);
                for (int j = 0; j < keep; j++)
                {
                    int best = j;
                    for (int m = j + 1; m < cur.Count; m++)
                        if (cur[m].LogP > cur[best].LogP) best = m;
                    (cur[j], cur[best]) = (cur[best], cur[j]);
                }
                if (cur.Count > keep) cur.RemoveRange(keep, cur.Count - keep);

                AdvancePendingBatch(cur, cache, done, buckets);

                var stay = new List<Hyp>();
                int nh = cur.Count;
                float[] hrows = JointRows(ep, i, cur);
                float[] lgall = output.ApplyPooled(hrows.AsSpan(0, nh * _joinerEnc.N), nh);
                float[] ldall = _dur!.ApplyPooled(hrows.AsSpan(0, nh * _joinerEnc.N), nh);
                int vn = output.N, dn = _dur.N;
                for (int hi = 0; hi < nh; hi++)
                {
                    Hyp hy = cur[hi];
                    ReadOnlySpan<float> vLogit = lgall.AsSpan(hi * vn, vn);
                    int kk = SimdOps.TopK(vLogit, beam, topBuf);
                    float vLse = LogSumExpSpan(vLogit, topBuf[0].Val);

                    ReadOnlySpan<float> dLogit = ldall.AsSpan(hi * dn, dn);
                    float dm = SimdOps.Max(dLogit);
                    float dLse = LogSumExpSpan(dLogit, dm);
                    for (int d = 0; d < dn; d++) ld[d] = dLogit[d] - dLse;

                    cand.Clear();
                    for (int ti = 0; ti < kk; ti++)
                    {
                        (float raw, int k) = topBuf[ti];
                        float tokLp = raw - vLse;
                        uint idK = ids[k];
                        for (int d = 0; d < dn; d++)
                        {
                            if (idK == 0 && d == 0) continue;
                            float score = hy.LogP + tokLp + ld[d];
                            if (cand.Count == beam && score <= cand[^1].score) continue;
                            int pos = cand.Count;
                            while (pos > 0 && score > cand[pos - 1].score) pos--;
                            cand.Insert(pos, (score, k, d, tokLp));
                            if (cand.Count > beam) cand.RemoveAt(cand.Count - 1);
                        }
                    }
                    foreach ((float score, int k, int d, float tokLp) in cand)
                    {
                        uint id = ids[k];
                        // Share decoder state for blank and non-blank; clone on Advance if shared.
                        Hyp nhy = new Hyp
                        {
                            Dec = hy.Dec,
                            LogP = hy.LogP,
                            Toks = new List<AsrToken>(hy.Toks),
                            Pending = hy.Pending,
                            Ctx = hy.Ctx,
                        };
                        nhy.LogP = score;
                        if (id != 0)
                        {
                            if (ctx is not null)
                            {
                                var (ns, dlt) = ctx.Step(nhy.Ctx, id);
                                nhy.Ctx = ns;
                                nhy.LogP += dlt;
                            }
                            nhy.Toks.Add(new AsrToken { Id = id, Frame = (uint)i, LogP = tokLp });
                            nhy.Pending = true;
                        }
                        if (d == 0) Push(stay, nhy);
                        else if (i + d >= t) Push(done, nhy);
                        else Push(buckets[i + d], nhy);
                    }
                }
                BufPool.Return(hrows);
                BufPool.Return(lgall);
                BufPool.Return(ldall);
                cur = stay;
            }
            AdvancePendingBatch(cur, cache, done, buckets);
            foreach (Hyp hy in cur)
            {
                if (i + 1 >= t) Push(done, hy);
                else Push(buckets[i + 1], hy);
            }
        }
        if (ctx is not null)
        {
            foreach (Hyp h in done) h.LogP += ctx.Finalize(h.Ctx);
        }
        BufPool.Return(ep);
        return Hyp.Best(done);
    }

    static bool DecShared(DecodingState dec, Hyp self, List<Hyp> list)
    {
        for (int i = 0; i < list.Count; i++)
        {
            Hyp o = list[i];
            if (!ReferenceEquals(o, self) && ReferenceEquals(o.Dec, dec))
                return true;
        }
        return false;
    }

    static bool DecShared(DecodingState dec, Hyp self, List<Hyp> cur, List<Hyp> done, List<Hyp>[] buckets)
    {
        if (DecShared(dec, self, cur) || DecShared(dec, self, done))
            return true;
        for (int b = 0; b < buckets.Length; b++)
        {
            if (DecShared(dec, self, buckets[b]))
                return true;
        }
        return false;
    }
}

sealed class Hyp
{
    public DecodingState Dec = null!;
    public float LogP;
    public List<AsrToken> Toks = new();
    public bool Pending;
    public ushort Ctx;

    public static Hyp Start(AsrModel m, int lang) => new() { Dec = new DecodingState(m, lang), LogP = 0 };

    public Hyp Clone() => new()
    {
        Dec = Dec.Clone(),
        LogP = LogP,
        Toks = new List<AsrToken>(Toks),
        Pending = Pending,
        Ctx = Ctx,
    };

    public bool SameText(Hyp o)
    {
        if (Toks.Count != o.Toks.Count) return false;
        for (int i = 0; i < Toks.Count; i++)
            if (Toks[i].Id != o.Toks[i].Id) return false;
        return true;
    }

    public static List<AsrToken> Best(List<Hyp> hyps)
    {
        if (hyps.Count == 0) return [];
        Hyp best = hyps[0];
        for (int i = 1; i < hyps.Count; i++)
            if (hyps[i].LogP > best.LogP) best = hyps[i];
        return best.Toks;
    }
}
