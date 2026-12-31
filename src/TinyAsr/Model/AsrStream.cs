using TinyAsr.Kernels;
using TinyAsr.Audio;
using TinyAsr.Zipformer;

namespace TinyAsr.Model;

/// <summary>
/// Causal streaming pass: Zipformer uses left-context layer state; Zapformer re-encodes a
/// sliding feature window with chunk/left causal masks (matches tinyasr Stream::chunk).
/// </summary>
public sealed class AsrStream
{
    readonly AsrModel _m;
    readonly int _lang;
    readonly Fbank _fb = new();
    readonly List<float> _audio = new();
    int _audio0;
    readonly List<float> _feats = new();
    int _feat0;
    int _nFeat;
    int _chunks;
    float[] _embedCache;
    readonly List<LayerState[]> _states;
    readonly List<float> _zapFeats = new();
    int _processed;
    readonly DecodingState _dec;
    bool _finished;
    readonly bool _isZap;

    public AsrStream(AsrModel model, int lang)
    {
        _m = model;
        _lang = lang;
        _isZap = model.IsZapformer;
        _embedCache = _isZap ? [] : new float[3 * Embed.Fw * Embed.C3];
        _states = new List<LayerState[]>();
        if (!_isZap)
        {
            foreach (Stack st in model.Stacks)
                _states.Add(LayerState.ForStack(st, model.LeftContext));
        }
        _dec = model.NewDecoder(lang);
    }

    int Window => 2 * _m.ChunkSize + 13;
    int Step => 2 * _m.ChunkSize;

    public List<AsrToken> Accept(ReadOnlySpan<float> x)
    {
        for (int i = 0; i < x.Length; i++) _audio.Add(x[i]);
        int n = _audio0 + _audio.Count;
        int ready = _finished ? Fbank.NumFrames(n) : Fbank.NumReady(n);
        if (ready > _nFeat)
        {
            float[] f = _fb.FramesAt(CollectionsMarshalAsSpan(_audio), _audio0, _nFeat, ready);
            int nNew = (ready - _nFeat) * Fbank.Bins;
            for (int i = 0; i < nNew; i++) _feats.Add(f[i]);
            BufPool.Return(f);
            _nFeat = ready;
        }

        var output = new List<AsrToken>();
        int win = Window, step = Step;
        while (_chunks * step + win <= _nFeat)
        {
            int s = _chunks * step - _feat0;
            int sliceLen = win * Fbank.Bins;
            float[] slice = BufPool.Rent(sliceLen);
            for (int i = 0; i < sliceLen; i++) slice[i] = _feats[s * Fbank.Bins + i];
            try { output.AddRange(Chunk(slice, win)); }
            finally { BufPool.Return(slice); }
            _chunks++;
        }

        int f0 = _chunks * step;
        if (f0 > _feat0)
        {
            int drop = (f0 - _feat0) * Fbank.Bins;
            _feats.RemoveRange(0, drop);
            _feat0 = f0;
        }
        int a0 = _nFeat > 0 ? Math.Max((_nFeat * 160) - 120, _audio0) : _audio0;
        if (_nFeat > 0 && a0 > _audio0)
        {
            _audio.RemoveRange(0, a0 - _audio0);
            _audio0 = a0;
        }
        return output;
    }

    public List<AsrToken> Finish()
    {
        float[] pad = BufPool.Rent(Math.Max(Window * 160, 16000));
        pad.AsSpan(0, Math.Max(Window * 160, 16000)).Clear();
        List<AsrToken> output;
        try { output = Accept(pad.AsSpan(0, Math.Max(Window * 160, 16000))); }
        finally { BufPool.Return(pad); }
        _finished = true;
        output.AddRange(Accept(ReadOnlySpan<float>.Empty));
        return output;
    }

    List<AsrToken> Chunk(float[] feats, int win)
    {
        if (_isZap)
        {
            int step = Step;
            int maxF = 2 * (_m.LeftContext + _m.ChunkSize) + 16;
            int featNeed = win * Fbank.Bins;
            if (_zapFeats.Count == 0)
            {
                for (int i = 0; i < featNeed; i++) _zapFeats.Add(feats[i]);
            }
            else
            {
                int tailStart = (win - step) * Fbank.Bins;
                for (int i = tailStart; i < featNeed; i++) _zapFeats.Add(feats[i]);
                int curF = _zapFeats.Count / Fbank.Bins;
                if (curF > maxF)
                    _zapFeats.RemoveRange(0, (curF - maxF) * Fbank.Bins);
            }

            int nf = _zapFeats.Count / Fbank.Bins;
            int zapLen = nf * Fbank.Bins;
            float[] zapArr = BufPool.Rent(zapLen);
            CollectionsMarshalAsSpan(_zapFeats).Slice(0, zapLen).CopyTo(zapArr.AsSpan(0, zapLen));
            var (enc, te) = _m.EncodeZapStream(zapArr, nf, _lang);
            BufPool.Return(zapArr);
            int outStep = Math.Max(_m.ChunkSize / 2, 1);
            int take = Math.Min(outStep, te);
            if (take == 0)
            {
                if (enc.Length > 0) BufPool.Return(enc);
                return [];
            }
            int encDim = _m.EncoderDim;
            int off = (te - take) * encDim;
            int sliceLen = take * encDim;
            float[] slice = BufPool.Rent(sliceLen);
            Array.Copy(enc, off, slice, 0, sliceLen);
            uint frame0 = (uint)(_chunks * outStep);
            var emitted = _m.GreedyStream(slice, take, _lang, _dec, frame0);
            BufPool.Return(slice);
            if (enc.Length > 0) BufPool.Return(enc);
            return emitted;
        }

        var (x, tc) = _m.Embed.Convs(feats, win, pad: 0);
        int t = tc - 3; // == chunk
        float[] y = _m.Embed.ConvNeXtStream(_embedCache, x, tc, out float[] nextCache);
        _embedCache = nextCache;
        float[] e = _m.Embed.Finish(y, t);
        BufPool.Return(x);
        BufPool.Return(y);
        float[] lv = _m.LangVecAt(_lang);
        for (int i = 0; i < t; i++)
            for (int c = 0; c < lv.Length; c++)
                e[i * lv.Length + c] += lv[c];

        int left = _m.LeftContext;
        bool[] masked = new bool[left];
        for (int j = 0; j < left; j++)
            masked[j] = j + _processed < left;
        _processed += t;

        var (encZ, teZ) = _m.EncodeStreaming(e, t, _states, masked);
        BufPool.Return(e);
        uint frame0Z = (uint)(_chunks * t / 2);
        var toks = _m.GreedyStream(encZ, teZ, _lang, _dec, frame0Z);
        BufPool.Return(encZ);
        return toks;
    }

    static ReadOnlySpan<float> CollectionsMarshalAsSpan(List<float> list)
        => System.Runtime.InteropServices.CollectionsMarshal.AsSpan(list);
}
