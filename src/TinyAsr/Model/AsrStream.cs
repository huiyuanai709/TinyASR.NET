using TinyAsr.Audio;
using TinyAsr.Zipformer;

namespace TinyAsr.Model;

/// <summary>
/// Causal Zipformer streaming pass: 320 ms feature windows with left-context layer state,
/// greedy decode per completed chunk (matches tinyasr Stream::accept).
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
    int _processed;
    readonly DecodingState _dec;
    bool _finished;

    public AsrStream(AsrModel model, int lang)
    {
        _m = model;
        _lang = lang;
        _embedCache = new float[3 * Embed.Fw * Embed.C3];
        _states = new List<LayerState[]>();
        foreach (Stack st in model.Stacks)
            _states.Add(LayerState.ForStack(st, model.LeftContext));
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
            for (int i = 0; i < f.Length; i++) _feats.Add(f[i]);
            _nFeat = ready;
        }

        var output = new List<AsrToken>();
        int win = Window, step = Step;
        while (_chunks * step + win <= _nFeat)
        {
            int s = _chunks * step - _feat0;
            float[] slice = new float[win * Fbank.Bins];
            for (int i = 0; i < slice.Length; i++) slice[i] = _feats[s * Fbank.Bins + i];
            output.AddRange(Chunk(slice));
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
        float[] pad = new float[Math.Max(Window * 160, 16000)];
        var output = Accept(pad);
        _finished = true;
        output.AddRange(Accept(ReadOnlySpan<float>.Empty));
        return output;
    }

    List<AsrToken> Chunk(float[] feats)
    {
        int win = Window;
        var (x, tc) = _m.Embed.Convs(feats, win, pad: 0);
        int t = tc - 3; // == chunk
        float[] y = _m.Embed.ConvNeXtStream(_embedCache, x, tc, out float[] nextCache);
        _embedCache = nextCache;
        float[] e = _m.Embed.Finish(y, t);
        float[] lv = _m.LangVecAt(_lang);
        for (int i = 0; i < t; i++)
            for (int c = 0; c < lv.Length; c++)
                e[i * lv.Length + c] += lv[c];

        int left = _m.LeftContext;
        bool[] masked = new bool[left];
        for (int j = 0; j < left; j++)
            masked[j] = j + _processed < left;
        _processed += t;

        var (enc, te) = _m.EncodeStreaming(e, t, _states, masked);
        uint frame0 = (uint)(_chunks * t / 2);
        return _m.GreedyStream(enc, te, _lang, _dec, frame0);
    }

    static ReadOnlySpan<float> CollectionsMarshalAsSpan(List<float> list)
    {
        return System.Runtime.InteropServices.CollectionsMarshal.AsSpan(list);
    }
}
