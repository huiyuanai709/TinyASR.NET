using TinyAsr.Vad;

namespace TinyAsr.Model;

public sealed class AsrWord
{
    public required string Text { get; init; }
    public float Start { get; init; }
    public float End { get; init; }
}

public abstract record AsrEvent;
public sealed record CommitEvent(IReadOnlyList<AsrWord> Words) : AsrEvent;
public sealed record PartialEvent(IReadOnlyList<AsrWord> Open, IReadOnlyList<AsrWord> Tail) : AsrEvent;

/// <summary>
/// Live session: Silero VAD + periodic full-context re-decode of the open region
/// (second-pass-only, similar to tinyasr skip_stream). Emits Partial and Commit.
/// </summary>
public sealed class AsrSession
{
    const int Sr = 16000;
    const int Fr = 640;
    const int PauseFrames = 8;
    const int RefreshSamples = 5120;
    const float VadOn = 0.5f;
    const float VadOff = 0.35f;

    readonly AsrModel _model;
    readonly SileroVad _vad;
    readonly int _lang;
    readonly int _beam;
    readonly VadState _vst = new();
    readonly List<float> _pending = new();
    readonly List<float> _audio = new();
    readonly List<bool> _voiced = new();
    int _vadDone;
    bool _vadIn;
    bool _finished;
    int _open0;
    int _lastFullAt;
    string _lastPartial = "";

    public AsrSession(AsrModel model, SileroVad vad, string lang = "", int beam = AsrModel.DefaultBeam)
    {
        _model = model;
        _vad = vad;
        _lang = model.ResolveLang(lang);
        _beam = beam <= 0 ? AsrModel.DefaultBeam : beam;
    }

    public List<AsrEvent> Push(ReadOnlySpan<float> samples)
    {
        var events = new List<AsrEvent>();
        if (_finished || samples.IsEmpty) return events;
        for (int i = 0; i < samples.Length; i++) _pending.Add(samples[i]);
        while (_pending.Count >= Fr)
        {
            for (int i = 0; i < Fr; i++) _audio.Add(_pending[i]);
            _pending.RemoveRange(0, Fr);

            while (_vadDone + SileroVad.Chunk <= _audio.Count)
            {
                float[] chunk = new float[SileroVad.Chunk];
                for (int i = 0; i < SileroVad.Chunk; i++) chunk[i] = _audio[_vadDone + i];
                float p = _vad.Forward(_vst, chunk);
                _vadIn = p > VadOn || (_vadIn && p > VadOff);
                _vadDone += SileroVad.Chunk;
            }

            int frames = _audio.Count / Fr;
            while (_voiced.Count < frames) _voiced.Add(_vadIn);

            int pos = _audio.Count;
            bool wantRefresh = pos - _lastFullAt >= RefreshSamples;
            bool atPause = IsPause(frames);
            if (wantRefresh || atPause)
                events.AddRange(Redecode(frames, commit: atPause && HasSpeechSinceOpen()));
        }
        return events;
    }

    public List<AsrEvent> Finish()
    {
        var events = new List<AsrEvent>();
        if (_finished) return events;
        _finished = true;
        if (_pending.Count > 0)
        {
            while (_pending.Count % Fr != 0) _pending.Add(0);
            events.AddRange(Push(_pending.ToArray()));
            _pending.Clear();
        }
        int frames = _audio.Count / Fr;
        events.AddRange(Redecode(frames, commit: true));
        return events;
    }

    List<AsrEvent> Redecode(int frames, bool commit)
    {
        var events = new List<AsrEvent>();
        _lastFullAt = _audio.Count;
        int startFrame = _open0;
        int ctxFrames = Math.Min(startFrame, (4 * Sr) / Fr);
        int f0 = startFrame - ctxFrames;
        int s0 = f0 * Fr;
        int s1 = frames * Fr;
        if (s1 <= s0) return events;
        float[] slice = new float[s1 - s0];
        for (int i = 0; i < slice.Length; i++) slice[i] = _audio[s0 + i];
        List<AsrToken> toks = _model.Full(slice, _lang, _beam);
        List<AsrWord> words = TokensToWords(toks, f0);
        float openStart = startFrame * Fr / (float)Sr;
        words = words.Where(w => w.End >= openStart - 0.05f).ToList();

        if (commit && words.Count > 0)
        {
            _open0 = frames;
            _lastPartial = "";
            events.Add(new CommitEvent(words));
            events.Add(new PartialEvent([], []));
        }
        else
        {
            string shown = string.Join(LangUsesChar() ? "" : " ", words.Select(w => w.Text));
            if (shown != _lastPartial)
            {
                _lastPartial = shown;
                events.Add(new PartialEvent(words, []));
            }
        }
        return events;
    }

    bool LangUsesChar() => _model.Languages[_lang].Units == "char";

    bool HasSpeechSinceOpen()
    {
        for (int i = _open0; i < _voiced.Count; i++)
            if (_voiced[i]) return true;
        return false;
    }

    bool IsPause(int frames)
    {
        if (frames - _open0 < PauseFrames) return false;
        for (int i = frames - PauseFrames; i < frames; i++)
            if (i >= 0 && i < _voiced.Count && _voiced[i]) return false;
        return HasSpeechSinceOpen();
    }

    List<AsrWord> TokensToWords(List<AsrToken> toks, int frameBase)
    {
        var words = new List<AsrWord>();
        var buf = new System.Text.StringBuilder();
        float start = -1, end = -1;
        void Flush()
        {
            if (buf.Length == 0) return;
            words.Add(new AsrWord { Text = buf.ToString(), Start = start, End = end });
            buf.Clear();
            start = -1;
        }
        foreach (AsrToken tok in toks)
        {
            if (tok.Id == 0 || tok.Id >= (uint)_model.Pieces.Count) continue;
            string piece = _model.Pieces[(int)tok.Id];
            if (piece.Length >= 2 && piece[0] == '<' && piece[^1] == '>') continue;
            float t0 = (frameBase + tok.Frame) * Fr / (float)Sr;
            float t1 = t0 + Fr / (float)Sr;
            if (piece.Length > 0 && piece[0] == '▁')
            {
                Flush();
                buf.Append(piece.AsSpan(1));
                start = t0;
                end = t1;
            }
            else if (LangUsesChar())
            {
                Flush();
                buf.Append(piece);
                start = t0;
                end = t1;
                Flush();
            }
            else
            {
                if (start < 0) start = t0;
                buf.Append(piece);
                end = t1;
            }
        }
        Flush();
        return words;
    }
}
