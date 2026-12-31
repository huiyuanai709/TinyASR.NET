using System.Diagnostics;
using System.Text;
using TinyAsr.Vad;

namespace TinyAsr.Model;

public sealed class AsrWord
{
    public required string Text { get; init; }
    public float Start { get; init; }
    public float End { get; init; }
    /// <summary>When true, do not insert a space before this word (BPE join / break markers).</summary>
    public bool Join { get; init; }
}

public abstract record AsrEvent;
public sealed record CommitEvent(IReadOnlyList<AsrWord> Words) : AsrEvent;
public sealed record PartialEvent(IReadOnlyList<AsrWord> Open, IReadOnlyList<AsrWord> Tail) : AsrEvent;
public sealed record EouEvent(float At, float Prob) : AsrEvent;

/// <summary>
/// Live session ported from tinyasr's <c>session.rs</c> (the web demo worker logic).
/// One streaming pass over all the audio gives the live text; the "open" region (after the last frozen
/// sentence) is re-decoded with full context at every short pause and every 0.32 s of new audio, with left
/// context before it. Speech / silence: Silero VAD. A sentence ends when the model's end-of-turn head says the
/// speaker has finished (read at 0.24 s of silence, a "no" again at 0.48 s), after 3 s of silence anyway, or when
/// the re-decode writes . ? ! and the next sentence has already started; <see cref="Finish"/> freezes everything.
/// </summary>
public sealed class AsrSession
{
    const int Sr = 16000;
    const int Fr = 640;
    const int Ctx = 4 * Sr;
    const int Pause = 8;
    const int Pad = 6;
    const int Refresh = 5120;
    const int Onset = 5;
    const int Heard = 10;
    const double Sure = 1.5;
    const int CapLen = 20 * Sr;
    const int TailPad = 12800;
    const double Lag = 0.32;

    /// <summary>A word with emission times (s): T first token, Te last token, Tw last token with a letter or digit.</summary>
    sealed class W
    {
        public string Text = "";
        public double T, Te, Tw;
        public List<(int Offset, double T)> Ts = new();
        public bool Join;
        public W Clone() => new() { Text = Text, T = T, Te = Te, Tw = Tw, Ts = new(Ts), Join = Join };
    }

    readonly AsrModel _model;
    readonly SileroVad _vad;
    readonly int _lang;
    readonly LangInfo _li;
    readonly int _beam;
    readonly AsrStream _stream;
    readonly Stopwatch _clock = Stopwatch.StartNew();

    readonly List<AsrToken> _stoks = new();
    readonly List<float> _pending = new();
    readonly List<float> _aud = new();
    readonly List<bool> _vf = new();
    double _lastEnd;
    long _aud0;
    long _pos;
    long _open0;
    List<W> _open = new();
    List<W> _sure = new();
    int _heard;
    long _fullAt;
    bool _fullDirty;
    long _quiet;
    readonly List<float> _vbuf = new();
    readonly VadState _vst = new();
    bool _vOn;
    bool _spoke;
    bool _eou;
    long _turn0;
    double _gap;
    long _ctxLen;
    bool _ended = true;
    int _ntok;
    long _decLen;
    string _lastShown = "";
    bool _finished;
    readonly List<AsrEvent> _ev = new();
    bool _unfinished;
    bool _skipStream;
    double _streamSecs;
    long _streamAud;
    List<(double Te, string W)> _openEnds = new();
    List<(double Te, string W)> _prevEnds = new();
    List<(double Te, string W)> _lastFrozen = new();

    public AsrSession(AsrModel model, SileroVad vad, string lang = "", int beam = AsrModel.DefaultBeam)
    {
        _model = model;
        _vad = vad;
        _lang = model.ResolveLang(lang);
        _li = model.Languages[_lang];
        _beam = beam <= 0 ? AsrModel.DefaultBeam : beam;
        _stream = new AsrStream(model, _lang);
    }

    /// <summary>Feed 16 kHz audio (any length); returns what changed.</summary>
    public List<AsrEvent> Push(ReadOnlySpan<float> samples)
    {
        if (_finished) return new List<AsrEvent>();
        foreach (float s in samples) _pending.Add(s);
        int n = _pending.Count / Fr * Fr;
        for (int off = 0; off < n; off += Fr)
        {
            var f = new float[Fr];
            for (int i = 0; i < Fr; i++) f[i] = _pending[off + i];
            Frame(f);
        }
        _pending.RemoveRange(0, n);
        return TakeEvents();
    }

    /// <summary>End of audio: the rest (zero padded to a frame) is processed and the open text is committed.</summary>
    public List<AsrEvent> Finish()
    {
        if (_finished) return new List<AsrEvent>();
        if (_pending.Count > 0)
        {
            var rest = _pending.ToArray();
            _pending.Clear();
            Frame(rest);
        }
        _finished = true;
        if (!_skipStream) _stream.Finish();
        Redecode(true);
        CloseLast();
        Commit(true);
        _stoks.Clear();
        Display();
        return TakeEvents();
    }

    List<AsrEvent> TakeEvents()
    {
        var ev = new List<AsrEvent>(_ev);
        _ev.Clear();
        return ev;
    }

    double Now() => _clock.Elapsed.TotalSeconds;

    bool CharUnits => _li.Units == "char";

    // ---- text helpers (tinyasr text.rs) ----

    List<W> Words(List<AsrToken> tk, long frameBase)
    {
        var outp = new List<W>();
        foreach (AsrToken k in tk)
        {
            if (k.Id == AsrModel.EouTokenId) continue;
            string p = k.Id < (uint)_model.Pieces.Count ? _model.Pieces[(int)k.Id] : "";
            double t = (frameBase + k.Frame) * 0.04;
            if (outp.Count > 0 && !p.StartsWith('▁'))
            {
                W last = outp[^1];
                last.Ts.Add((Encoding.UTF8.GetByteCount(last.Text), t));
                last.Text += p;
                last.Te = t;
                if (p.Any(char.IsLetterOrDigit)) last.Tw = t;
            }
            else
            {
                string w = p.Replace("▁", "");
                outp.Add(new W { Text = w, T = t, Te = t, Tw = t, Ts = new() { (0, t) } });
            }
        }
        outp.RemoveAll(w => w.Text.Length == 0);
        return outp;
    }

    static bool Wide(char c) => c >= '\u2E80' && char.IsLetter(c);

    /// <summary>Timed units inside words: whole words, or one per character for languages written without spaces.</summary>
    List<W> Units(List<W> ws)
    {
        if (!CharUnits) return ws;
        var outp = new List<W>(ws.Count);
        foreach (W w in ws)
        {
            if (w.Text.Any(Wide)) CharSplit(w, outp);
            else outp.Add(w);
        }
        return outp;
    }

    static void CharSplit(W w, List<W> outp)
    {
        // char index -> utf16 index
        var ch = new List<(int Idx, char C)>();
        for (int i = 0; i < w.Text.Length; i++)
        {
            ch.Add((i, w.Text[i]));
            if (char.IsHighSurrogate(w.Text[i]) && i + 1 < w.Text.Length) i++;
        }
        static bool Run(char c) => char.IsLetterOrDigit(c) && !Wide(c);
        static bool Opening(char c) => c is '«' or '“' or '「' or '『' or '《' or '(' or '（' or '"';
        var cl = new List<(int X, int Y)>();
        int a = 0;
        for (int i = 1; i <= ch.Count; i++)
        {
            bool nw = i == ch.Count || (!Opening(ch[i - 1].C)
                && (Wide(ch[i].C) || Opening(ch[i].C) || (Run(ch[i].C) && !(Run(ch[i - 1].C) || ch[i - 1].C is '.' or ',' or ':' or '\'' or '-' or '%'))));
            if (nw)
            {
                cl.Add((a, i));
                a = i;
            }
        }
        double Time(int utf16)
        {
            int bt = Encoding.UTF8.GetByteCount(w.Text.AsSpan(0, utf16));
            for (int i = w.Ts.Count - 1; i >= 0; i--)
                if (w.Ts[i].Offset <= bt) return w.Ts[i].T;
            return w.T;
        }
        for (int k = 0; k < cl.Count; k++)
        {
            var (x, y) = cl[k];
            int b0 = ch[x].Idx, b1 = ch[y - 1].Idx;
            int end = y < ch.Count ? ch[y].Idx : w.Text.Length;
            double t = Time(b0), te = Time(b1);
            outp.Add(new W { Text = w.Text[b0..end], T = t, Te = te, Tw = te, Ts = new() { (0, t) }, Join = k > 0 || w.Join });
        }
    }

    List<(float Start, float End)> Spans(List<W> ws, double from)
    {
        long f0 = _aud0 / Fr;
        bool? Voiced(long f)
        {
            long i = f - f0;
            return i >= 0 && i < _vf.Count ? _vf[(int)i] : null;
        }
        var outp = new List<(long A, long B)>(ws.Count);
        foreach (W w in ws)
        {
            long a0 = Math.Max((long)Math.Round((w.T - Lag) / 0.04, MidpointRounding.AwayFromZero), (long)Math.Round(from / 0.04, MidpointRounding.AwayFromZero));
            long b = (long)Math.Round((Math.Max(w.Tw, w.T) + 0.04 - Lag) / 0.04, MidpointRounding.AwayFromZero);
            long a = a0;
            b = Math.Max(b, a + 1);
            while (b - a > 1 && Voiced(a) == false) a++;
            while (b - a > 1 && Voiced(b - 1) == false) b--;
            outp.Add((a, b));
            from = b * 0.04;
        }
        for (int i = 1; i < outp.Count; i++)
            if (outp[i].A - outp[i - 1].B <= 3) outp[i - 1] = (outp[i - 1].A, outp[i].A);
        return outp.Select(o => ((float)(o.A * 0.04), (float)(o.B * 0.04))).ToList();
    }

    bool IsEnd(string w)
    {
        if (w.EndsWith('"') || w.EndsWith('»')) w = w[..^1];
        if (w.Length == 0) return false;
        if (w.EndsWith('.') || w.EndsWith('?') || w.EndsWith('!') || w.EndsWith('…') || w.EndsWith('។') || w.EndsWith('؟')) return true;
        return _li.Ends.Contains(w[^1]);
    }

    char EndMark => _li.FullStop;

    string ShowQuotes(string w)
    {
        if (_li.Quotes is string q && q.Length >= 2 && (w.Contains('«') || w.Contains('»')))
            return w.Replace('«', q[0]).Replace('»', q[1]);
        return w;
    }

    string TrimTrail(string w)
    {
        int n = w.Length;
        while (n > 0)
        {
            char c = w[n - 1];
            if (c is ',' or ';' or ':' or '—' or '–' or '-' or '،' or '؛' || _li.Trim.Contains(c)) n--;
            else break;
        }
        return w[..n];
    }

    static string Cap(string w)
    {
        for (int i = 0; i < w.Length; i++)
        {
            char c = w[i];
            if (char.IsLetterOrDigit(c))
            {
                if (!char.IsLetter(c)) return w;
                return w[..i] + char.ToUpperInvariant(c) + w[(i + 1)..];
            }
        }
        return w;
    }

    static string Norm(string w)
    {
        var sb = new StringBuilder();
        foreach (char c in w.ToLowerInvariant())
            if (char.IsLetterOrDigit(c)) sb.Append(c);
        return sb.ToString();
    }

    static int Edge(string s, bool front)
    {
        if (front)
        {
            for (int i = 0; i < s.Length; i++) if (char.IsLetterOrDigit(s[i])) return i;
            return s.Length;
        }
        for (int i = s.Length - 1; i >= 0; i--) if (char.IsLetterOrDigit(s[i])) return s.Length - 1 - i;
        return s.Length;
    }

    static List<W> BalanceQuotes(List<W> ws)
    {
        var outp = ws.Select(w =>
        {
            W c = w.Clone();
            int n = Edge(c.Text, true);
            c.Text = c.Text[..n].Replace('»', '«') + c.Text[n..];
            n = c.Text.Length - Edge(c.Text, false);
            c.Text = c.Text[..n] + c.Text[n..].Replace('«', '»');
            return c;
        }).ToList();
        var open = new List<int>();
        for (int i = 0; i < outp.Count; i++)
        {
            var t = new StringBuilder();
            foreach (char c in outp[i].Text)
            {
                if (c == '«') { open.Add(i); t.Append(c); }
                else if (c == '»') { if (open.Count > 0) { open.RemoveAt(open.Count - 1); t.Append(c); } }
                else t.Append(c);
            }
            outp[i].Text = t.ToString();
        }
        foreach (int i in open)
        {
            int k = outp[i].Text.LastIndexOf('«');
            if (k >= 0) outp[i].Text = outp[i].Text.Remove(k, 1);
        }
        outp.RemoveAll(w => w.Text.Length == 0);
        return outp;
    }

    bool OpenEnd(string w) => _li.Code != "km" && (!IsEnd(w) || (w.EndsWith(EndMark) && !w.EndsWith("...")));

    string Close(string w, bool finished)
    {
        string s = w.TrimEnd();
        string mark = EndMark.ToString();
        if (s.EndsWith(mark)) s = s[..^mark.Length];
        string b = TrimTrail(s);
        return finished ? b + mark : b + "...";
    }

    // ---- buffers ----

    List<W> StreamWords() => Words(_stoks, 0);

    (float[] Audio, bool[] Voiced) Frames(long a, long b)
    {
        long f0 = _aud0 / Fr;
        int na = _aud.Count / Fr, nv = _vf.Count;
        int i = (int)Math.Max(0, a - f0), j = (int)Math.Clamp(b - f0, 0, na);
        i = Math.Min(i, j);
        float[] audio = _aud.GetRange(i * Fr, (j - i) * Fr).ToArray();
        int vi = Math.Min(i, nv), vj = Math.Clamp(j, vi, nv);
        bool[] voiced = _vf.GetRange(vi, vj - vi).ToArray();
        return (audio, voiced);
    }

    float[] AudioRange(long a, long b)
    {
        int lo = (int)Math.Clamp(a - _aud0, 0, _aud.Count);
        int hi = (int)Math.Clamp(b - _aud0, lo, _aud.Count);
        return _aud.GetRange(lo, hi - lo).ToArray();
    }

    void Trim()
    {
        long keep = Math.Max(_open0 - Ctx, 0);
        int k = (int)Math.Max((keep - _aud0) / Fr, 0);
        k = Math.Min(k, _aud.Count / Fr);
        _aud.RemoveRange(0, k * Fr);
        _vf.RemoveRange(0, Math.Min(k, _vf.Count));
        _aud0 += (long)k * Fr;
        bool Word(AsrToken t) => t.Id < (uint)_model.Pieces.Count && _model.Pieces[(int)t.Id].StartsWith('▁');
        int pos = _stoks.FindIndex(t => (long)t.Frame * Fr >= keep);
        if (pos < 0) return;
        for (int j = pos; j >= 1; j--)
        {
            if (Word(_stoks[j]))
            {
                _stoks.RemoveRange(0, j);
                _ntok = Math.Max(0, _ntok - j);
                return;
            }
        }
    }

    List<AsrWord> Out(List<W> ws, IEnumerable<string> texts, double from)
    {
        var list = ws.Zip(texts, (w, text) => { W c = w.Clone(); c.Text = text; return c; }).ToList();
        list = Units(list);
        var sp = Spans(list, from);
        var res = new List<AsrWord>(list.Count);
        for (int i = 0; i < list.Count; i++)
            res.Add(new AsrWord { Text = ShowQuotes(list[i].Text), Start = sp[i].Start, End = sp[i].End, Join = list[i].Join });
        return res;
    }

    List<AsrWord> CapFirst(List<W> ws)
        => Out(ws, ws.Select((w, i) => i == 0 && _ended ? Cap(w.Text) : w.Text), _lastEnd);

    /// <summary>Frozen words go out once (commit); the open region and the live tail on every change.</summary>
    void Display()
    {
        double o0 = _open0 / (double)Sr;
        double after = _open.Count > 0 ? _open[^1].Te + 0.04 : o0;
        List<W> tw = StreamWords().Where(w => w.T >= after && w.T >= o0).ToList();
        double? lwTe;
        List<string> last;
        if (_open.Count > 0)
        {
            lwTe = _open[^1].Te;
            last = _open.Skip(Math.Max(0, _open.Count - 3)).Select(w => Norm(w.Text)).ToList();
        }
        else if (_lastFrozen.Count > 0)
        {
            lwTe = _lastFrozen[^1].Te;
            last = _lastFrozen.Select(x => x.W).ToList();
        }
        else
        {
            lwTe = null;
            last = new List<string>();
        }
        if (lwTe is double te0)
        {
            int k = 0, j = 0;
            while (k < tw.Count && tw[k].T < te0 + 0.8)
            {
                string nt = Norm(tw[k].Text);
                int found = -1;
                for (int i = Math.Min(j, last.Count); i < last.Count; i++)
                {
                    string w = last[i];
                    if (w == nt || (w.Length > 0 && nt.EnumerateRunes().Count() >= 2 && (w.StartsWith(nt) || nt.StartsWith(w))))
                    {
                        found = i - Math.Min(j, last.Count);
                        break;
                    }
                }
                if (found < 0) break;
                j += found + 1;
                k++;
            }
            tw.RemoveRange(0, k);
        }
        List<AsrWord> open = CapFirst(_open);
        double from = open.Count > 0 ? open[^1].End : _lastEnd;
        List<AsrWord> tail = Out(tw, tw.Select(w => w.Text), from);
        if (_open.Count == 0 && _ended)
        {
            int idx = tail.FindIndex(w => w.Text.Any(char.IsLetterOrDigit));
            if (idx >= 0)
            {
                AsrWord w = tail[idx];
                tail[idx] = new AsrWord { Text = Cap(w.Text), Start = w.Start, End = w.End, Join = w.Join };
            }
        }
        AsrWord? target = tail.Count > 0 ? tail[^1] : (open.Count > 0 ? open[^1] : null);
        if (target is not null && _unfinished && OpenEnd(target.Text))
        {
            var closed = new AsrWord { Text = Close(target.Text, false), Start = target.Start, End = target.End, Join = target.Join };
            if (tail.Count > 0) tail[^1] = closed; else open[^1] = closed;
        }
        var key = new StringBuilder();
        foreach (AsrWord w in open) { key.Append(w.Text); key.Append(' '); }
        key.Append('\0');
        foreach (AsrWord w in tail) { key.Append(w.Text); key.Append(' '); }
        string ks = key.ToString();
        if (ks != _lastShown)
        {
            _lastShown = ks;
            _ev.Add(new PartialEvent(open, tail));
        }
    }

    void Redecode(bool finalPass)
    {
        long a = Math.Max(_aud0, _open0 - _ctxLen) / Fr;
        long b = _pos / Fr;
        if (b * Fr - _open0 < Sr / 5) return;
        var (fr, v) = Frames(a, b);
        var (x, map) = Compress(fr, v, a);
        _decLen = (long)map.Count * Fr;
        if (map.Count == 0) return;
        double t0 = Now();
        List<AsrToken> tk = _model.Full(x, _lang, _beam);
        double secs = Now() - t0;
        if (!_skipStream && x.Length >= Sr)
        {
            double rtf = secs / (x.Length / (double)Sr);
            if (rtf > 0.45)
            {
                _skipStream = true;
                _stoks.Clear();
            }
        }
        _gap = (_skipStream ? 1.5 : 2.0) * secs * Sr;
        var mapped = new List<AsrToken>(tk.Count);
        foreach (AsrToken t in tk)
            mapped.Add(new AsrToken { Id = t.Id, Frame = (uint)map[(int)Math.Min(t.Frame, (uint)(map.Count - 1))], LogP = t.LogP });
        List<W> all = Words(mapped, 0);
        List<W> prev = _open;
        double o0 = _open0 / (double)Sr - 0.02;
        List<W> open = all.Where(w => w.T >= o0).ToList();
        bool wrote = open.Count > 0;
        bool Near(W w, List<W> l) => l.Any(o => Math.Abs(o.Te - w.Te) < 0.5 && Norm(o.Text) == Norm(w.Text));
        if (open.Count < prev.Count)
        {
            double t1 = open.Count > 0 ? open[0].T - 0.1 : double.PositiveInfinity;
            var keep = prev.Where(w => w.Te < t1 && (Near(w, _sure) || (open.Count == 0 && _heard >= Heard))).ToList();
            keep.AddRange(open);
            open = keep;
        }
        if (wrote)
        {
            var (_, vv) = Frames(a, b);
            _heard = vv.Count(z => z);
        }
        _sure = open.Where(w => Near(w, prev)).ToList();
        var ends = open.Where(w => IsEnd(w.Text)).Select(w => (w.Te, Norm(w.Text))).ToList();
        _prevEnds = _openEnds;
        _openEnds = ends;
        _open = open;
        _fullAt = b * Fr;
        _fullDirty = false;
        _ntok = _stoks.Count;
        Commit(false);
    }

    /// <summary>The first n open words are final; the open region restarts at sample cut.</summary>
    void Freeze(int n, long cut, long ctx)
    {
        if (n == 0) return;
        List<W> ws = _open.Take(n).Select(w => w.Clone()).ToList();
        if (_ended) ws[0].Text = Cap(ws[0].Text);
        ws = BalanceQuotes(ws);
        List<AsrWord> words = Out(ws, ws.Select(w => w.Text), _lastEnd);
        if (words.Count > 0) _lastEnd = words[^1].End;
        _ev.Add(new CommitEvent(words));
        _ended = IsEnd(_open[n - 1].Text);
        int start = Math.Max(0, n - 3);
        _lastFrozen = _open.Skip(start).Take(n - start).Select(w => (w.Te, Norm(w.Text))).ToList();
        long b = (long)Math.Round(cut / (double)Fr, MidpointRounding.AwayFromZero) * Fr;
        _open.RemoveRange(0, n);
        _open0 = b;
        _ctxLen = ctx;
        Trim();
    }

    void Commit(bool all)
    {
        List<W> ws = _open;
        if (all)
        {
            Freeze(ws.Count, _pos, 0);
            return;
        }
        long At(int j) => (long)Math.Round((ws[j].Te + ws[j + 1].T) / 2.0 * Sr, MidpointRounding.AwayFromZero);
        int found = -1;
        for (int j = ws.Count - 2; j >= 0; j--)
            if (IsEnd(ws[j].Text)) { found = j; break; }
        if (found >= 0)
        {
            int j = found;
            bool heard = _fullAt / (double)Sr - ws[j].Te >= Sure;
            if (!heard || !_prevEnds.Any(e => Math.Abs(e.Te - ws[j].Te) < 0.12 && e.W == Norm(ws[j].Text))) return;
            Freeze(j + 1, At(j), Sr);
            return;
        }
        if (_decLen > CapLen && ws.Count > 1)
        {
            int? j = LongestPause(ws);
            if (j is int jj) Freeze(jj + 1, At(jj), Ctx);
        }
    }

    static int? LongestPause(List<W> ws)
    {
        int? best = null;
        double g = 0.0;
        for (int j = 0; j + 1 < ws.Count; j++)
        {
            double d = ws[j + 1].T - ws[j].Te;
            if (d > g)
            {
                g = d;
                best = j;
            }
        }
        return best;
    }

    void EndSentence()
    {
        long p0 = _pos - _quiet * Fr;
        if (_fullDirty || _fullAt < _pos - Fr) Redecode(true);
        double o0 = _open0 / (double)Sr;
        double after = _open.Count > 0 ? _open[^1].Te + 0.04 : o0;
        double lim = p0 / (double)Sr + 0.5;
        List<W> extra = StreamWords().Where(w => w.T >= after && w.T >= o0 && w.T < lim).ToList();
        _open.AddRange(extra);
        _spoke = false;
        _unfinished = false;
        _turn0 = _pos;
        if (_open.Count == 0)
        {
            _open0 = _pos - Fr;
            _ctxLen = 0;
            Trim();
            return;
        }
        W last = _open[^1];
        if (!IsEnd(last.Text)) last.Text = TrimTrail(last.Text) + EndMark;
        Freeze(_open.Count, _pos - Fr, 0);
    }

    void CloseLast()
    {
        if (_open.Count == 0 || !OpenEnd(_open[^1].Text)) return;
        const int eouWin = 30 * Sr;
        long from = Math.Max(_aud0, Math.Max(_turn0, _pos - eouWin));
        List<float> turn = AudioRange(from, _pos).ToList();
        int pad = (int)(Pad - Math.Min(_quiet, Pad)) * Fr;
        for (int i = 0; i < pad; i++) turn.Add(0);
        float? p = _model.HasEouHead ? _model.EouProb(turn.ToArray(), _lang) : null;
        if (p is not float ep) return;
        _ev.Add(new EouEvent(_pos / (float)Sr, ep));
        _open[^1].Text = Close(_open[^1].Text, ep > 0.5);
    }

    /// <summary>One 40 ms frame (the last one of the audio may be shorter; it is zero padded).</summary>
    void Frame(float[] fr)
    {
        var f = new float[Fr];
        Array.Copy(fr, f, Math.Min(fr.Length, Fr));
        _aud.AddRange(f);
        _pos += Fr;
        if (!_skipStream)
        {
            double t0 = Now();
            List<AsrToken> neu = _stream.Accept(f);
            _stoks.AddRange(neu);
            double t1 = Now();
            _streamSecs += t1 - t0;
            _streamAud += Fr;
            if (_streamAud >= Sr && _streamSecs / (_streamAud / (double)Sr) > 0.55)
            {
                _skipStream = true;
                _stoks.Clear();
            }
        }
        const float vadOn = 0.5f, vadOff = 0.35f;
        _vbuf.AddRange(f);
        while (_vbuf.Count >= SileroVad.Chunk)
        {
            float[] chunk = _vbuf.GetRange(0, SileroVad.Chunk).ToArray();
            float p = _vad.Forward(_vst, chunk);
            _vbuf.RemoveRange(0, SileroVad.Chunk);
            _vOn = p > vadOn || (_vOn && p > vadOff);
        }
        bool voiced = _vOn;
        if (voiced)
        {
            _spoke = true;
            _eou = false;
            _unfinished = false;
        }
        else if (_spoke)
        {
            long q = _quiet + 1;
            _quiet = q;
            bool head = _model.HasEouHead;
            const int eouWin = 30 * Sr;
            if (head && q == 6)
            {
                long from = Math.Max(_aud0, Math.Max(_turn0, _pos - eouWin));
                float? p = _model.EouProb(AudioRange(from, _pos), _lang);
                if (p is float ep)
                {
                    _ev.Add(new EouEvent(_pos / (float)Sr, ep));
                    if (ep > 0.5) _eou = true;
                    else _unfinished = true;
                }
            }
            else if (head && q == 12)
            {
                bool end = _eou;
                if (!end)
                {
                    long from = Math.Max(_aud0, Math.Max(_turn0, _pos - eouWin));
                    float? p = _model.EouProb(AudioRange(from, _pos), _lang);
                    if (p is float ep)
                    {
                        _ev.Add(new EouEvent(_pos / (float)Sr, ep));
                        end = ep > 0.5;
                        _unfinished = !end;
                    }
                }
                _eou = false;
                if (end) EndSentence();
            }
            else if (q == (head ? 75 : 40))
            {
                EndSentence();
            }
            _quiet = q - 1;
        }
        _quiet = voiced ? 0 : _quiet + 1;
        _vf.Add(voiced);
        if (voiced) _fullDirty = true;
        if (_stoks.Count > _ntok) _fullDirty = true;
        bool onset = voiced && _vf.AsEnumerable().Reverse().Take(Onset).Any(v => !v);
        if (_fullDirty
            && !onset
            && _pos - _fullAt >= _gap
            && (_quiet >= Pause || _pos - _fullAt >= Refresh))
        {
            Redecode(false);
        }
        Display();
    }

    /// <summary>Silence compression before a full pass; returns the audio and the original frame of each kept frame.</summary>
    static (float[] Audio, List<long> Map) Compress(float[] fr, bool[] v, long a)
    {
        int n = fr.Length / Fr;
        bool Voiced(int i) => i < v.Length && v[i];
        int first = -1;
        for (int i = 0; i < n; i++) if (Voiced(i)) { first = i; break; }
        var keep = new List<int>();
        int p = 0;
        while (p < n)
        {
            if (Voiced(p))
            {
                keep.Add(p);
                p++;
                continue;
            }
            int j = p;
            while (j < n && !Voiced(j)) j++;
            bool lead = first < 0 || p < first;
            for (int k = p; k < j; k++)
            {
                bool ok = lead ? j - k <= 25 : (j - p <= 40 || k - p < 20 || j - k <= 20);
                if (ok || (j == n && k - p < 20)) keep.Add(k);
            }
            p = j;
        }
        var x = new float[keep.Count * Fr + TailPad];
        for (int i = 0; i < keep.Count; i++)
            Array.Copy(fr, keep[i] * Fr, x, i * Fr, Fr);
        return (x, keep.Select(k => a + k).ToList());
    }
}
