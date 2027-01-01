using System.Text;
using TinyAsr.Model;

namespace TinyAsr.Live;

/// <summary>
/// Text shown by TinyASR Live. Like the official tinyasr web demo there is one text area:
/// the committed sentences of one recording and the live partial are joined into continuous text
/// (a space between them only for word-spaced languages such as English), and each later recording
/// starts a new paragraph. At the end of a recording tinypar may replace that recording's text with
/// a paragraphed version (<see cref="LiveEventKind.Replace"/>).
/// Not thread-safe; the window uses it on the UI thread only.
/// </summary>
public sealed class TranscriptDocument
{
    sealed class Piece
    {
        public required string Text { get; init; }
        public bool CharUnits { get; init; }
    }

    sealed class Recording
    {
        public List<Piece> Pieces { get; } = new();
        public string? Replaced { get; set; }
        public string Partial { get; set; } = "";
        public bool PartialCharUnits { get; set; } = true;
        public bool IsEmpty => Pieces.Count == 0 && Replaced is null && Partial.Length == 0;
    }

    readonly List<Recording> _recordings = new();
    int _currentStart; // index of the first recording of the current (or last) recording session

    /// <summary>Last live text shown in the current recording, and whether a commit came after it.</summary>
    public string LastPartial { get; private set; } = "";
    public bool PartialCommitted { get; private set; } = true;

    Recording? Current => _recordings.Count > 0 ? _recordings[^1] : null;

    public void Clear()
    {
        _recordings.Clear();
        _currentStart = 0;
        LastPartial = "";
        PartialCommitted = true;
    }

    /// <summary>A new recording begins a new paragraph, unless the text is empty.</summary>
    public void StartRecording()
    {
        if (Current is { IsEmpty: false }) _recordings.Add(new Recording());
        else if (_recordings.Count == 0) _recordings.Add(new Recording());
        _currentStart = _recordings.Count - 1;
        if (Current is { } c) c.Partial = "";
        LastPartial = "";
        PartialCommitted = true;
    }

    public void Commit(string text, bool charUnits)
    {
        if (!text.Any(char.IsLetterOrDigit)) return; // never keep a piece that is only punctuation
        Recording r = EnsureCurrent();
        r.Pieces.Add(new Piece { Text = text.Trim(), CharUnits = charUnits });
        r.Partial = "";
        PartialCommitted = true;
    }

    public void Partial(string text, bool charUnits)
    {
        Recording r = EnsureCurrent();
        r.Partial = text;
        r.PartialCharUnits = charUnits;
        if (text.Length > 0)
        {
            LastPartial = text;
            PartialCommitted = false;
        }
    }

    /// <summary>The default model was wrong: drop what it showed in this recording only.</summary>
    public void Reset()
    {
        if (_recordings.Count > _currentStart)
            _recordings.RemoveRange(_currentStart, _recordings.Count - _currentStart);
        // Start a fresh paragraph for this recording, keeping earlier recordings' paragraphs.
        if (_recordings.Count <= _currentStart)
        {
            _recordings.Add(new Recording());
            _currentStart = _recordings.Count - 1;
        }
        LastPartial = "";
        PartialCommitted = true;
    }

    /// <summary>tinypar result for this recording's committed text.</summary>
    public void Replace(string text)
    {
        Recording r = EnsureCurrent();
        r.Replaced = text.Trim();
        r.Pieces.Clear();
    }

    /// <summary>Recording stopped: if live text was never committed, keep it as committed text.</summary>
    public void KeepUncommittedPartial()
    {
        if (!PartialCommitted && LastPartial.Any(char.IsLetterOrDigit))
        {
            Recording r = EnsureCurrent();
            r.Pieces.Add(new Piece { Text = LastPartial.Trim(), CharUnits = r.PartialCharUnits });
            PartialCommitted = true;
        }
        if (Current is { } c) c.Partial = "";
    }

    Recording EnsureCurrent()
    {
        if (_recordings.Count == 0) _recordings.Add(new Recording());
        return _recordings[^1];
    }

    public bool IsEmpty => _recordings.All(r => r.IsEmpty);

    /// <summary>Committed text (all recordings), without the live partial.</summary>
    public string CommittedText => Render().Committed;

    /// <summary>Live partial of the current recording, as it is appended after the committed text.</summary>
    public string PartialText => Render().Partial;

    /// <summary>Everything shown, committed text followed by the live partial.</summary>
    public string FullText
    {
        get
        {
            var (c, p) = Render();
            return c + p;
        }
    }

    (string Committed, string Partial) Render()
    {
        var sb = new StringBuilder();
        string partialOut = "";
        bool first = true;
        foreach (Recording r in _recordings)
        {
            if (r.IsEmpty) continue;
            if (!first) sb.Append("\n\n");
            first = false;
            string committed = r.Replaced ?? "";
            bool lastCharUnits = true;
            if (r.Replaced is null)
            {
                var cb = new StringBuilder();
                foreach (Piece p in r.Pieces)
                {
                    AppendJoined(cb, p.Text, p.CharUnits);
                    lastCharUnits = p.CharUnits;
                }
                committed = cb.ToString();
            }
            else if (r.Pieces.Count > 0)
            {
                // Text kept after the tinypar replacement (an uncommitted partial).
                var cb = new StringBuilder(committed);
                foreach (Piece p in r.Pieces)
                {
                    AppendJoined(cb, p.Text, p.CharUnits);
                    lastCharUnits = p.CharUnits;
                }
                committed = cb.ToString();
            }
            sb.Append(committed);
            if (r.Partial.Length > 0)
            {
                var pb = new StringBuilder(committed);
                int before = pb.Length;
                AppendJoined(pb, r.Partial, r.PartialCharUnits || (r.Replaced is not null && lastCharUnits && r.PartialCharUnits));
                partialOut = pb.ToString()[before..];
            }
        }
        return (sb.ToString(), partialOut);
    }

    static void AppendJoined(StringBuilder sb, string text, bool charUnits)
    {
        text = text.Trim();
        if (text.Length == 0) return;
        if (sb.Length > 0)
        {
            char prev = sb[^1];
            char next = text[0];
            bool prevCjk = IsCjk(prev);
            bool nextCjk = IsCjk(next);
            bool noSpace = char.IsWhiteSpace(prev) || prev == '\n' || char.IsWhiteSpace(next)
                || IsClosingPunctuation(next)
                || (charUnits && (prevCjk || nextCjk))
                || (prevCjk && nextCjk);
            if (!noSpace) sb.Append(' ');
        }
        sb.Append(text);
    }

    static bool IsClosingPunctuation(char c) => c is '.' or ',' or '!' or '?' or ';' or ':' or ')' or ']'
        or '\u3002' or '\uff0c' or '\uff01' or '\uff1f' or '\u3001' or '\uff1b' or '\uff1a' or '\u300d' or '\u300f' or '\u201d' or '\u2019';

    static bool IsCjk(char c) =>
        (c >= '\u2E80' && c <= '\u9FFF') || (c >= '\uF900' && c <= '\uFAFF') || (c >= '\uFF00' && c <= '\uFFEF')
        || (c >= '\u3040' && c <= '\u30FF') || (c >= '\uAC00' && c <= '\uD7AF');

    /// <summary>Character-based languages still separate Latin words and numbers at model word boundaries.</summary>
    internal static bool NeedsCharUnitSpace(char prev, char next)
        => !IsCjk(prev) && !IsCjk(next) && !char.IsWhiteSpace(prev) && !char.IsWhiteSpace(next)
           && !IsClosingPunctuation(next) && prev is not ('(' or '[' or '“');

    /// <summary>Renders tinypar output words, keeping spaces in word-spaced languages and the line breaks tinypar inserted.</summary>
    public static string RenderWords(IEnumerable<AsrWord> words, bool charUnits)
    {
        var sb = new StringBuilder();
        bool atLineStart = true;
        foreach (AsrWord w in words)
        {
            if (w.Text is "\n" or "\n\n")
            {
                while (sb.Length > 0 && sb[^1] == ' ') sb.Length--;
                sb.Append(w.Text);
                atLineStart = true;
                continue;
            }
            if (w.Text.Length == 0) continue;
            if (!atLineStart && sb.Length > 0 && !w.Join)
            {
                if (!charUnits) sb.Append(' ');
                else if (NeedsCharUnitSpace(sb[^1], w.Text[0])) sb.Append(' ');
            }
            sb.Append(w.Text);
            atLineStart = false;
        }
        return sb.ToString().Trim();
    }
}
