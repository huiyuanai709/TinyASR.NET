using System.Text;
using TinyAsr.Model;

namespace TinyAsr.Par;

/// <summary>Streaming / sliding-window paragrapher (tinyasr ParaState).</summary>
public sealed class ParaState
{
    readonly List<string> _histSents = new();
    int _paraSents, _paraChars, _totalChars;
    bool _prevEnded = true;

    public List<AsrWord> FormatPiece(TinyPar para, List<AsrWord> ws, IReadOnlyList<string> lookaheadSents, string langCode)
    {
        var sentPieces = TinyPar.SplitIntoSentences(ws);
        if (sentPieces.Count == 0) return new List<AsrWord>();
        var sentTexts = sentPieces.Select(TinyPar.JoinWords).ToList();
        float tauPp = MathF.Max(para.TauPp, TinyPar.BalancedTauPp);
        var output = new List<AsrWord>();

        for (int si = 0; si < sentPieces.Count; si++)
        {
            var sp = sentPieces[si];
            string sentText = sentTexts[si];
            if (sentText.Length == 0) { output.AddRange(sp); continue; }
            bool endsHere = sp.Count > 0 && TinyPar.IsSentEnd(sp[^1].Text);
            float start = sp[0].Start;
            int sentChars = sentText.EnumerateRunes().Count();
            _totalChars += sentChars;

            if (_histSents.Count == 0)
            {
                _histSents.Add(sentText);
                _paraSents = 1; _paraChars = sentChars; _prevEnded = endsHere;
                output.AddRange(sp);
                continue;
            }

            if (!_prevEnded || TinyPar.StartsLowercase(sentText))
            {
                if (!sp[0].Join && _histSents[^1].Length > 0) _histSents[^1] += " ";
                _histSents[^1] += sentText;
                _paraChars += sentChars;
                _prevEnded = endsHere;
                output.AddRange(sp);
                continue;
            }

            while (_histSents.Count >= 44) _histSents.RemoveAt(0);
            int curIdx = _histSents.Count;
            _histSents.Add(sentText);
            _prevEnded = endsHere;

            if (_totalChars < TinyPar.MinParaChars)
            {
                _paraSents++; _paraChars += sentChars;
                output.AddRange(sp);
                continue;
            }

            var sRefs = new List<string>(_histSents);
            for (int k = si + 1; k < sentTexts.Count && sRefs.Count < TinyPar.MaxPos; k++)
                if (sentTexts[k].Length > 0) sRefs.Add(sentTexts[k]);
            foreach (string la in lookaheadSents)
                if (la.Length > 0 && sRefs.Count < TinyPar.MaxPos) sRefs.Add(la);
            var pauses = Enumerable.Repeat<float?>(null, sRefs.Count).ToList();
            var probs = para.PredictProbs(sRefs, pauses, langCode);
            float p1 = probs[curIdx][1], p2 = probs[curIdx][2];
            byte brk = 0;
            if (p1 >= para.TauNl && p1 >= p2) brk = 1;
            else if (p2 >= tauPp) brk = 2;
            if (brk == 2 && (_paraSents < TinyPar.MinBlockSents || _paraChars < TinyPar.MinBlockChars)) brk = 0;
            if (brk == 0 && _paraSents >= 8 && p2 >= 0.22f) brk = 2;

            if (brk == 0)
            {
                _paraSents++; _paraChars += sentChars;
                output.AddRange(sp);
            }
            else
            {
                _paraSents = 1; _paraChars = sentChars;
                output.Add(new AsrWord { Text = brk == 2 ? "\n\n" : "\n", Start = start, End = start, Join = true });
                for (int wi = 0; wi < sp.Count; wi++)
                {
                    AsrWord w = sp[wi];
                    if (wi == 0) output.Add(new AsrWord { Text = w.Text, Start = w.Start, End = w.End, Join = true });
                    else output.Add(w);
                }
            }
        }
        return output;
    }

    public bool ReadsLookahead(IReadOnlyList<AsrWord> ws)
    {
        bool first = _histSents.Count == 0, prevEnded = _prevEnded;
        int total = _totalChars;
        foreach (var sp in TinyPar.SplitIntoSentences(ws.ToList()))
        {
            string text = TinyPar.JoinWords(sp);
            if (text.Length == 0) continue;
            bool endsHere = sp.Count > 0 && TinyPar.IsSentEnd(sp[^1].Text);
            total += text.EnumerateRunes().Count();
            bool merged = !first && (!prevEnded || TinyPar.StartsLowercase(text));
            first = false; prevEnded = endsHere;
            if (merged || total < TinyPar.MinParaChars) continue;
            return true;
        }
        return false;
    }

    public static List<string> SplitTexts(IReadOnlyList<AsrWord> ws)
        => TinyPar.SplitIntoSentences(ws.ToList()).Select(TinyPar.JoinWords).Where(s => s.Length > 0).ToList();
}

public sealed partial class TinyPar
{
    /// <summary>Format a full session's committed pieces with bidirectional sentence context.</summary>
    public List<AsrWord> FormatAll(IEnumerable<IEnumerable<AsrWord>> pieces, string langCode)
    {
        var allWords = pieces.SelectMany(p => p).ToList();
        var nonEmpty = SplitIntoSentences(allWords);
        int n = nonEmpty.Count;
        if (n == 0) return new List<AsrWord>();
        if (n == 1) return nonEmpty[0];
        var sents = nonEmpty.Select(JoinWords).ToList();
        int totalChars = sents.Sum(s => s.EnumerateRunes().Count());
        if (totalChars < MinParaChars) return nonEmpty.SelectMany(x => x).ToList();

        var pauses = Enumerable.Repeat<float?>(null, n).ToList();
        var allProbs = Enumerable.Range(0, n).Select(_ => new[] { 1f, 0f, 0f }).ToList();
        int start = 0;
        while (start < n)
        {
            int end = Math.Min(start + 60, n);
            var sRefs = sents.GetRange(start, end - start);
            var pr = PredictProbs(sRefs, pauses.GetRange(start, end - start), langCode);
            int writeFrom = start == 0 ? 1 : Math.Min(4, pr.Count);
            for (int k = writeFrom; k < pr.Count; k++) allProbs[start + k] = pr[k];
            if (end >= n) break;
            start += 56;
        }

        float tauPp = MathF.Max(_tauPp, BalancedTauPp);
        byte[] preds = new byte[n];
        for (int i = 1; i < n; i++)
        {
            float p1 = allProbs[i][1], p2 = allProbs[i][2];
            if (p1 >= _tauNl && p1 >= p2) preds[i] = 1;
            else if (p2 >= tauPp) preds[i] = 2;
        }
        int lastBrk = 0;
        for (int i = 1; i < n; i++)
        {
            if (preds[i] == 2)
            {
                int paraChars = sents.Skip(lastBrk).Take(i - lastBrk).Sum(s => s.EnumerateRunes().Count());
                if (i - lastBrk < MinBlockSents || paraChars < MinBlockChars) preds[i] = 0;
                else lastBrk = i;
            }
            else if (preds[i] == 1) lastBrk = i;
        }
        lastBrk = 0;
        int i2 = 1;
        while (i2 < n)
        {
            if (preds[i2] != 0) { lastBrk = i2; i2++; continue; }
            if (i2 - lastBrk >= 8)
            {
                int lo = lastBrk + 3, hi = Math.Min(i2, n - 1), bestJ = lo;
                for (int j = lo; j <= hi; j++)
                    if (allProbs[j][2] > allProbs[bestJ][2]) bestJ = j;
                if (allProbs[bestJ][2] >= 0.22f)
                {
                    preds[bestJ] = 2; lastBrk = bestJ; i2 = bestJ + 1; continue;
                }
            }
            i2++;
        }

        var output = new List<AsrWord>();
        for (int idx = 0; idx < nonEmpty.Count; idx++)
        {
            var ws = nonEmpty[idx];
            if (idx > 0 && preds[idx] != 0)
            {
                float st = ws[0].Start;
                output.Add(new AsrWord { Text = preds[idx] == 2 ? "\n\n" : "\n", Start = st, End = st, Join = true });
                for (int wi = 0; wi < ws.Count; wi++)
                {
                    AsrWord w = ws[wi];
                    if (wi == 0) output.Add(new AsrWord { Text = w.Text, Start = w.Start, End = w.End, Join = true });
                    else output.Add(w);
                }
            }
            else output.AddRange(ws);
        }
        return output;
    }

    internal static List<List<AsrWord>> SplitIntoSentences(List<AsrWord> ws)
    {
        var words = ws.Where(w => w.Text is not "\n" and not "\n\n").ToList();
        var output = new List<List<AsrWord>>();
        var cur = new List<AsrWord>();
        for (int i = 0; i < words.Count; i++)
        {
            bool ends = IsSentEnd(words[i].Text);
            bool nextLower = i + 1 < words.Count && StartsLowercase(words[i + 1].Text);
            cur.Add(words[i]);
            if (ends && !nextLower) { output.Add(cur); cur = new List<AsrWord>(); }
        }
        if (cur.Count > 0) output.Add(cur);
        return output;
    }

    internal static bool StartsLowercase(string s)
    {
        foreach (var r in s.EnumerateRunes())
        {
            if (Rune.IsLetter(r)) return Rune.IsLower(r);
        }
        return false;
    }

    internal static bool IsSentEnd(string s)
    {
        char[] trim = ['"', '\'', (char)0x00BB, (char)0x201D, ')', ']'];
        string t = s.TrimEnd(trim);
        if (t.EndsWith("...", StringComparison.Ordinal) || t.EndsWith('\u2026')) return false;
        if (t.Length == 0) return false;
        int last = t.EnumerateRunes().Last().Value;
        return last is '.' or '!' or '?' or '\u3002' or '\uFF1F' or '\uFF01' or '\u061F'
            or '\u0964' or '\u0965' or '\u17D4' or '\u17D5' or '\u104B' or '\u1362' or '\u0589' or '\u06D4' or '\u0F0D';
    }

    internal static string JoinWords(IReadOnlyList<AsrWord> ws)
    {
        var sb = new StringBuilder();
        for (int i = 0; i < ws.Count; i++)
        {
            AsrWord w = ws[i];
            if (w.Text is "\n" or "\n\n") continue;
            if (i > 0 && !w.Join && sb.Length > 0) sb.Append(' ');
            sb.Append(w.Text);
        }
        return sb.ToString();
    }
}
