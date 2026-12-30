namespace TinyAsr.Context;

public sealed partial class ContextGraph
{
    public static ContextGraph? FromSources(
        IReadOnlyList<string> pieces,
        uint[] allowedIds,
        IEnumerable<(string Text, float Weight)> sources,
        float score = DefaultScore)
    {
        var phrases = ExtractPhrases(pieces, allowedIds, sources, MaxPhrases);
        if (phrases.Count == 0) return null;
        return FromPhrases(pieces, allowedIds, phrases, score);
    }

    public static List<string> ExtractPhrases(
        IReadOnlyList<string> pieces,
        uint[] allowedIds,
        IEnumerable<(string Text, float Weight)> sources,
        int maxPhrases)
    {
        if (maxPhrases <= 0 || pieces.Count == 0) return [];
        var bpe = new BpeEncoder(pieces, allowedIds);
        var best = new List<(string Key, string Display, float Score)>();

        void AddCand(string key, string display, float sc)
        {
            int i = best.FindIndex(e => e.Key == key);
            if (i >= 0)
            {
                if (sc > best[i].Score) best[i] = (key, display, sc);
            }
            else best.Add((key, display, sc));
        }

        foreach ((string text, float srcWeight) in sources)
        {
            if (text.Length == 0 || srcWeight <= 0) continue;
            bool isTitle = srcWeight >= 1.8f;
            bool prevSentEnd = true;
            (string Word, int N)? prevTitle = null;

            foreach (string raw in text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
            {
                bool endsSent = raw.EndsWith('.') || raw.EndsWith('!') || raw.EndsWith('?')
                    || raw.EndsWith((char)0x2026) || raw.Contains('\n');
                string cleaned = CleanToken(raw);
                int charLen = cleaned.EnumerateRunes().Count();
                if (charLen < 3 || charLen > 32 || !IsPronounceable(cleaned))
                {
                    prevSentEnd = endsSent;
                    prevTitle = null;
                    continue;
                }

                string lower = cleaned.ToLowerInvariant();
                uint[]? lowerIds = bpe.EncodeWord(lower);
                if (lowerIds is null)
                {
                    prevSentEnd = endsSent;
                    prevTitle = null;
                    continue;
                }

                (bool isMidCap, bool isCamel, bool isAcronym) = OrthoFlags(cleaned, !prevSentEnd);
                int nPieces = lowerIds.Length;
                bool keep = nPieces <= 1
                    ? isTitle && (isCamel || isAcronym) && charLen >= 3
                    : nPieces <= 8;

                if (keep)
                {
                    float avgRank = lowerIds.Sum(id => (float)id) / (nPieces * (float)pieces.Count);
                    float ortho = (isCamel ? 1.5f : 0f) + (isMidCap ? 1f : 0f) + (isAcronym ? 1.2f : 0f);
                    float sc = srcWeight * (nPieces + avgRank + ortho);
                    AddCand(lower, cleaned, sc);
                }

                if (isTitle && nPieces <= 6)
                {
                    if (prevTitle is { } prev && prev.N + nPieces >= 3 && prev.N + nPieces <= 9)
                    {
                        string bigram = prev.Word + " " + cleaned;
                        AddCand(bigram.ToLowerInvariant(), bigram, srcWeight * (prev.N + nPieces + 1.5f));
                    }
                    prevTitle = (cleaned, nPieces);
                }
                else prevTitle = null;

                prevSentEnd = endsSent;
            }
        }

        best.Sort((a, b) => b.Score.CompareTo(a.Score));
        if (best.Count > maxPhrases) best.RemoveRange(maxPhrases, best.Count - maxPhrases);
        return best.Select(e => e.Display).ToList();
    }

    static string CleanToken(string raw)
    {
        char[] lead = ['@', '#', '(', '[', '{', '"', '\'', (char)0x00AB, (char)0x201C, (char)0x2014, (char)0x2013, '-'];
        int start = 0;
        while (start < raw.Length && lead.Contains(raw[start])) start++;
        int end = raw.Length;
        while (end > start && !char.IsLetterOrDigit(raw[end - 1])) end--;
        return raw[start..end];
    }

    static bool IsPronounceable(string s)
    {
        int letters = 0, digits = 0;
        foreach (char c in s)
        {
            if (c is '_' or '/' or '=' or '\\') return false;
            if (char.IsLetter(c)) letters++;
            else if (char.IsDigit(c)) digits++;
            else if (c is not ('-' or '\'' or (char)0x2019)) return false;
        }
        return letters >= 2 && digits <= 2;
    }

    static (bool MidCap, bool Camel, bool Acronym) OrthoFlags(string s, bool midSentence)
    {
        if (s.Length == 0) return (false, false, false);
        char first = s[0];
        bool firstUpper = char.IsUpper(first);
        bool hasLower = char.IsLower(first);
        bool hasInternalUpper = false;
        bool allUpper = firstUpper;
        int letterCount = char.IsLetter(first) ? 1 : 0;
        for (int i = 1; i < s.Length; i++)
        {
            char c = s[i];
            if (!char.IsLetter(c)) continue;
            letterCount++;
            if (char.IsUpper(c))
            {
                if (hasLower) hasInternalUpper = true;
            }
            else
            {
                allUpper = false;
                if (char.IsLower(c)) hasLower = true;
            }
        }
        bool isAcronym = allUpper && letterCount is >= 3 and <= 6;
        bool isCamel = hasInternalUpper || (firstUpper && hasLower && s.Skip(1).Any(char.IsUpper));
        bool isMidCap = midSentence && firstUpper && hasLower;
        return (isMidCap, isCamel, isAcronym);
    }
}
