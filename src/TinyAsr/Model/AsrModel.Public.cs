using System.Text;
using TinyAsr.Audio;
using TinyAsr.Context;
using TinyAsr.Live;
using TinyAsr.Par;

namespace TinyAsr.Model;

public readonly struct AsrToken
{
    public uint Id { get; init; }
    public uint Frame { get; init; }
    public float LogP { get; init; }
}

public sealed class LangInfo
{
    public required string Code { get; init; }
    public string Own { get; init; } = "";
    public string Units { get; init; } = "word";
    /// <summary>The full stop a sentence gets when the model wrote none ("lang.K.full_stop").</summary>
    public char FullStop { get; init; } = '.';
    /// <summary>What the model's « » are shown as ("lang.K.quotes"); null: as written.</summary>
    public string? Quotes { get; init; }
    /// <summary>Marks that end a sentence besides . ? ! … ។ ؟ ("lang.K.ends", Chinese 。？！).</summary>
    public string Ends { get; init; } = "";
    /// <summary>Trailing marks dropped before an added full stop besides , ; : — – - ، ؛ ("lang.K.trim", Chinese ，、；：).</summary>
    public string Trim { get; init; } = "";
}

public sealed partial class AsrModel
{
    public IReadOnlyList<string> Pieces { get; private init; } = [];
    public IReadOnlyList<LangInfo> Languages { get; private init; } = [];

    public static AsrModel Load(string path) => FromArchive(Tzf.TzfArchive.Load(path));

    /// <summary>Loads a gzip-compressed TZF model from memory.</summary>
    public static AsrModel LoadGzip(ReadOnlySpan<byte> gzipBytes) => FromArchive(Tzf.TzfArchive.LoadGzip(gzipBytes));

    /// <summary>Loads a gzip-compressed or already-decompressed TZF model from memory (uncompressed bytes are not copied).</summary>
    public static AsrModel LoadGzip(byte[] gzipBytes) => FromArchive(Tzf.TzfArchive.LoadGzip(gzipBytes));

    /// <summary>Loads raw or gzip TZF model bytes.</summary>
    public static AsrModel LoadBytes(ReadOnlySpan<byte> data) => FromArchive(Tzf.TzfArchive.LoadBytes(data));

    /// <summary>Loads raw or gzip TZF model bytes (uncompressed bytes are not copied).</summary>
    public static AsrModel LoadBytes(byte[] data) => FromArchive(Tzf.TzfArchive.LoadBytes(data));

    public int ResolveLang(string lang)
    {
        if (string.IsNullOrWhiteSpace(lang)) return 0;
        for (int i = 0; i < Languages.Count; i++)
            if (string.Equals(Languages[i].Code, lang, StringComparison.OrdinalIgnoreCase)) return i;
        string b = lang.Split('-', '_')[0];
        for (int i = 0; i < Languages.Count; i++)
            if (Languages[i].Code.StartsWith(b, StringComparison.OrdinalIgnoreCase)) return i;
        throw new ArgumentException($"language '{lang}' not in model");
    }

    public string Transcribe(string wavPath, string lang = "", int beam = DefaultBeam, ContextGraph? ctx = null)
        => Transcribe(WavReader.ReadMono16k(wavPath), lang, beam, ctx);

    public ContextGraph? BuildContextPhrases(string lang, IEnumerable<string> phrases, float score = ContextGraph.DefaultScore)
    {
        int li = ResolveLang(lang);
        return ContextGraph.FromPhrases(Pieces, _joinerOut[li].Ids, phrases, score);
    }

    public ContextGraph? BuildContextFromSources(string lang, IEnumerable<(string Text, float Weight)> sources, float score = ContextGraph.DefaultScore)
    {
        int li = ResolveLang(lang);
        return ContextGraph.FromSources(Pieces, _joinerOut[li].Ids, sources, score);
    }

    public static TinyPar? TryLoadParagraphModel(string path)
    {
        try { return TinyPar.Load(path); }
        catch { return null; }
    }

    /// <summary>Loads a gzip tinypar model from memory; returns null on failure.</summary>
    public static TinyPar? TryLoadParagraphModelBytes(ReadOnlySpan<byte> gzipBytes)
    {
        try { return TinyPar.LoadGzip(gzipBytes); }
        catch { return null; }
    }

    /// <summary>Loads a gzip or already-decompressed tinypar model from memory; returns null on failure.</summary>
    public static TinyPar? TryLoadParagraphModelBytes(byte[] gzipBytes)
    {
        try { return TinyPar.LoadGzip(gzipBytes); }
        catch { return null; }
    }

    public string FormatParagraphs(TinyPar para, IEnumerable<IEnumerable<AsrWord>> pieces, string lang)
        => TranscriptDocument.RenderWords(para.FormatAll(pieces, lang), Languages[ResolveLang(lang)].Units == "char");

    public string Transcribe(float[] audio, string lang = "", int beam = DefaultBeam, ContextGraph? ctx = null)
    {
        int li = ResolveLang(lang);
        return TokensToText(Full(audio, li, beam, ctx), li);
    }

    /// <summary>tinyasr v5.6 end-of-utterance token id (piece string is often ASCII '"').</summary>
    public const uint EouTokenId = 12;

    public string TokensToText(List<AsrToken> toks, int lang)
    {
        var sb = new StringBuilder();
        bool first = true;
        bool pendingCharBoundary = false;
        string units = Languages[lang].Units;
        foreach (AsrToken tok in toks)
        {
            if (tok.Id == 0 || tok.Id == EouTokenId || tok.Id >= (uint)Pieces.Count) continue;
            string piece = Pieces[(int)tok.Id];
            if (piece.Length >= 2 && piece[0] == '<' && piece[^1] == '>') continue;
            ReadOnlySpan<char> text = piece.AsSpan();
            if (piece.Length > 0 && piece[0] == '▁')
            {
                if (!first && units != "char") sb.Append(' ');
                if (units == "char") pendingCharBoundary = true;
                text = text[1..];
            }
            // A standalone boundary marker applies to the next non-empty piece.
            if (pendingCharBoundary && text.Length > 0)
            {
                if (sb.Length > 0 && TranscriptDocument.NeedsCharUnitSpace(sb[^1], text[0])) sb.Append(' ');
                pendingCharBoundary = false;
            }
            sb.Append(text);
            first = false;
        }
        return sb.ToString().Trim();
    }
}
