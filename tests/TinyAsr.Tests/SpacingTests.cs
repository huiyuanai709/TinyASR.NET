using System.Reflection;
using System.Runtime.CompilerServices;
using TinyAsr.Audio;
using TinyAsr.Live;
using TinyAsr.Model;
using TinyAsr.Par;

namespace TinyAsr.Tests;

public class SpacingTests
{
    const string English = "Ask not what your country can do for you. Ask what you can do for your country.";
    const BindingFlags PrivateInstance = BindingFlags.Instance | BindingFlags.NonPublic;

    static string Root()
    {
        string? dir = AppContext.BaseDirectory;
        for (int i = 0; i < 10 && dir is not null; i++, dir = Path.GetDirectoryName(dir))
            if (Directory.Exists(Path.Combine(dir, "testdata")) && File.Exists(Path.Combine(dir, "models", "tinylid.bin.gz")))
                return dir;
        throw new DirectoryNotFoundException("TinyASR repository root not found");
    }

    static AsrModel FakeModel(string units, params string[] pieces)
    {
        var model = (AsrModel)RuntimeHelpers.GetUninitializedObject(typeof(AsrModel));
        var all = new List<string>(new string[13].Select((_, i) => $"<special{i}>"));
        all.AddRange(pieces);
        typeof(AsrModel).GetField("<Pieces>k__BackingField", PrivateInstance)!.SetValue(model, all);
        typeof(AsrModel).GetField("<Languages>k__BackingField", PrivateInstance)!.SetValue(model,
            new List<LangInfo> { new() { Code = units == "char" ? "zh-Hans" : "en", Units = units } });
        return model;
    }

    static string Decode(string units, params string[] pieces)
    {
        AsrModel m = FakeModel(units, pieces);
        return m.TokensToText(pieces.Select((_, i) => new AsrToken { Id = (uint)(i + 13) }).ToList(), 0);
    }

    [Theory]
    [InlineData("char")]
    [InlineData("word")]
    public void Tokens_Separate_English_Words_But_Keep_Subwords_Together(string units)
    {
        Assert.Equal("hello world.", Decode(units, "▁hel", "lo", "▁world", "."));
        Assert.Equal("hello world", Decode(units, "▁", "hello", "▁", "world", "▁"));
        Assert.Equal("In 2026 we released 2 versions.", Decode(units, "▁In", "▁2026", "▁we", "▁released", "▁2", "▁versions", "."));
    }

    [Fact]
    public void Character_Tokens_Keep_Cjk_Together_And_Separate_Embedded_English()
    {
        Assert.Equal("不要问你的国家，而要问自己。", Decode("char", "▁不要", "问", "▁你的", "国家", "，", "▁而要", "问自己", "。"));
        Assert.Equal("用Claude Code写代码。", Decode("char", "▁用", "▁Claude", "▁Code", "▁写", "代码", "。"));
        Assert.Equal("用Claude Code写代码", Decode("char", "▁用", "Claude", "▁", "Code", "写代码"));
        Assert.Equal("Hello, world!", Decode("char", "▁Hello", "▁,", "▁world", "▁!"));
        Assert.Equal("Hello world!", Decode("char", "▁Hello", "▁world", "▁!"));
        Assert.Equal("国が", Decode("char", "▁国", "▁が"));
    }

    static List<LiveEvent> Collect(string units, params AsrEvent[] events)
    {
        var live = new LiveTranscriber();
        typeof(LiveTranscriber).GetField("_model", PrivateInstance)!.SetValue(live, FakeModel(units));
        typeof(LiveTranscriber).GetField("_lang", PrivateInstance)!.SetValue(live, units == "char" ? "zh-Hans" : "en");
        var output = new List<LiveEvent>();
        typeof(LiveTranscriber).GetMethod("Collect", PrivateInstance)!.Invoke(live, [events.ToList(), output]);
        return output;
    }

    static AsrWord W(string text, bool join = false) => new() { Text = text, Join = join };

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Live_Events_And_Document_Preserve_English_Spaces(bool charUnits)
    {
        var events = Collect(charUnits ? "char" : "word",
            new PartialEvent([W("Ask"), W("not")], [W("what"), W("your"), W("count"), W("ry.", true)]),
            new CommitEvent([W("Ask"), W("not"), W("what"), W("your"), W("country"), W("can"), W("do"), W("for"), W("you.")]),
            new PartialEvent([], [W("Ask"), W("what"), W("you"), W("can"), W("do"), W("for"), W("your"), W("country.")]),
            new CommitEvent([W("Ask"), W("what"), W("you"), W("can"), W("do"), W("for"), W("your"), W("country.")]));

        Assert.Equal("Ask not what your country.", events[0].Text);
        Assert.All(events, e => Assert.Equal(charUnits, e.CharUnits));

        var doc = new TranscriptDocument();
        doc.StartRecording();
        foreach (var e in events)
        {
            Apply(doc, e);
            if (e.Kind == LiveEventKind.Partial && doc.CommittedText.Length > 0)
                Assert.Equal(English, doc.FullText);
            Assert.Equal(doc.FullText, doc.CommittedText + doc.PartialText);
        }
        Assert.Equal("Ask what you can do for your country.", events[2].Text);
        Assert.Equal(English, doc.FullText);

        doc.Replace("Ask not what your country can do for you.\n\nAsk what you can do for your country.");
        Assert.Equal("Ask not what your country can do for you.\n\nAsk what you can do for your country.", doc.FullText);
        doc.Partial("Thank you.", charUnits);
        Assert.EndsWith("your country. Thank you.", doc.FullText);
    }

    [Fact]
    public void Live_And_Document_Handle_Chinese_And_Mixed_Text()
    {
        var events = Collect("char",
            new CommitEvent([W("不"), W("要", true), W("问", true), W("国家", true), W("。", true)]),
            new PartialEvent([W("用"), W("Claude")], [W("Code"), W("写代码")]),
            new CommitEvent([W("用"), W("Claude"), W("Code"), W("写代码。")]));
        Assert.Equal("不要问国家。", events[0].Text);
        Assert.Equal("用Claude Code写代码", events[1].Text);
        Assert.Equal("用Claude Code写代码。", events[2].Text);

        var doc = new TranscriptDocument();
        doc.StartRecording();
        Apply(doc, events[0]);
        Apply(doc, events[1]);
        Assert.Equal("不要问国家。用Claude Code写代码", doc.FullText);
        Apply(doc, events[2]);
        Assert.Equal("不要问国家。用Claude Code写代码。", doc.FullText);
        doc.Commit("Hello world.", true);
        doc.Partial("Next sentence", true);
        Assert.EndsWith("Hello world. Next sentence", doc.FullText);
        doc.Partial("", true);
        doc.Replace("不要问国家。\n\n用Claude Code写代码。");
        Assert.Equal("不要问国家。\n\n用Claude Code写代码。", doc.FullText);
    }

    [Theory]
    [InlineData("char", "zh-Hans")]
    [InlineData("word", "en")]
    public void FormatParagraphs_Preserves_Spaces_And_Paragraph_Breaks(string units, string lang)
    {
        TinyPar para = TinyPar.Load(Path.Combine(Root(), "models", "tinypar.tpar.gz"));
        AsrModel model = FakeModel(units);
        List<AsrWord> words = English.Split(' ').Select(w => W(w)).ToList();
        Assert.Equal(English, model.FormatParagraphs(para, [words], lang));

        var chinese = new List<AsrWord> { W("用"), W("Claude", true), W("Code"), W("写", true), W("代码。", true) };
        if (units == "char")
            Assert.Equal("用Claude Code写代码。", model.FormatParagraphs(para, [chinese], lang));

        var pieces = Enumerable.Range(0, 12).Select(_ => (IEnumerable<AsrWord>)words).ToList();
        string formatted = model.FormatParagraphs(para, pieces, lang);
        Assert.Contains("\n", formatted);
        Assert.Equal(string.Join(" ", Enumerable.Repeat(English, 12)),
            string.Join(" ", formatted.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)));
        Assert.All(formatted.Split('\n'), line => Assert.Equal(line.Trim(), line));
    }

    [Fact]
    public void Models_Decode_English_With_Spaces_And_Cjk_Without_Them()
    {
        string root = Root();
        float[] en = WavReader.ReadMono16k(Path.Combine(root, "testdata", "en16.wav"));

        AsrModel english = AsrModel.Load(Path.Combine(root, "models", "en-es-it-pt.tzf.gz"));
        Assert.All(english.Languages, l => Assert.Equal("word", l.Units));
        Assert.Contains("▁not", english.Pieces);
        Assert.Equal(English, english.Transcribe(en, "en", beam: 4));

        AsrModel chinese = AsrModel.Load(Path.Combine(root, "models", "zh.tzf.gz"));
        Assert.All(chinese.Languages, l => Assert.Equal("char", l.Units));
        Assert.Equal(English, chinese.Transcribe(en, "zh-Hans", beam: 4));
        Assert.Equal("不要问你的国家能为你做什么，而要问你能为你的国家做什么。",
            chinese.Transcribe(Path.Combine(root, "testdata", "zh16.wav"), "zh-Hans", beam: 4));
    }

    [Fact]
    public void Live_English_Streaming_And_File_Keep_Spaces()
    {
        string root = Root();
        float[] audio = WavReader.ReadMono16k(Path.Combine(root, "testdata", "en16.wav"));
        float[] padded = [.. audio, .. new float[16000]];

        var live = new LiveTranscriber(4);
        var doc = new TranscriptDocument();
        doc.StartRecording();
        var all = new List<LiveEvent>();
        void Handle(List<LiveEvent> events)
        {
            foreach (var e in events)
            {
                all.Add(e);
                Apply(doc, e);
                if (e.Kind is LiveEventKind.Partial or LiveEventKind.Commit && e.Text.Length > 0)
                {
                    Assert.DoesNotContain(e.Text.Split(' '), word =>
                        word.Contains("Asknot", StringComparison.OrdinalIgnoreCase)
                        || word.Contains("Askthem", StringComparison.OrdinalIgnoreCase)
                        || word.Contains("yourcountry", StringComparison.OrdinalIgnoreCase)
                        || word.Contains(".Ask", StringComparison.Ordinal));
                    if (e.Text.StartsWith("Ask", StringComparison.Ordinal) && e.Text.Length > 3)
                        Assert.True(char.IsWhiteSpace(e.Text[3]) || char.IsPunctuation(e.Text[3]), $"Missing space in: {e.Text}");
                }
            }
        }

        for (int i = 0; i < padded.Length; i += 3200)
            Handle(live.Push(padded.AsSpan(i, Math.Min(3200, padded.Length - i))));
        Handle(live.Finish());

        Assert.Contains(all, e => e.Kind == LiveEventKind.Commit);
        Assert.Contains(all, e => e.Kind == LiveEventKind.Partial && e.CharUnits && e.Text.Contains(' '));
        Assert.Equal(English, doc.FullText);

        var fileDoc = new TranscriptDocument();
        fileDoc.StartRecording();
        foreach (var e in new LiveTranscriber(4).TranscribeFile(audio)) Apply(fileDoc, e);
        Assert.Equal(English, fileDoc.FullText);
    }

    static void Apply(TranscriptDocument doc, LiveEvent e)
    {
        switch (e.Kind)
        {
            case LiveEventKind.Partial: doc.Partial(e.Text, e.CharUnits); break;
            case LiveEventKind.Commit: doc.Commit(e.Text, e.CharUnits); break;
            case LiveEventKind.Reset: doc.Reset(); break;
            case LiveEventKind.Replace: doc.Replace(e.Text); break;
        }
    }
}
