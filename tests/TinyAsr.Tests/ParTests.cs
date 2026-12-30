using TinyAsr.Model;
using TinyAsr.Par;

namespace TinyAsr.Tests;

public class ParTests
{
    static string? Find(string relative)
    {
        string[] roots =
        [
            "/workspace/tinyasr-dotnet",
            Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", ".."),
        ];
        foreach (string root in roots)
        {
            string p = Path.Combine(root, relative);
            if (File.Exists(p)) return p;
        }
        return null;
    }

    [Fact]
    public void Loads_And_Formats_Long_English()
    {
        string? model = Find("models/tinypar.tpar.gz") ?? Find("models/tinypar.tpar");
        if (model is null) return;
        TinyPar m = TinyPar.Load(model);
        Assert.True(m.Languages.Count >= 100);
        Assert.Equal(m.LangId("en"), m.LangId("en-US"));
        Assert.Equal(m.LangId("zh"), m.LangId("zh-Hans"));

        var pieces = new List<List<AsrWord>>();
        string[] sents =
        [
            "Ask not what your country can do for you.",
            "Ask what you can do for your country.",
            "The world is very different now.",
            "For man holds in his mortal hands the power to abolish all forms of human poverty and all forms of human life.",
        ];
        for (int i = 0; i < 12; i++)
        {
            string t = sents[i % sents.Length] + " Extra clause number " + i + " to grow length.";
            pieces.Add([new AsrWord { Text = t, Start = i, End = i + 1 }]);
        }
        List<AsrWord> formatted = m.FormatAll(pieces, "en");
        Assert.Contains(formatted, w => w.Text is "\n" or "\n\n");
    }
}
