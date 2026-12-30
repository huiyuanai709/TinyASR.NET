using TinyAsr.Model;

namespace TinyAsr.Tests;

public class TranscribeTests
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
    public void English_Kennedy_Matches_Reference()
    {
        string? model = Find("models/en-es-it-pt.tzf.gz");
        string? wav = Find("testdata/en16.wav");
        if (model is null || wav is null) return;
        AsrModel m = AsrModel.Load(model);
        string text = m.Transcribe(wav, "en");
        Assert.Contains("Ask not what your country can do for you", text, StringComparison.Ordinal);
        Assert.Contains("Ask what you can do for your country", text, StringComparison.Ordinal);
    }

    [Fact]
    public void Chinese_Kennedy_Matches_Reference()
    {
        string? model = Find("models/zh.tzf.gz");
        string? wav = Find("testdata/zh16.wav");
        if (model is null || wav is null) return;
        AsrModel m = AsrModel.Load(model);
        string text = m.Transcribe(wav, "zh-Hans");
        Assert.Contains("不要问你的国家能为你做什么", text, StringComparison.Ordinal);
        Assert.Contains("而要问你能为你的国家做什么", text, StringComparison.Ordinal);
    }
}
