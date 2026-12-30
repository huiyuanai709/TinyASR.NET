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

    [Fact]
    public void Yue_Zapformer_Matches_Reference()
    {
        string? model = Find("models/yue.tzf.gz");
        string? wav = Find("testdata/yue16.wav");
        if (model is null || wav is null) return;
        AsrModel m = AsrModel.Load(model);
        string text = m.Transcribe(wav, "yue");
        Assert.Contains("唔好問國家可以為你做咩", text, StringComparison.Ordinal);
        Assert.Contains("而係要問你可以為國家做咩", text, StringComparison.Ordinal);
    }

    [Fact]
    public void Japanese_Zapformer_Matches_Reference()
    {
        string? model = Find("models/ja.tzf.gz");
        string? wav = Find("testdata/ja16.wav");
        if (model is null || wav is null) return;
        AsrModel m = AsrModel.Load(model);
        string text = m.Transcribe(wav, "ja");
        Assert.Contains("国があなたのために何ができるかを問うのではなく", text, StringComparison.Ordinal);
        Assert.Contains("あなたが国のために何ができるかを問いなさい", text, StringComparison.Ordinal);
    }
}
