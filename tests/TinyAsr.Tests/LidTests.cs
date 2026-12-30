using TinyAsr.Audio;
using TinyAsr.Lid;

namespace TinyAsr.Tests;

public class LidTests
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
    public void English_And_Chinese_Match_Rust_TopLang()
    {
        string? model = Find("models/tinylid.bin.gz") ?? Find("models/tinylid.bin");
        string? en = Find("testdata/en16.wav");
        string? zh = Find("testdata/zh16.wav");
        if (model is null || en is null || zh is null) return;

        LidModel m = LidModel.Load(model);
        Assert.True(m.Languages.Count >= 15);

        float[] enAudio = WavReader.ReadMono16k(en);
        var enTop = m.Top(m.Predict(enAudio, LidMode.Fast), 5);
        Assert.Equal("en", enTop[0].Lang);
        Assert.InRange(enTop[0].Prob, 0.75f, 1f);
        var enDetect = m.Detect(enAudio, ["en", "zh-Hans", "zh-Hant", "es", "ru"]);
        Assert.NotNull(enDetect);
        Assert.Equal("en", enDetect!.Value.Lang);

        float[] zhAudio = WavReader.ReadMono16k(zh);
        var zhTop = m.Top(m.Predict(zhAudio, LidMode.Fast), 5);
        Assert.Equal("zh", zhTop[0].Lang);
        Assert.InRange(zhTop[0].Prob, 0.90f, 1f);
        var zhDetect = m.Detect(zhAudio, ["en", "zh-Hans", "zh-Hant", "es", "ru"]);
        Assert.NotNull(zhDetect);
        Assert.Equal("zh-Hans", zhDetect!.Value.Lang);
    }
}
