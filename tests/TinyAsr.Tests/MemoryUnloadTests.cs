using TinyAsr.Audio;
using TinyAsr.Kernels;
using TinyAsr.Live;
using TinyAsr.Model;

namespace TinyAsr.Tests;

public class MemoryUnloadTests
{
    static string? RepoRoot()
    {
        string? dir = AppContext.BaseDirectory;
        for (int i = 0; i < 10 && dir is not null; i++)
        {
            if (Directory.Exists(Path.Combine(dir, "testdata")) && File.Exists(Path.Combine(dir, "models", "zh.tzf.gz")))
                return dir;
            dir = Path.GetDirectoryName(dir);
        }
        return Directory.Exists("/workspace/TinyASR.NET/testdata") ? "/workspace/TinyASR.NET" : null;
    }

    static void AssertMaterialize(int n, int k, int group, bool isInt4)
    {
        var rng = new Random(isInt4 ? 11 : 17);
        sbyte[] codes = new sbyte[n * k];
        float[] scales = new float[n * (k / group)];
        int lo = isInt4 ? -8 : -127, hi = isInt4 ? 8 : 128;
        for (int i = 0; i < codes.Length; i++) codes[i] = (sbyte)rng.Next(lo, hi);
        for (int i = 0; i < scales.Length; i++) scales[i] = (float)(0.01 + rng.NextDouble());

        float[] expected = new float[n * k];
        int ng = k / group;
        for (int j = 0; j < n; j++)
            for (int c = 0; c < k; c++)
                expected[j * k + c] = codes[j * k + c] * scales[j * ng + c / group];

        var qm = new QuantMatrix(n, k, group, (sbyte[])codes.Clone(), (float[])scales.Clone(), isInt4);
        float[] got = qm.Materialize();
        Assert.Equal(expected.Length, got.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], got[i], precision: 5);
    }

    [Fact]
    public void QuantMatrix_Materialize_Matches_After_Panel_Trim_Int8()
        => AssertMaterialize(n: 5, k: 64, group: 32, isInt4: false);

    [Fact]
    public void QuantMatrix_Materialize_Matches_After_Panel_Trim_Int4()
        => AssertMaterialize(n: 5, k: 64, group: 32, isInt4: true);

    [Fact]
    public void LiveTranscriber_Desktop_Keeps_Previously_Loaded_Languages()
    {
        string? root = RepoRoot();
        Assert.NotNull(root);
        LiveTranscriber.ClearSharedModelsForTests();

        float[] zh = WavReader.ReadMono16k(Path.Combine(root!, "testdata", "zh16.wav"));
        float[] en = WavReader.ReadMono16k(Path.Combine(root!, "testdata", "en16.wav"));

        var liveZh = new LiveTranscriber(beam: 4) { Language = "zh" };
        liveZh.Prepare();
        liveZh.TranscribeFile(zh);
        Assert.Equal(1, LiveTranscriber.SharedModelCount);

        var liveEn = new LiveTranscriber(beam: 4) { Language = "en" };
        liveEn.Prepare();
        liveEn.TranscribeFile(en);
        // Desktop keeps models that were already loaded so switching back does not reload them.
        Assert.Equal(2, LiveTranscriber.SharedModelCount);

        var liveZhAgain = new LiveTranscriber(beam: 4) { Language = "zh" };
        liveZhAgain.Prepare();
        var events = liveZhAgain.TranscribeFile(zh);
        Assert.Equal(2, LiveTranscriber.SharedModelCount);
        Assert.Contains(events, e => e.Text.Contains("不要问你的国家"));

        LiveTranscriber.ClearSharedModelsForTests();
    }

    [Fact]
    public void LiveTranscriber_RetainOnlyCurrentModel_Drops_Other_Languages()
    {
        string? root = RepoRoot();
        Assert.NotNull(root);
        LiveTranscriber.ClearSharedModelsForTests();

        float[] zh = WavReader.ReadMono16k(Path.Combine(root!, "testdata", "zh16.wav"));
        float[] en = WavReader.ReadMono16k(Path.Combine(root!, "testdata", "en16.wav"));

        var liveZh = new LiveTranscriber(beam: 4) { Language = "zh" };
        liveZh.Prepare();
        liveZh.TranscribeFile(zh);
        Assert.Equal(1, liveZh.LoadedModelCount);
        Assert.Equal(1, LiveTranscriber.SharedModelCount);

        var liveEn = new LiveTranscriber(beam: 4) { Language = "en" };
        liveEn.Prepare();
        liveEn.TranscribeFile(en);
        Assert.Equal(2, LiveTranscriber.SharedModelCount);
        // Explicit release still drops models other than the current one.
        liveEn.RetainOnlyCurrentModel();
        Assert.Equal(1, liveEn.LoadedModelCount);
        Assert.Equal(1, LiveTranscriber.SharedModelCount);

        LiveTranscriber.ClearSharedModelsForTests();
    }
}
