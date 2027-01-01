using System.IO.Compression;
using System.Security.Cryptography;
using TinyAsr.Audio;
using TinyAsr.IO;
using TinyAsr.Lid;
using TinyAsr.Live;
using TinyAsr.Model;

namespace TinyAsr.Tests;

public class LanguageSelectorAndModelCacheTests
{
    static string? RepoRoot()
    {
        string? dir = AppContext.BaseDirectory;
        for (int i = 0; i < 10 && dir is not null; i++)
        {
            if (Directory.Exists(Path.Combine(dir, "testdata")) && File.Exists(Path.Combine(dir, "models", "tinylid.bin.gz")))
                return dir;
            dir = Path.GetDirectoryName(dir);
        }
        return Directory.Exists("/workspace/TinyASR.NET/testdata") ? "/workspace/TinyASR.NET" : null;
    }

    static byte[] Gzip(byte[] data)
    {
        using var ms = new MemoryStream();
        using (var gz = new GZipStream(ms, CompressionLevel.Fastest, leaveOpen: true))
            gz.Write(data);
        return ms.ToArray();
    }

    static byte[] Inflate(byte[] gz)
    {
        using var input = new MemoryStream(gz);
        using var g = new GZipStream(input, CompressionMode.Decompress);
        using var output = new MemoryStream();
        g.CopyTo(output);
        return output.ToArray();
    }

    sealed class CacheEnv : IDisposable
    {
        readonly string? _saved = Environment.GetEnvironmentVariable(ModelStore.CacheEnvironmentVariable);
        public string Dir { get; } = Path.Combine(Path.GetTempPath(), "tinyasr-dcache-" + Guid.NewGuid().ToString("N"));

        public CacheEnv()
        {
            Directory.CreateDirectory(Dir);
            Environment.SetEnvironmentVariable(ModelStore.CacheEnvironmentVariable, Dir);
        }

        public void Dispose()
        {
            Environment.SetEnvironmentVariable(ModelStore.CacheEnvironmentVariable, _saved);
            try { Directory.Delete(Dir, recursive: true); } catch (Exception) { }
        }
    }

    static string[] Entries(string fileName)
    {
        string dir = DecompressedModelCache.DirectoryPath;
        return Directory.Exists(dir)
            ? Directory.GetFiles(dir, fileName + ".*").Where(p => p.EndsWith(".bin", StringComparison.Ordinal)).Order().ToArray()
            : [];
    }

    [Fact]
    public void Cache_Miss_Writes_Entry_Keyed_By_File_Name_And_Hash_Then_Hit_Returns_Same_Bytes()
    {
        using var env = new CacheEnv();
        byte[] raw = new byte[200_000];
        new Random(7).NextBytes(raw);
        byte[] gz = Gzip(raw);
        string source = Path.Combine(env.Dir, "sample.tzf.gz");
        File.WriteAllBytes(source, gz);
        string hash = Convert.ToHexStringLower(SHA256.HashData(gz));

        Assert.Empty(Entries("sample.tzf.gz"));
        byte[] first = DecompressedModelCache.ReadFile(source);
        Assert.Equal(raw, first);

        string[] entries = Entries("sample.tzf.gz");
        Assert.Single(entries);
        Assert.Equal(DecompressedModelCache.EntryPath("sample.tzf.gz", hash), entries[0]);
        Assert.StartsWith(Path.Combine(env.Dir, "decompressed"), entries[0]);
        Assert.Equal(raw, File.ReadAllBytes(entries[0]));

        // Hit: corrupt the cached copy in place (same length) and observe it is served from the cache.
        byte[] marker = (byte[])raw.Clone();
        marker[0] ^= 0xff;
        File.WriteAllBytes(entries[0], marker);
        Assert.Equal(marker, DecompressedModelCache.ReadFile(source));
        Assert.Equal(marker, DecompressedModelCache.Decompress("sample.tzf.gz", gz));
    }

    [Fact]
    public void Cache_Is_Invalidated_When_Source_Model_Changes()
    {
        using var env = new CacheEnv();
        string source = Path.Combine(env.Dir, "changed.bin.gz");
        byte[] v1 = Enumerable.Range(0, 50_000).Select(i => (byte)(i * 31)).ToArray();
        File.WriteAllBytes(source, Gzip(v1));
        Assert.Equal(v1, DecompressedModelCache.ReadFile(source));
        string oldEntry = Assert.Single(Entries("changed.bin.gz"));

        byte[] v2 = Enumerable.Range(0, 60_000).Select(i => (byte)(i * 17 + 3)).ToArray();
        File.WriteAllBytes(source, Gzip(v2));
        Assert.Equal(v2, DecompressedModelCache.ReadFile(source));

        string newEntry = Assert.Single(Entries("changed.bin.gz"));
        Assert.NotEqual(oldEntry, newEntry);
        Assert.False(File.Exists(oldEntry));
        Assert.Equal(v2, File.ReadAllBytes(newEntry));
    }

    [Fact]
    public void Cache_Write_Failure_Falls_Back_To_Normal_Decompression()
    {
        using var env = new CacheEnv();
        // Make the decompressed folder impossible to create: a regular file sits at its path.
        File.WriteAllBytes(DecompressedModelCache.DirectoryPath, [1, 2, 3]);
        byte[] raw = Enumerable.Range(0, 10_000).Select(i => (byte)i).ToArray();
        byte[] gz = Gzip(raw);
        string source = Path.Combine(env.Dir, "ro.tzf.gz");
        File.WriteAllBytes(source, gz);
        Assert.Equal(raw, DecompressedModelCache.ReadFile(source));
        Assert.Equal(raw, DecompressedModelCache.Decompress("ro.tzf.gz", gz));
    }

    [Fact]
    public void Real_Models_Load_Identically_From_Decompressed_Cache()
    {
        string? root = RepoRoot();
        if (root is null) return;
        using var env = new CacheEnv();
        foreach (string name in new[] { "zh.tzf.gz", "tinylid.bin.gz", "silero_vad.onnx.gz", "tinypar.tpar.gz" })
        {
            string path = Path.Combine(root, "models", name);
            byte[] expected = Inflate(File.ReadAllBytes(path));
            Assert.Equal(expected, DecompressedModelCache.ReadFile(path)); // miss
            Assert.Equal(expected, DecompressedModelCache.ReadFile(path)); // hit
            string entry = Assert.Single(Entries(name));
            string hash = ModelStore.Sha256[name];
            Assert.EndsWith(name + "." + hash + ".bin", entry);
        }
        // Loaders that go through the cache still produce working models.
        AsrModel zh = AsrModel.Load(Path.Combine(root, "models", "zh.tzf.gz"));
        float[] audio = WavReader.ReadMono16k(Path.Combine(root, "testdata", "zh16.wav"));
        Assert.Equal("不要问你的国家能为你做什么，而要问你能为你的国家做什么。", zh.Transcribe(audio, "zh-Hans", 4));
    }

    [Theory]
    [InlineData("zh", "zh.tzf.gz", "zh-Hans")]
    [InlineData("en", "en-es-it-pt.tzf.gz", "en")]
    [InlineData("yue", "yue.tzf.gz", "yue")]
    [InlineData("ja", "ja.tzf.gz", "ja")]
    public void Explicit_Language_Maps_To_Model_Without_Lid(string lang, string model, string code)
    {
        Assert.True(ModelAutoSelect.TrySelectLanguage(lang, "/models", out AutoModelChoice? choice));
        Assert.NotNull(choice);
        Assert.Equal(model, choice!.ModelFile);
        Assert.Equal(code, choice.LanguageCode);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("auto")]
    [InlineData("xx")]
    public void Auto_Or_Unknown_Language_Keeps_Detection(string? lang)
    {
        Assert.False(ModelAutoSelect.TrySelectLanguage(lang, "/models", out _));
    }

    [Theory]
    [InlineData("zh16.wav", "zh", "zh.tzf.gz", "不要问你的国家能为你做什么，而要问你能为你的国家做什么。")]
    [InlineData("en16.wav", "en", "en-es-it-pt.tzf.gz", "Ask not what your country can do for you. Ask what you can do for your country.")]
    [InlineData("yue16.wav", "yue", "yue.tzf.gz", "唔好問國家可以為你做咩，而係要問你可以為國家做咩？")]
    [InlineData("ja16.wav", "ja", "ja.tzf.gz", "国があなたのために何ができるかを問うのではなく、あなたが国のために何ができるかを問いなさい。")]
    public void File_Transcription_With_Explicit_Language_And_Auto_Prefix_Matches_Golden(string wav, string lang, string model, string expected)
    {
        string? root = RepoRoot();
        if (root is null) return;
        float[] audio = WavReader.ReadMono16k(Path.Combine(root, "testdata", wav));

        var auto = new LiveTranscriber(4);
        List<LiveEvent> autoEvents = auto.TranscribeFile(audio);
        Assert.Equal(model, auto.Choice?.ModelFile);
        Assert.Equal(expected, string.Concat(autoEvents.Where(e => e.Kind == LiveEventKind.Commit).Select(e => e.Text)));

        var explicitLive = new LiveTranscriber(4) { Language = lang };
        List<LiveEvent> events = explicitLive.TranscribeFile(audio);
        Assert.Equal(model, explicitLive.Choice?.ModelFile);
        Assert.Equal(expected, string.Concat(events.Where(e => e.Kind == LiveEventKind.Commit).Select(e => e.Text)));
    }

    [Fact]
    public void Explicit_Language_Overrides_Detected_Language()
    {
        string? root = RepoRoot();
        if (root is null) return;
        // English audio with Japanese explicitly selected must use the Japanese model (LID skipped).
        float[] audio = WavReader.ReadMono16k(Path.Combine(root, "testdata", "en16.wav"));
        var live = new LiveTranscriber(4) { Language = "ja" };
        live.TranscribeFile(audio);
        Assert.Equal("ja.tzf.gz", live.Choice?.ModelFile);
    }

    [Fact]
    public void Prefix_Detection_Agrees_With_Full_Audio_Detection()
    {
        string? root = RepoRoot();
        if (root is null) return;
        LidModel lid = LidModel.Load(Path.Combine(root, "models", "tinylid.bin.gz"));
        foreach (var (wav, expected) in new[] { ("zh16.wav", "zh"), ("en16.wav", "en"), ("yue16.wav", "yue"), ("ja16.wav", "ja") })
        {
            float[] audio = WavReader.ReadMono16k(Path.Combine(root, "testdata", wav));
            Assert.True(audio.Length > ModelAutoSelect.PrefixDetectSamples);
            AutoModelChoice choice = ModelAutoSelect.Detect(lid, audio, root);
            Assert.Equal(expected, choice.DetectedLanguage);
            var full = lid.Top(lid.Predict(audio, LidMode.Fast), 1)[0];
            Assert.Equal(full.Lang, choice.DetectedLanguage);
        }
    }
}
