using System.IO.Compression;
using TinyAsr.IO;
using TinyAsr.Lid;
using TinyAsr.Model;
using TinyAsr.Par;
using TinyAsr.Tzf;
using TinyAsr.Vad;

namespace TinyAsr.Tests;

/// <summary>Models may arrive already decompressed (browser DecompressionStream + IndexedDB cache).</summary>
public class UncompressedModelLoadTests
{
    static string? Find(string relative)
    {
        string[] roots =
        [
            "/workspace/TinyASR.NET",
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

    static byte[] Inflate(byte[] gz)
    {
        using var input = new MemoryStream(gz);
        using var g = new GZipStream(input, CompressionMode.Decompress);
        using var output = new MemoryStream();
        g.CopyTo(output);
        return output.ToArray();
    }

    [Fact]
    public void DecompressIfGzip_Returns_Same_Array_When_Not_Gzipped()
    {
        byte[] raw = [.. "TZF7"u8, 1, 2, 3, 4];
        Assert.False(GzipBytes.IsGzip(raw));
        Assert.Same(raw, GzipBytes.DecompressIfGzip(raw));

        byte[] empty = [];
        Assert.Same(empty, GzipBytes.DecompressIfGzip(empty));

        byte[] gz = File.ReadAllBytes(Find("models/tinypar.tpar.gz") ?? throw new FileNotFoundException("tinypar.tpar.gz"));
        Assert.True(GzipBytes.IsGzip(gz));
        byte[] inflated = GzipBytes.DecompressIfGzip(gz);
        Assert.NotSame(gz, inflated);
        Assert.Equal(Inflate(gz), inflated);
        Assert.Equal(inflated, GzipBytes.DecompressIfGzip(inflated));
    }

    [Fact]
    public void Tzf_Loads_Uncompressed_Bytes_Like_Gzip()
    {
        string? path = Find("models/en-es-it-pt.tzf.gz");
        if (path is null) return;
        byte[] gz = File.ReadAllBytes(path);
        byte[] raw = Inflate(gz);
        TzfArchive a = TzfArchive.LoadGzip(gz);
        TzfArchive b = TzfArchive.LoadGzip(raw);
        TzfArchive c = TzfArchive.LoadBytes(raw);
        Assert.Equal(a.Pieces, b.Pieces);
        Assert.Equal(a.Pieces, c.Pieces);
        Assert.NotEmpty(b.Pieces);

        AsrModel ma = AsrModel.LoadGzip(gz);
        AsrModel mb = AsrModel.LoadGzip(raw);
        Assert.Equal(ma.Pieces, mb.Pieces);
        Assert.Equal(ma.Languages.Select(l => l.Code), mb.Languages.Select(l => l.Code));
    }

    [Fact]
    public void Lid_Loads_Uncompressed_Bytes_Like_Gzip()
    {
        string? path = Find("models/tinylid.bin.gz");
        if (path is null) return;
        byte[] gz = File.ReadAllBytes(path);
        byte[] raw = Inflate(gz);
        Assert.Equal(LidModel.LoadGzip(gz).Languages, LidModel.LoadGzip(raw).Languages);
    }

    [Fact]
    public void TinyPar_Loads_Uncompressed_Bytes_Like_Gzip()
    {
        string? path = Find("models/tinypar.tpar.gz");
        if (path is null) return;
        byte[] gz = File.ReadAllBytes(path);
        byte[] raw = Inflate(gz);
        TinyPar a = TinyPar.LoadGzip(gz);
        TinyPar b = TinyPar.LoadGzip(raw);
        Assert.Equal(a.Languages, b.Languages);
        Assert.Equal(a.TauPp, b.TauPp);
        Assert.NotNull(AsrModel.TryLoadParagraphModelBytes(raw));
    }

    [Fact]
    public void SileroVad_Loads_Uncompressed_Bytes_Like_Gzip()
    {
        string? path = Find("models/silero_vad.onnx.gz");
        if (path is null) return;
        byte[] gz = File.ReadAllBytes(path);
        byte[] raw = Inflate(gz);
        SileroVad a = SileroVad.LoadGzip(gz);
        SileroVad b = SileroVad.LoadGzip(raw);
        float[] chunk = new float[SileroVad.Chunk];
        for (int i = 0; i < chunk.Length; i++) chunk[i] = MathF.Sin(i * 0.05f) * 0.3f;
        float pa = a.Forward(new VadState(), chunk);
        float pb = b.Forward(new VadState(), chunk);
        Assert.Equal(pa, pb);
        Assert.InRange(pa, 0f, 1f);
    }
}
