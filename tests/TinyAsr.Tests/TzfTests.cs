using TinyAsr.Tzf;

namespace TinyAsr.Tests;

public class TzfTests
{
    static string? FindModel(string name)
    {
        string[] roots =
        [
            "/workspace/tinyasr-dotnet/models",
            Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "models"),
        ];
        foreach (string root in roots)
        {
            string p = Path.Combine(root, name);
            if (File.Exists(p)) return p;
        }
        return null;
    }

    [Fact]
    public void Loads_English_Pack_Metadata()
    {
        string? path = FindModel("en-es-it-pt.tzf.gz");
        if (path is null) return; // optional when models are not present
        var arch = TzfArchive.Load(path);
        Assert.Equal("TZF3", arch.Magic);
        Assert.Equal(4, arch.C("n_langs", 1, 256));
        Assert.Equal(6, arch.C("n_stacks", 1, 16));
        Assert.Contains(arch.Text, kv => kv.Value == "en");
    }
}
