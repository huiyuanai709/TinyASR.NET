using System.Diagnostics;
using TinyAsr.Model;

namespace TinyAsr.Tests;

public class AutoSelectTests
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

    [Theory]
    [InlineData("zh", "zh.tzf.gz", "zh-Hans")]
    [InlineData("zh-Hans", "zh.tzf.gz", "zh-Hans")]
    [InlineData("zh-Hant", "zh.tzf.gz", "zh-Hant")]
    [InlineData("en", "en-es-it-pt.tzf.gz", "en")]
    [InlineData("es", "en-es-it-pt.tzf.gz", "es")]
    [InlineData("it", "en-es-it-pt.tzf.gz", "it")]
    [InlineData("pt", "en-es-it-pt.tzf.gz", "pt")]
    [InlineData("yue", "yue.tzf.gz", "yue")]
    [InlineData("ja", "ja.tzf.gz", "ja")]
    public void Maps_Supported_Languages(string detected, string model, string code)
    {
        Assert.True(ModelAutoSelect.TryMapLanguage(detected, out string m, out string c));
        Assert.Equal(model, m);
        Assert.Equal(code, c);
    }

    [Theory]
    [InlineData("other")]
    [InlineData("nospeech")]
    [InlineData("fr")]
    [InlineData("ko")]
    [InlineData("")]
    public void Rejects_Unsupported_Languages(string detected)
    {
        Assert.False(ModelAutoSelect.TryMapLanguage(detected, out _, out _));
    }

    [Fact]
    public void Finds_Models_Next_To_Executable_Before_Current_Directory()
    {
        string root = Path.Combine(Path.GetTempPath(), "tinyasr-find-" + Guid.NewGuid().ToString("N"));
        string exeDir = Path.Combine(root, "pkg");
        string cwd = Path.Combine(root, "cwd");
        try
        {
            Directory.CreateDirectory(Path.Combine(exeDir, "models"));
            Directory.CreateDirectory(Path.Combine(cwd, "models"));
            File.WriteAllBytes(Path.Combine(exeDir, "models", "tinylid.bin.gz"), [1]);
            File.WriteAllBytes(Path.Combine(cwd, "models", "tinylid.bin.gz"), [1]);
            Assert.Equal(Path.Combine(exeDir, "models"), ModelAutoSelect.FindModelsDirectory(exeDir, cwd));

            // Build output layout: exe under bin/Release/net11.0, models at the project root.
            string nested = Path.Combine(exeDir, "bin", "Release", "net11.0");
            Directory.CreateDirectory(nested);
            Assert.Equal(Path.Combine(exeDir, "models"), ModelAutoSelect.FindModelsDirectory(nested, cwd));

            File.Delete(Path.Combine(exeDir, "models", "tinylid.bin.gz"));
            Assert.Equal(Path.Combine(cwd, "models"), ModelAutoSelect.FindModelsDirectory(nested, cwd));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    static string? FindCli(string root)
    {
        string[] candidates =
        [
            Path.Combine(root, "src", "TinyAsr.Cli", "bin", "Release", "net11.0", "TinyAsr.Cli.dll"),
            Path.Combine(root, "src", "TinyAsr.Cli", "bin", "Debug", "net11.0", "TinyAsr.Cli.dll"),
        ];
        return candidates.FirstOrDefault(File.Exists);
    }

    static (int Code, string Out, string Err) RunCli(string root, string dll, params string[] args)
    {
        var psi = new ProcessStartInfo("dotnet")
        {
            WorkingDirectory = root,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        psi.ArgumentList.Add(dll);
        foreach (string a in args) psi.ArgumentList.Add(a);
        using Process p = Process.Start(psi)!;
        string o = p.StandardOutput.ReadToEnd();
        string e = p.StandardError.ReadToEnd();
        p.WaitForExit();
        return (p.ExitCode, o, e);
    }

    [Theory]
    [InlineData("zh16.wav", "zh", "zh.tzf.gz", "不要问你的国家能为你做什么，而要问你能为你的国家做什么。")]
    [InlineData("en16.wav", "en", "en-es-it-pt.tzf.gz", "Ask not what your country can do for you. Ask what you can do for your country.")]
    [InlineData("yue16.wav", "yue", "yue.tzf.gz", "唔好問國家可以為你做咩，而係要問你可以為國家做咩？")]
    [InlineData("ja16.wav", "ja", "ja.tzf.gz", "国があなたのために何ができるかを問うのではなく、あなたが国のために何ができるかを問いなさい。")]
    public void Cli_Without_Model_Argument_Selects_Model_And_Transcribes(string wav, string detected, string model, string expected)
    {
        string? root = RepoRoot();
        if (root is null) return;
        string? dll = FindCli(root);
        if (dll is null) return;

        var one = RunCli(root, dll, Path.Combine("testdata", wav), "--beam", "4");
        Assert.Equal(0, one.Code);
        Assert.Contains($"detected language: {detected}", one.Out);
        Assert.Contains(model, one.Out);
        Assert.Contains("transcript beam=4", one.Out);
        Assert.Contains(expected, one.Out);

        var session = RunCli(root, dll, "--session", Path.Combine("testdata", wav), "--beam", "4");
        Assert.Equal(0, session.Code);
        Assert.Contains($"detected language: {detected}", session.Out);
        Assert.Contains(model, session.Out);
        // A session commits sentence by sentence, as the upstream tinyasr session does (English: two sentences).
        string committed = string.Join(" ", session.Out.Split('\n')
            .Select(l => l.Trim())
            .Where(l => l.StartsWith("commit: ", StringComparison.Ordinal))
            .Select(l => l["commit: ".Length..].Trim()));
        Assert.Equal(expected, committed);
    }
}
