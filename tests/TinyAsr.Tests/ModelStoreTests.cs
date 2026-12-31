using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using TinyAsr.Model;

namespace TinyAsr.Tests;

/// <summary>Download and cache behavior, using a local HTTP server and a temporary cache.</summary>
public class ModelStoreTests
{
    static string RepoRoot()
    {
        string? dir = AppContext.BaseDirectory;
        for (int i = 0; i < 10 && dir is not null; i++)
        {
            if (File.Exists(Path.Combine(dir, "models", "tinylid.bin.gz")) && File.Exists(Path.Combine(dir, "packaging", "models.sha256")))
                return dir;
            dir = Path.GetDirectoryName(dir);
        }
        return "/workspace/TinyASR.NET";
    }

    [Fact]
    public void Embedded_Hashes_Match_Packaging_File()
    {
        var lines = File.ReadAllLines(Path.Combine(RepoRoot(), "packaging", "models.sha256"));
        int n = 0;
        foreach (string line in lines)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            string[] parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            string name = Path.GetFileName(parts[1]);
            Assert.True(ModelStore.Sha256.TryGetValue(name, out string? hash), name);
            Assert.Equal(parts[0], hash);
            n++;
        }
        Assert.Equal(ModelStore.Sha256.Count, n);
    }

    [Fact]
    public void Cache_Directory_Is_Per_User()
    {
        string? saved = Environment.GetEnvironmentVariable(ModelStore.CacheEnvironmentVariable);
        try
        {
            Environment.SetEnvironmentVariable(ModelStore.CacheEnvironmentVariable, null);
            string dir = ModelStore.CacheDirectory;
            Assert.True(Path.IsPathRooted(dir), dir);
            if (OperatingSystem.IsWindows()) Assert.EndsWith(Path.Combine("TinyASR", "models"), dir);
            else if (OperatingSystem.IsMacOS()) Assert.EndsWith(Path.Combine("Library", "Caches", "TinyASR", "models"), dir);
            else Assert.EndsWith(Path.Combine("tinyasr", "models"), dir);
        }
        finally
        {
            Environment.SetEnvironmentVariable(ModelStore.CacheEnvironmentVariable, saved);
        }
    }

    sealed class Server : IDisposable
    {
        readonly HttpListener _listener = new();
        readonly Thread _thread;
        public readonly Dictionary<string, byte[]> Files = new();
        public readonly List<string> Requests = new();
        public string Base { get; }

        public Server()
        {
            int port;
            using (var s = new TcpListener(IPAddress.Loopback, 0)) { s.Start(); port = ((IPEndPoint)s.LocalEndpoint).Port; s.Stop(); }
            Base = $"http://127.0.0.1:{port}/models/";
            _listener.Prefixes.Add(Base);
            _listener.Start();
            _thread = new Thread(Run) { IsBackground = true };
            _thread.Start();
        }

        void Run()
        {
            while (_listener.IsListening)
            {
                HttpListenerContext ctx;
                try { ctx = _listener.GetContext(); } catch (Exception) { return; }
                string name = Path.GetFileName(ctx.Request.Url!.AbsolutePath);
                lock (Requests) Requests.Add(name);
                if (Files.TryGetValue(name, out byte[]? data))
                {
                    ctx.Response.ContentLength64 = data.Length;
                    ctx.Response.OutputStream.Write(data);
                }
                else ctx.Response.StatusCode = 404;
                ctx.Response.Close();
            }
        }

        public void Dispose()
        {
            _listener.Stop();
            _listener.Close();
        }
    }

    sealed class Env : IDisposable
    {
        readonly Dictionary<string, string?> _saved = new();
        public string Cache { get; }
        public Env(string url)
        {
            Cache = Path.Combine(Path.GetTempPath(), "tinyasr-cache-" + Guid.NewGuid().ToString("N"));
            Set(ModelStore.CacheEnvironmentVariable, Cache);
            Set(ModelStore.UrlEnvironmentVariable, url);
            Set(ModelStore.IgnoreLocalEnvironmentVariable, "1");
        }
        void Set(string k, string v)
        {
            _saved[k] = Environment.GetEnvironmentVariable(k);
            Environment.SetEnvironmentVariable(k, v);
        }
        public void Dispose()
        {
            foreach (var (k, v) in _saved) Environment.SetEnvironmentVariable(k, v);
            try { Directory.Delete(Cache, recursive: true); } catch (Exception) { }
        }
    }

    [Fact]
    public void Downloads_Verifies_And_Caches_Only_The_Requested_File()
    {
        using var server = new Server();
        server.Files["tinylid.bin.gz"] = File.ReadAllBytes(Path.Combine(RepoRoot(), "models", "tinylid.bin.gz"));
        using var env = new Env(server.Base);
        var events = new List<ModelDownloadProgress>();
        string path = ModelStore.Ensure("tinylid.bin.gz", events.Add);
        Assert.Equal(Path.Combine(env.Cache, "tinylid.bin.gz"), path);
        Assert.Equal(ModelStore.Sha256["tinylid.bin.gz"], Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path))));
        Assert.Contains(events, e => e.Stage == "start");
        Assert.Contains(events, e => e.Stage == "done");
        Assert.Equal(new[] { "tinylid.bin.gz" }, Directory.GetFiles(env.Cache).Select(f => Path.GetFileName(f)!).ToArray());

        // Second call uses the cache and does not download again.
        int before = server.Requests.Count;
        Assert.Equal(path, ModelStore.Ensure("tinylid.bin.gz"));
        Assert.Equal(before, server.Requests.Count);
    }

    [Fact]
    public void Rejects_Wrong_Hash_And_Leaves_No_Partial_File()
    {
        using var server = new Server();
        server.Files["tinylid.bin.gz"] = [1, 2, 3, 4, 5];
        using var env = new Env(server.Base);
        var ex = Assert.Throws<AutoModelException>(() => ModelStore.Ensure("tinylid.bin.gz"));
        Assert.Contains("SHA-256 mismatch", ex.Message);
        Assert.Contains("could not be downloaded", ex.Message);
        Assert.False(File.Exists(Path.Combine(env.Cache, "tinylid.bin.gz")));
        if (Directory.Exists(env.Cache))
            Assert.Empty(Directory.GetFiles(env.Cache));
    }

    [Fact]
    public void Reports_Clear_Error_When_Download_Fails()
    {
        using var env = new Env("http://127.0.0.1:9/models/");
        var ex = Assert.Throws<AutoModelException>(() => ModelStore.Ensure("zh.tzf.gz"));
        Assert.Contains("zh.tzf.gz", ex.Message);
        Assert.Contains("could not be downloaded", ex.Message);
        Assert.Contains(env.Cache, ex.Message);
    }

    [Fact]
    public void Corrupt_Cached_File_Is_Downloaded_Again()
    {
        using var server = new Server();
        byte[] good = File.ReadAllBytes(Path.Combine(RepoRoot(), "models", "silero_vad.onnx.gz"));
        server.Files["silero_vad.onnx.gz"] = good;
        using var env = new Env(server.Base);
        Directory.CreateDirectory(env.Cache);
        File.WriteAllBytes(Path.Combine(env.Cache, "silero_vad.onnx.gz"), [9, 9, 9]);
        string path = ModelStore.Ensure("silero_vad.onnx.gz");
        Assert.Equal(good, File.ReadAllBytes(path));
    }

    [Fact]
    public void Local_Models_Directory_Is_Used_Without_Downloading()
    {
        using var server = new Server();
        using var env = new Env(server.Base);
        Environment.SetEnvironmentVariable(ModelStore.IgnoreLocalEnvironmentVariable, null);
        // The test output lives under the repository, which has models/.
        string? path = ModelStore.FindExisting("tinylid.bin.gz");
        Assert.NotNull(path);
        Assert.StartsWith(RepoRoot(), path);
        Assert.Empty(server.Requests);
    }
}
