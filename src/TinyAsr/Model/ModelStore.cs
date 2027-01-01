using System.Collections.Concurrent;
using System.Security.Cryptography;

namespace TinyAsr.Model;

/// <summary>Progress of a model download.</summary>
/// <param name="FileName">Model file being downloaded.</param>
/// <param name="Received">Bytes received so far.</param>
/// <param name="Total">Total bytes, if the server reported a length.</param>
/// <param name="Stage">"start", "progress", "done" or "failed".</param>
/// <param name="Detail">Source URL, destination path, or error text.</param>
public readonly record struct ModelDownloadProgress(string FileName, long Received, long? Total, string Stage, string Detail);

/// <summary>
/// Optional byte cache for environments without a writable filesystem (browser IndexedDB / Cache Storage).
/// Set <see cref="ModelStore.ByteCache"/> before calling <see cref="ModelStore.EnsureBytes"/>.
/// </summary>
public interface IModelByteCache
{
    byte[]? TryGet(string fileName);
    void Set(string fileName, byte[] data);
}

/// <summary>
/// Locates model files and downloads missing ones on demand, like the upstream tinyasr web demo.
/// A file is taken from a local models/ directory (next to the executable or its parents, then the
/// current directory or its parents) when present, then from the per-user cache, and otherwise
/// downloaded into the cache and checked against the pinned SHA-256 before it is used.
/// </summary>
public static class ModelStore
{
    /// <summary>Overrides the cache directory.</summary>
    public const string CacheEnvironmentVariable = "TINYASR_CACHE";
    /// <summary>Overrides the download base URL (one base; the file name is appended).</summary>
    public const string UrlEnvironmentVariable = "TINYASR_MODEL_URL";
    /// <summary>Set to 1 to ignore local models/ directories (testing).</summary>
    public const string IgnoreLocalEnvironmentVariable = "TINYASR_IGNORE_LOCAL_MODELS";

    public const string GitHubUpstreamBase = "https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/";
    public const string GitHubMirrorBase = "https://raw.githubusercontent.com/huiyuanai709/TinyASR.NET/main/models/";
    public const string HuggingFaceBase = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/";

    /// <summary>SHA-256 of each model file, the same values as packaging/models.sha256.</summary>
    public static readonly IReadOnlyDictionary<string, string> Sha256 = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["zh.tzf.gz"] = "5c381dab6ed388ac485c957835e3fe0d67edaebf00c98163b0666dabab478eea",
        ["ja.tzf.gz"] = "a45ae9ceefd835f445129186d305162ee40a2c7603b2c8bd762e4a51cbb303d7",
        ["en-es-it-pt.tzf.gz"] = "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20",
        ["yue.tzf.gz"] = "8e7cce5aed5c546930259bb7f0eb5073b72194c2a403775b5b30e00c32fec29e",
        ["silero_vad.onnx.gz"] = "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
        ["tinylid.bin.gz"] = "3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79",
        ["tinypar.tpar.gz"] = "e8b35212b43fd673de7fd86ced813fe44a2b126132a52b1c394d227e04917f4c",
    };

    static readonly HttpClient Http = CreateClient();
    static readonly ConcurrentDictionary<string, object> Locks = new(StringComparer.Ordinal);

    /// <summary>Pluggable byte cache used by <see cref="EnsureBytes"/> (browser IndexedDB, tests, etc.).</summary>
    public static IModelByteCache? ByteCache { get; set; }

    /// <summary>
    /// Browser-only downloader. .NET HttpClient synchronous sends are not supported on
    /// browser-wasm, so the web app supplies a JS fetch/XHR implementation that returns the response body.
    /// </summary>
    public static Func<string, byte[]>? BrowserDownloader { get; set; }

    /// <summary>Optional same-origin base URL (e.g. https://host/app/models/) tried first in the browser.</summary>
    public static string? BrowserSameOriginModelsBase { get; set; }

    static HttpClient CreateClient()
    {
        var c = new HttpClient { Timeout = TimeSpan.FromMinutes(15) };
        c.DefaultRequestHeaders.UserAgent.ParseAdd("TinyASR.NET");
        return c;
    }

    /// <summary>
    /// Per-user cache directory:
    /// Windows %LOCALAPPDATA%\TinyASR\models, macOS ~/Library/Caches/TinyASR/models,
    /// Linux $XDG_CACHE_HOME/tinyasr/models or ~/.cache/tinyasr/models.
    /// TINYASR_CACHE overrides it.
    /// </summary>
    public static string CacheDirectory
    {
        get
        {
            // Browser WASM has no durable filesystem path; EnsureBytes uses ByteCache instead.
            if (OperatingSystem.IsBrowser())
            {
                string? browserEnv = Environment.GetEnvironmentVariable(CacheEnvironmentVariable);
                return string.IsNullOrWhiteSpace(browserEnv) ? "/tinyasr-cache" : browserEnv.Trim();
            }
            string? env = Environment.GetEnvironmentVariable(CacheEnvironmentVariable);
            if (!string.IsNullOrWhiteSpace(env)) return Path.GetFullPath(env);
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (OperatingSystem.IsWindows())
            {
                string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
                if (string.IsNullOrEmpty(local)) local = Path.Combine(home, "AppData", "Local");
                return Path.Combine(local, "TinyASR", "models");
            }
            if (OperatingSystem.IsMacOS())
                return Path.Combine(home, "Library", "Caches", "TinyASR", "models");
            string? xdg = Environment.GetEnvironmentVariable("XDG_CACHE_HOME");
            string root = !string.IsNullOrWhiteSpace(xdg) && Path.IsPathRooted(xdg) ? xdg : Path.Combine(home, ".cache");
            return Path.Combine(root, "tinyasr", "models");
        }
    }

    /// <summary>Download sources, in order.</summary>
    public static IReadOnlyList<string> DownloadBases
    {
        get
        {
            string? env = Environment.GetEnvironmentVariable(UrlEnvironmentVariable);
            if (!string.IsNullOrWhiteSpace(env))
                return [env.EndsWith('/') ? env : env + "/"];
            return [GitHubUpstreamBase, GitHubMirrorBase, HuggingFaceBase];
        }
    }

    static bool IgnoreLocal => Environment.GetEnvironmentVariable(IgnoreLocalEnvironmentVariable) == "1";

    /// <summary>Local models/ directories that exist, in search order.</summary>
    public static List<string> LocalModelDirectories(string? baseDirectory = null, string? currentDirectory = null)
    {
        var result = new List<string>();
        if (IgnoreLocal) return result;
        baseDirectory ??= AppContext.BaseDirectory;
        currentDirectory ??= Directory.GetCurrentDirectory();
        foreach (string start in new[] { baseDirectory, currentDirectory })
        {
            string? dir;
            try { dir = Path.GetFullPath(start); }
            catch (Exception) { continue; }
            for (int depth = 0; dir is not null && depth < 8; depth++)
            {
                string candidate = Path.Combine(dir, "models");
                if (Directory.Exists(candidate) && !result.Contains(candidate))
                    result.Add(candidate);
                dir = Path.GetDirectoryName(dir);
            }
        }
        return result;
    }

    /// <summary>Returns the path of a model if it is already available locally or in the cache, else null. Does not download.</summary>
    public static string? FindExisting(string fileName)
    {
        foreach (string dir in LocalModelDirectories())
        {
            string p = Path.Combine(dir, fileName);
            if (File.Exists(p) && new FileInfo(p).Length > 0) return p;
        }
        string cached = Path.Combine(CacheDirectory, fileName);
        if (File.Exists(cached) && CacheIsValid(cached, fileName)) return cached;
        return null;
    }

    /// <summary>
    /// Returns the path of a model, downloading it into the cache if it is not available locally.
    /// Throws <see cref="AutoModelException"/> with a clear message if it cannot be obtained.
    /// </summary>
    public static string Ensure(string fileName, Action<ModelDownloadProgress>? progress = null)
    {
        if (OperatingSystem.IsBrowser())
            throw new InvalidOperationException("ModelStore.Ensure is not available in the browser; use EnsureBytes.");

        string? existing = FindExisting(fileName);
        if (existing is not null) return existing;

        lock (Locks.GetOrAdd(fileName, _ => new object()))
        {
            existing = FindExisting(fileName);
            if (existing is not null) return existing;
            return Download(fileName, progress);
        }
    }

    /// <summary>
    /// Returns model file bytes from a local models/ folder, the filesystem cache, <see cref="ByteCache"/>,
    /// or a download. Preferred entry point for browser WASM and for callers that load models from memory.
    /// </summary>
    public static byte[] EnsureBytes(string fileName, Action<ModelDownloadProgress>? progress = null)
    {
        ValidateFileName(fileName);

        if (!OperatingSystem.IsBrowser())
        {
            string? existing = FindExisting(fileName);
            if (existing is not null) return TinyAsr.IO.DecompressedModelCache.ReadFile(existing);
        }

        byte[]? cached = ByteCache?.TryGet(fileName);
        if (cached is { Length: > 0 } && BytesHashMatches(cached, fileName))
            return cached;

        lock (Locks.GetOrAdd(fileName, _ => new object()))
        {
            if (!OperatingSystem.IsBrowser())
            {
                string? existing = FindExisting(fileName);
                if (existing is not null) return TinyAsr.IO.DecompressedModelCache.ReadFile(existing);
            }

            cached = ByteCache?.TryGet(fileName);
            if (cached is { Length: > 0 } && BytesHashMatches(cached, fileName))
                return cached;

            byte[] data = DownloadBytes(fileName, progress);
            try { ByteCache?.Set(fileName, data); }
            catch (Exception) { /* cache is best-effort */ }

            if (!OperatingSystem.IsBrowser())
            {
                try
                {
                    string cache = CacheDirectory;
                    Directory.CreateDirectory(cache);
                    string destination = Path.Combine(cache, fileName);
                    if (!File.Exists(destination))
                        File.WriteAllBytes(destination, data);
                }
                catch (Exception) { /* filesystem cache is best-effort when ByteCache already holds the bytes */ }
            }

            // Desktop: hand back decompressed bytes from the local decompressed-model cache.
            return OperatingSystem.IsBrowser() ? data : TinyAsr.IO.DecompressedModelCache.Decompress(fileName, data);
        }
    }

    static void ValidateFileName(string fileName)
    {
        if (string.IsNullOrWhiteSpace(fileName)
            || fileName.Contains('/')
            || fileName.Contains((char)92)
            || fileName.Contains(':')
            || fileName.Contains("..", StringComparison.Ordinal))
            throw new ArgumentException("Invalid model file name.", nameof(fileName));
    }

    static bool BytesHashMatches(byte[] data, string fileName)
    {
        // Browser cache entries may hold the model already decompressed (native DecompressionStream).
        // The pinned SHA-256 covers the .gz file, so it can only be checked for gzip bytes; the web
        // worker verifies the .gz hash before decompressing and caching.
        if (fileName.EndsWith(".gz", StringComparison.OrdinalIgnoreCase) && !TinyAsr.IO.GzipBytes.IsGzip(data))
            return true;
        if (!Sha256.TryGetValue(fileName, out string? expected)) return true;
        return string.Equals(Convert.ToHexStringLower(SHA256.HashData(data)), expected, StringComparison.OrdinalIgnoreCase);
    }

    static bool CacheIsValid(string path, string fileName)
    {
        try
        {
            if (new FileInfo(path).Length == 0) return false;
            if (!Sha256.TryGetValue(fileName, out string? expected)) return true;
            return string.Equals(HashFile(path), expected, StringComparison.OrdinalIgnoreCase);
        }
        catch (Exception) { return false; }
    }

    static string HashFile(string path)
    {
        using FileStream fs = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(fs));
    }

    static byte[] DownloadBytes(string fileName, Action<ModelDownloadProgress>? progress)
    {
        var errors = new List<string>();
        List<string> bases = DownloadBases.ToList();
        if (OperatingSystem.IsBrowser()
            && !string.IsNullOrWhiteSpace(BrowserSameOriginModelsBase))
            bases.Insert(0, BrowserSameOriginModelsBase.TrimEnd('/') + "/");

        foreach (string b in bases)
        {
            string url = b + fileName;
            try
            {
                progress?.Invoke(new ModelDownloadProgress(fileName, 0, null, "start", url));
                byte[] data;
                string hash;
                if (OperatingSystem.IsBrowser())
                {
                    Func<string, byte[]> dl = BrowserDownloader
                        ?? throw new PlatformNotSupportedException(
                            "Set ModelStore.BrowserDownloader to fetch models in the browser (HttpClient sync is unsupported on browser-wasm).");
                    data = dl(url);
                    if (data.Length == 0) throw new InvalidDataException("empty response");
                    hash = Convert.ToHexStringLower(SHA256.HashData(data));
                    progress?.Invoke(new ModelDownloadProgress(fileName, data.Length, data.Length, "progress", url));
                }
                else
                {
                    (data, hash) = FetchBytes(url, fileName, progress);
                }
                if (Sha256.TryGetValue(fileName, out string? expected) && !string.Equals(hash, expected, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"SHA-256 mismatch (got {hash}, expected {expected})");
                progress?.Invoke(new ModelDownloadProgress(fileName, data.Length, data.Length, "done", url));
                return data;
            }
            catch (Exception ex)
            {
                string msg = ex is TaskCanceledException ? "timed out" : ex.Message;
                errors.Add($"{url}: {msg}");
                progress?.Invoke(new ModelDownloadProgress(fileName, 0, null, "failed", $"{url}: {msg}"));
            }
        }

        throw new AutoModelException(
            $"Model {fileName} was not found locally and could not be downloaded. "
            + string.Join("; ", errors)
            + $". Connect to the internet and try again, or provide {fileName} through the local models/ folder or the model byte cache.");
    }

    static (byte[] Data, string Hash) FetchBytes(string url, string fileName, Action<ModelDownloadProgress>? progress)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, url);
        using HttpResponseMessage response = Http.Send(request, HttpCompletionOption.ResponseHeadersRead);
        if (!response.IsSuccessStatusCode)
            throw new HttpRequestException($"HTTP {(int)response.StatusCode}");
        long? total = response.Content.Headers.ContentLength;
        using Stream input = response.Content.ReadAsStream();
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var outMs = new MemoryStream();
        byte[] buffer = new byte[128 * 1024];
        long received = 0;
        long lastReport = 0;
        int n;
        while ((n = input.Read(buffer, 0, buffer.Length)) > 0)
        {
            outMs.Write(buffer, 0, n);
            sha.AppendData(buffer, 0, n);
            received += n;
            if (progress is not null && received - lastReport >= 1024 * 1024)
            {
                lastReport = received;
                progress(new ModelDownloadProgress(fileName, received, total, "progress", url));
            }
        }
        if (received == 0) throw new InvalidDataException("empty response");
        if (total is long t && t != received) throw new InvalidDataException($"incomplete download ({received} of {t} bytes)");
        return (outMs.ToArray(), Convert.ToHexStringLower(sha.GetHashAndReset()));
    }

    static string Download(string fileName, Action<ModelDownloadProgress>? progress)
    {
        string cache = CacheDirectory;
        var errors = new List<string>();
        try
        {
            Directory.CreateDirectory(cache);
        }
        catch (Exception ex)
        {
            throw new AutoModelException($"Model {fileName} is not available locally and the cache directory {cache} cannot be created: {ex.Message}");
        }

        string destination = Path.Combine(cache, fileName);
        foreach (string b in DownloadBases)
        {
            string url = b + fileName;
            string partial = Path.Combine(cache, $"{fileName}.{Guid.NewGuid():N}.partial");
            try
            {
                progress?.Invoke(new ModelDownloadProgress(fileName, 0, null, "start", url));
                string hash = Fetch(url, partial, fileName, progress);
                if (Sha256.TryGetValue(fileName, out string? expected) && !string.Equals(hash, expected, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"SHA-256 mismatch (got {hash}, expected {expected})");
                File.Move(partial, destination, overwrite: true);
                progress?.Invoke(new ModelDownloadProgress(fileName, 0, null, "done", destination));
                return destination;
            }
            catch (Exception ex)
            {
                string msg = ex is TaskCanceledException ? "timed out" : ex.Message;
                errors.Add($"{url}: {msg}");
                progress?.Invoke(new ModelDownloadProgress(fileName, 0, null, "failed", $"{url}: {msg}"));
            }
            finally
            {
                try { if (File.Exists(partial)) File.Delete(partial); } catch (Exception) { }
            }
        }

        throw new AutoModelException(
            $"Model {fileName} was not found locally and could not be downloaded. Checked local models/ folders and the cache {cache}. "
            + string.Join("; ", errors)
            + $". Connect to the internet and try again, or put {fileName} in a models/ folder next to the program or in {cache}.");
    }

    static string Fetch(string url, string partial, string fileName, Action<ModelDownloadProgress>? progress)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, url);
        using HttpResponseMessage response = Http.Send(request, HttpCompletionOption.ResponseHeadersRead);
        if (!response.IsSuccessStatusCode)
            throw new HttpRequestException($"HTTP {(int)response.StatusCode}");
        long? total = response.Content.Headers.ContentLength;
        using Stream input = response.Content.ReadAsStream();
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using (FileStream output = new(partial, FileMode.CreateNew, FileAccess.Write, FileShare.None))
        {
            byte[] buffer = new byte[128 * 1024];
            long received = 0;
            long lastReport = 0;
            int n;
            while ((n = input.Read(buffer, 0, buffer.Length)) > 0)
            {
                output.Write(buffer, 0, n);
                sha.AppendData(buffer, 0, n);
                received += n;
                if (progress is not null && received - lastReport >= 1024 * 1024)
                {
                    lastReport = received;
                    progress(new ModelDownloadProgress(fileName, received, total, "progress", url));
                }
            }
            output.Flush(flushToDisk: true);
            if (received == 0) throw new InvalidDataException("empty response");
            if (total is long t && t != received) throw new InvalidDataException($"incomplete download ({received} of {t} bytes)");
        }
        return Convert.ToHexStringLower(sha.GetHashAndReset());
    }

    /// <summary>Human-readable progress line.</summary>
    public static string Describe(ModelDownloadProgress p)
    {
        static string Mb(long b) => (b / 1048576.0).ToString("F1", System.Globalization.CultureInfo.InvariantCulture);
        return p.Stage switch
        {
            "start" => $"Downloading {p.FileName} from {p.Detail} ...",
            "progress" => p.Total is long t && t > 0
                ? $"Downloading {p.FileName}: {Mb(p.Received)} / {Mb(t)} MB ({p.Received * 100 / t}%)"
                : $"Downloading {p.FileName}: {Mb(p.Received)} MB",
            "done" => $"Downloaded {p.FileName} to {p.Detail}",
            _ => $"Download of {p.FileName} failed: {p.Detail}",
        };
    }
}
