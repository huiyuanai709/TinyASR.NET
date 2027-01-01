using System.Security.Cryptography;
using TinyAsr.Model;

namespace TinyAsr.IO;

/// <summary>
/// Desktop-only cache of decompressed model bytes, so a cold load can skip gzip inflation.
/// Entries live in a "decompressed" folder inside <see cref="ModelStore.CacheDirectory"/> and are named
/// "&lt;fileName&gt;.&lt;sha256 of the compressed file&gt;.bin". The hash is the pinned SHA-256 for unmodified
/// published models; if the source file changes, its hash changes, the old entry is ignored and deleted.
/// Every cache operation is best-effort: on any failure the caller decompresses normally.
/// The browser is never affected (its decompressed models are cached in IndexedDB by the web worker).
/// </summary>
public static class DecompressedModelCache
{
    /// <summary>Set to 1 to disable the decompressed model cache.</summary>
    public const string DisableEnvironmentVariable = "TINYASR_DISABLE_DECOMPRESSED_CACHE";

    const string FolderName = "decompressed";
    const string Extension = ".bin";

    /// <summary>Directory holding decompressed model entries.</summary>
    public static string DirectoryPath => Path.Combine(ModelStore.CacheDirectory, FolderName);

    static bool Enabled => !OperatingSystem.IsBrowser()
        && Environment.GetEnvironmentVariable(DisableEnvironmentVariable) != "1";

    /// <summary>Reads a model file from disk, returning decompressed bytes for gzip files on desktop.</summary>
    public static byte[] ReadFile(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        if (!Enabled || !GzipBytes.IsGzip(bytes)) return bytes;
        return GetOrDecompress(Path.GetFileName(path), bytes);
    }

    /// <summary>
    /// Returns <paramref name="bytes"/> decompressed through the cache on desktop.
    /// Non-gzip data (already decompressed) and browser calls are returned unchanged.
    /// </summary>
    public static byte[] Decompress(string fileName, byte[] bytes)
    {
        if (!Enabled || !GzipBytes.IsGzip(bytes)) return bytes;
        return GetOrDecompress(fileName, bytes);
    }

    /// <summary>Cache entry path for a compressed model with the given SHA-256.</summary>
    public static string EntryPath(string fileName, string sha256)
        => Path.Combine(DirectoryPath, fileName + "." + sha256.ToLowerInvariant() + Extension);

    static byte[] GetOrDecompress(string fileName, byte[] compressed)
    {
        string hash;
        string entry;
        try
        {
            hash = Convert.ToHexStringLower(SHA256.HashData(compressed));
            entry = EntryPath(fileName, hash);
            byte[]? cached = TryRead(entry);
            if (cached is not null) return cached;
        }
        catch (Exception)
        {
            return GzipBytes.Decompress(compressed);
        }

        byte[] inflated = GzipBytes.Decompress(compressed);
        try
        {
            Write(entry, inflated);
            RemoveStale(fileName, entry);
        }
        catch (Exception)
        {
            // Cache is best-effort; the decompressed bytes are still returned.
        }
        return inflated;
    }

    static byte[]? TryRead(string entry)
    {
        try
        {
            var info = new FileInfo(entry);
            if (!info.Exists || info.Length == 0) return null;
            byte[] data = File.ReadAllBytes(entry);
            // A gzip entry would mean a corrupt/foreign file; ignore it.
            if (data.Length == 0 || GzipBytes.IsGzip(data)) return null;
            return data;
        }
        catch (Exception)
        {
            return null;
        }
    }

    static void Write(string entry, byte[] data)
    {
        Directory.CreateDirectory(DirectoryPath);
        string temp = entry + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllBytes(temp, data);
            File.Move(temp, entry, overwrite: true);
        }
        finally
        {
            try { if (File.Exists(temp)) File.Delete(temp); } catch (Exception) { }
        }
    }

    static void RemoveStale(string fileName, string keep)
    {
        try
        {
            foreach (string path in Directory.EnumerateFiles(DirectoryPath, fileName + ".*"))
            {
                string name = Path.GetFileName(path);
                // Only touch entries of this exact model: "<fileName>.<64 hex>.bin".
                if (!name.StartsWith(fileName + ".", StringComparison.Ordinal)) continue;
                string rest = name[(fileName.Length + 1)..];
                if (rest.Length != 64 + Extension.Length || !rest.EndsWith(Extension, StringComparison.Ordinal)) continue;
                if (string.Equals(path, keep, StringComparison.Ordinal)) continue;
                try { File.Delete(path); } catch (Exception) { }
            }
        }
        catch (Exception) { }
    }
}
