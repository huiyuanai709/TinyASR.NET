using System.IO.Compression;

namespace TinyAsr.IO;

/// <summary>Helpers for loading compressed model bytes without a filesystem path.</summary>
public static class GzipBytes
{
    /// <summary>Decompresses gzip bytes. If <paramref name="gzip"/> is false, returns a copy of the input.</summary>
    public static byte[] Decompress(ReadOnlySpan<byte> data, bool gzip = true)
    {
        if (!gzip) return data.ToArray();
        using var ms = new MemoryStream(data.ToArray());
        using var gz = new GZipStream(ms, CompressionMode.Decompress);
        using var outMs = new MemoryStream();
        gz.CopyTo(outMs);
        return outMs.ToArray();
    }

    /// <summary>True when the data starts with the gzip magic (1F 8B).</summary>
    public static bool IsGzip(ReadOnlySpan<byte> data)
        => data.Length >= 2 && data[0] == 0x1f && data[1] == 0x8b;

    /// <summary>Decompresses when the data looks like gzip (1F 8B), otherwise returns a copy.</summary>
    public static byte[] DecompressIfGzip(ReadOnlySpan<byte> data)
    {
        if (IsGzip(data))
            return Decompress(data, gzip: true);
        return data.ToArray();
    }

    /// <summary>
    /// Decompresses when the data looks like gzip (1F 8B), otherwise returns <paramref name="data"/> itself
    /// without copying (e.g. model bytes already inflated by the browser's DecompressionStream).
    /// </summary>
    public static byte[] DecompressIfGzip(byte[] data)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (IsGzip(data))
            return Decompress(data, gzip: true);
        return data;
    }
}
