using System.Buffers;

namespace TinyAsr.Kernels;

/// <summary>Shared float buffer pool. Rented arrays may be longer than the requested length.</summary>
public static class BufPool
{
    public static float[] Rent(int length)
    {
        if (length < 0) throw new ArgumentOutOfRangeException(nameof(length));
        return ArrayPool<float>.Shared.Rent(Math.Max(length, 1));
    }

    public static void Return(float[]? buffer)
    {
        if (buffer is not null)
            ArrayPool<float>.Shared.Return(buffer);
    }
}
