using TinyAsr.Kernels;
using Xunit;

namespace TinyAsr.Tests;

public sealed class QuantMatrixTests
{
    [Theory]
    [InlineData(true, 32, 1, 64, 64)]
    [InlineData(true, 32, 2, 64, 64)]
    [InlineData(true, 32, 3, 64, 64)]
    [InlineData(true, 32, 5, 67, 64)]
    [InlineData(true, 64, 17, 131, 128)]
    [InlineData(false, 32, 1, 64, 64)]
    [InlineData(false, 32, 2, 64, 64)]
    [InlineData(false, 32, 3, 67, 64)]
    [InlineData(false, 64, 17, 131, 128)]
    [InlineData(true, 64, 32, 256, 256)]
    public void GemmInto_MatchesReference(bool isInt4, int group, int m, int n, int k)
    {
        var rng = new Random(42 + m * 31 + n * 17 + k + (isInt4 ? 1 : 0));
        int ng = k / group;
        float[] scales = new float[n * ng];
        for (int i = 0; i < scales.Length; i++)
            scales[i] = (float)(rng.NextDouble() * 0.08 + 0.005);
        float[] bias = new float[n];
        for (int i = 0; i < n; i++)
            bias[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
        float[] a = new float[m * k];
        for (int i = 0; i < a.Length; i++)
            a[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        QuantMatrix qm;
        if (isInt4)
        {
            byte[] raw = new byte[(n * k + 1) / 2];
            for (int i = 0; i < raw.Length; i++)
                raw[i] = (byte)(rng.Next(16) | (rng.Next(16) << 4));
            qm = QuantMatrix.FromTzf(n, k, k, bits: 4, group, raw, scales);
        }
        else
        {
            sbyte[] codes = new sbyte[n * k];
            for (int i = 0; i < codes.Length; i++)
                codes[i] = (sbyte)(rng.Next(256) - 128);
            qm = new QuantMatrix(n, k, group, codes, scales);
        }

        float[] actual = new float[m * n];
        qm.GemmInto(a, m, actual, bias);

        float[] w = qm.Materialize();
        float[] expected = new float[m * n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double sum = bias[j];
                for (int p = 0; p < k; p++)
                    sum += a[i * k + p] * w[j * k + p];
                expected[i * n + j] = (float)sum;
            }
        }

        // INT8 activation quantization introduces small relative error (~1-2% of row scale)
        double maxAbs = 0, maxRef = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double diff = Math.Abs(actual[i] - expected[i]);
            if (diff > maxAbs) maxAbs = diff;
            double r = Math.Abs(expected[i]);
            if (r > maxRef) maxRef = r;
        }
        double tol = Math.Max(0.05, maxRef * 0.03);
        Assert.True(maxAbs <= tol, $"maxAbs={maxAbs:F4} exceeded tol={tol:F4} (maxRef={maxRef:F4})");
    }
}
