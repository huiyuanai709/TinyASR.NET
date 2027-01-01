using TinyAsr.Kernels;
using Xunit;

namespace TinyAsr.Tests;

public sealed class FloatGemmAndSwashTests
{
    [Theory]
    [InlineData(1, 16, 9, true)]
    [InlineData(2, 16, 17, false)]
    [InlineData(4, 16, 32, true)]
    [InlineData(6, 16, 64, true)]
    [InlineData(11, 27, 33, true)]
    [InlineData(11, 27, 33, false)]
    [InlineData(13, 11, 19, true)]
    [InlineData(7, 5, 9, true)]
    [InlineData(64, 128, 64, true)]   // exercises Parallel.For path
    [InlineData(65, 131, 64, false)]  // exercises Parallel.For + remainder rows/cols
    public void Linear_PrepackedGemm_MatchesReference(int m, int n, int k, bool withBias)
    {
        var rng = new Random(1234 + m * 31 + n * 17 + k + (withBias ? 1 : 0));
        float[] a = new float[m * k];
        float[] w = new float[n * k];
        float[]? bias = withBias ? new float[n] : null;
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        if (bias is not null)
            for (int i = 0; i < n; i++) bias[i] = (float)(rng.NextDouble() - 0.5);

        var lin = new Linear(w, n, k, bias);
        float[] actual = new float[m * n];
        // Pre-fill with NaN to ensure bias-fused stores overwrite every element without reading C.
        Array.Fill(actual, float.NaN);
        lin.ApplyInto(a, m, actual);

        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double sum = bias is not null ? bias[j] : 0.0;
                for (int p = 0; p < k; p++)
                    sum += a[i * k + p] * w[j * k + p];
                float exp = (float)sum;
                Assert.True(MathF.Abs(actual[i * n + j] - exp) <= 1e-4f * MathF.Max(1f, MathF.Abs(exp)),
                    $"Mismatch at ({i},{j}): got {actual[i * n + j]}, expected {exp}");
            }
        }
    }

    [Theory]
    [InlineData(37)]
    [InlineData(70_000)] // exercises parallel Swash path on desktop
    public void Swash_MatchesScalarReference(int n)
    {
        var rng = new Random(99 + n);
        float[] x = new float[n];
        float[] expected = new float[n];
        for (int i = 0; i < n; i++)
        {
            float v = (float)(rng.NextDouble() * 10.0 - 5.0);
            x[i] = v;
            float y = 4f * v - 1f;
            float sp = MathF.Max(y, 0f) + MathF.Log(1f + MathF.Exp(-MathF.Abs(y)));
            expected[i] = 0.25f * sp - 0.08f * v - 0.07831542f;
        }

        SimdOps.Swash(x);

        for (int i = 0; i < n; i++)
        {
            Assert.True(MathF.Abs(x[i] - expected[i]) <= 2e-4f,
                $"Swash mismatch at {i}: got {x[i]}, expected {expected[i]}");
        }
    }
}
