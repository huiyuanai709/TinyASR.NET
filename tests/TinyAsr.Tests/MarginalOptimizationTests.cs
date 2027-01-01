using TinyAsr.Kernels;
using TinyAsr.Model;
using TinyAsr.Zipformer;
using Xunit;

namespace TinyAsr.Tests;

public sealed class MarginalOptimizationTests
{
    [Theory]
    [InlineData(1, 64, 64, false)]
    [InlineData(2, 64, 64, false)]
    [InlineData(3, 64, 64, true)]
    [InlineData(4, 128, 128, true)]
    public void Lstm_StepBatchAndProjectBatch_MatchSequential(int batch, int inputDim, int hidden, bool quantized)
    {
        var rng = new Random(4200 + batch * 17 + hidden + (quantized ? 1 : 0));
        Linear MakeLinear(int n, int k)
        {
            float[] bias = new float[n];
            for (int i = 0; i < n; i++) bias[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
            if (!quantized)
            {
                float[] w = new float[n * k];
                for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 0.4 - 0.2);
                return new Linear(w, n, k, bias);
            }
            int group = Math.Min(k, 64);
            sbyte[] codes = new sbyte[n * k];
            float[] scales = new float[n * (k / group)];
            for (int i = 0; i < codes.Length; i++) codes[i] = (sbyte)rng.Next(-100, 101);
            for (int i = 0; i < scales.Length; i++) scales[i] = (float)(0.001 + rng.NextDouble() * 0.004);
            return new Linear(new QuantMatrix(n, k, group, codes, scales), bias);
        }

        var lstm = new Lstm(
            MakeLinear(4 * hidden, inputDim),
            MakeLinear(4 * hidden, hidden),
            MakeLinear(inputDim, hidden),
            gate: 0.75f,
            hidden: hidden);

        float[] xBatch = new float[batch * inputDim];
        float[] hBatch = new float[batch * hidden];
        float[] cBatch = new float[batch * hidden];
        for (int i = 0; i < xBatch.Length; i++) xBatch[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < hBatch.Length; i++) hBatch[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
        for (int i = 0; i < cBatch.Length; i++) cBatch[i] = (float)(rng.NextDouble() * 0.5 - 0.25);

        float[][] hSeq = new float[batch][];
        float[][] cSeq = new float[batch][];
        float[][] pSeq = new float[batch][];
        for (int b = 0; b < batch; b++)
        {
            hSeq[b] = hBatch.AsSpan(b * hidden, hidden).ToArray();
            cSeq[b] = cBatch.AsSpan(b * hidden, hidden).ToArray();
            lstm.Step(xBatch.AsSpan(b * inputDim, inputDim), hSeq[b], cSeq[b]);
            pSeq[b] = new float[inputDim];
            lstm.Project(hSeq[b], pSeq[b]);
        }

        lstm.StepBatch(xBatch, hBatch, cBatch, batch);
        float[] pBatch = new float[batch * inputDim];
        lstm.ProjectBatch(hBatch, pBatch, batch);

        for (int b = 0; b < batch; b++)
        {
            for (int i = 0; i < hidden; i++)
            {
                Assert.True(MathF.Abs(hBatch[b * hidden + i] - hSeq[b][i]) <= 1e-4f,
                    $"h mismatch batch {b} idx {i}: {hBatch[b * hidden + i]} vs {hSeq[b][i]}");
                Assert.True(MathF.Abs(cBatch[b * hidden + i] - cSeq[b][i]) <= 1e-4f,
                    $"c mismatch batch {b} idx {i}: {cBatch[b * hidden + i]} vs {cSeq[b][i]}");
            }
            for (int i = 0; i < inputDim; i++)
            {
                Assert.True(MathF.Abs(pBatch[b * inputDim + i] - pSeq[b][i]) <= 1e-4f,
                    $"proj mismatch batch {b} idx {i}: {pBatch[b * inputDim + i]} vs {pSeq[b][i]}");
            }
        }
    }

    [Theory]
    [InlineData(2, 4)]
    [InlineData(4, 4)]
    [InlineData(7, 4)]
    [InlineData(8, 4)]
    [InlineData(13, 4)]
    [InlineData(31, 4)]
    [InlineData(5416, 4)]
    [InlineData(5416, 8)]
    public void SimdOps_TopK_MatchesReferenceSort(int n, int k)
    {
        var rng = new Random(777 + n * 13 + k);
        float[] x = new float[n];
        for (int i = 0; i < n; i++)
            x[i] = (float)(rng.NextDouble() * 40.0 - 30.0);
        // Inject a few clear peaks near start, middle, and tail.
        if (n > 10)
        {
            x[n - 1] = 15.25f;
            x[n / 2] = 18.5f;
            x[3] = 12.75f;
        }

        var expected = x
            .Select((v, idx) => (Val: v, Idx: idx))
            .OrderByDescending(p => p.Val)
            .ThenBy(p => p.Idx)
            .Take(Math.Min(k, n))
            .ToArray();

        var actual = new (float Val, int Idx)[k];
        int count = SimdOps.TopK(x, k, actual);

        Assert.Equal(expected.Length, count);
        Assert.Equal(expected[0].Val, actual[0].Val);
        for (int i = 0; i < count; i++)
        {
            Assert.Equal(expected[i].Val, actual[i].Val);
            Assert.Equal(expected[i].Idx, actual[i].Idx);
        }
    }

    [Theory]
    [InlineData(2, 1088, 512)]
    [InlineData(4, 1536, 512)]
    public void QuantMatrix_LargeNSmallM_MatchesReference(int m, int n, int k)
    {
        var rng = new Random(9001 + m * 17 + n);
        int group = 512;
        sbyte[] codes = new sbyte[n * k];
        float[] scales = new float[n * (k / group)];
        float[] a = new float[m * k];
        float[] bias = new float[n];
        for (int i = 0; i < codes.Length; i++) codes[i] = (sbyte)rng.Next(-120, 121);
        for (int i = 0; i < scales.Length; i++) scales[i] = (float)(0.001 + rng.NextDouble() * 0.005);
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < n; i++) bias[i] = (float)(rng.NextDouble() - 0.5);

        var qm = new QuantMatrix(n, k, group, codes, scales);
        float[] w = qm.Materialize();
        var refLin = new Linear(w, n, k, bias);
        var qLin = new Linear(qm, bias);

        float[] expected = new float[m * n];
        float[] actual = new float[m * n];
        refLin.ApplyInto(a, m, expected);
        qLin.ApplyInto(a, m, actual);

        for (int i = 0; i < m * n; i++)
        {
            float tol = 0.08f * MathF.Max(1f, MathF.Abs(expected[i]));
            Assert.True(MathF.Abs(actual[i] - expected[i]) <= tol,
                $"Mismatch at {i}: got {actual[i]}, expected {expected[i]}");
        }
    }

    [Fact]
    public void EmbedOut_TransposedInputWithUnpermutedQuantWeights_MatchesPermutedReference()
    {
        const int fw = Embed.Fw;
        const int c3 = Embed.C3;
        const int ok = fw * c3;
        const int d0 = 192;
        const int t = 5;

        var rng = new Random(2027);
        sbyte[] codes = new sbyte[d0 * ok];
        float[] scales = new float[d0]; // group = ok = 2432
        float[] bias = new float[d0];
        for (int i = 0; i < codes.Length; i++) codes[i] = (sbyte)rng.Next(-100, 101);
        for (int i = 0; i < d0; i++)
        {
            scales[i] = (float)(0.001 + rng.NextDouble() * 0.003);
            bias[i] = (float)(rng.NextDouble() - 0.5);
        }

        // Unpermuted QuantMatrix in (c, f) weight order
        var qm = new QuantMatrix(d0, ok, ok, codes, scales);
        var quantLin = new Linear(qm, bias);

        // Permuted float reference in (f, c) weight order (the old Embed.Load layout)
        float[] ow = qm.Materialize();
        float[] owPerm = new float[d0 * ok];
        for (int i = 0; i < d0 * ok; i++)
        {
            int p = i % ok;
            int src = (p % c3) * fw + p / c3;
            owPerm[i] = ow[(i / ok) * ok + src];
        }
        var refLin = new Linear(owPerm, d0, ok, bias);

        // Input zFc in (f, c) order and zCf transposed to (c, f) order
        float[] zFc = new float[t * ok];
        float[] zCf = new float[t * ok];
        for (int i = 0; i < zFc.Length; i++) zFc[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int ti = 0; ti < t; ti++)
            for (int f = 0; f < fw; f++)
                for (int c = 0; c < c3; c++)
                    zCf[ti * ok + c * fw + f] = zFc[ti * ok + f * c3 + c];

        float[] expected = new float[t * d0];
        float[] actual = new float[t * d0];
        refLin.ApplyInto(zFc, t, expected);
        quantLin.ApplyInto(zCf, t, actual);

        for (int i = 0; i < t * d0; i++)
        {
            float tol = 0.08f * MathF.Max(1f, MathF.Abs(expected[i]));
            Assert.True(MathF.Abs(actual[i] - expected[i]) <= tol,
                $"Mismatch at {i}: got {actual[i]}, expected {expected[i]}");
        }
    }
}
