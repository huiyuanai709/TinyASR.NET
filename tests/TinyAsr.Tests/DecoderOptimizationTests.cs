using TinyAsr.Audio;
using TinyAsr.Kernels;
using TinyAsr.Model;
using TinyAsr.Tzf;

namespace TinyAsr.Tests;

public class DecoderOptimizationTests
{
    static string Root => "/workspace/TinyASR.NET";

    static readonly (string Model, string Wav, string Lang, string Expect)[] Cases =
    [
        ("zh.tzf.gz", "zh16.wav", "zh-Hans", "不要问你的国家能为你做什么，而要问你能为你的国家做什么。"),
        ("en-es-it-pt.tzf.gz", "en16.wav", "en", "Ask not what your country can do for you. Ask what you can do for your country."),
        ("yue.tzf.gz", "yue16.wav", "yue", "唔好問國家可以為你做咩，而係要問你可以為國家做咩？"),
        ("ja.tzf.gz", "ja16.wav", "ja", "国があなたのために何ができるかを問うのではなく、あなたが国のために何ができるかを問いなさい。"),
    ];

    [Fact]
    public void DecoderHistoryCache_Hits_And_Matches_Uncached_BeamSearch()
    {
        foreach (var (model, wav, lang, expect) in Cases)
        {
            float[] audio = WavReader.ReadMono16k(Path.Combine(Root, "testdata", wav));
            AsrModel cached = AsrModel.Load(Path.Combine(Root, "models", model));
            AsrModel uncached = AsrModel.Load(Path.Combine(Root, "models", model));
            uncached.DecoderCacheEnabled = false;

            string a = cached.Transcribe(audio, lang, 4);
            string b = uncached.Transcribe(audio, lang, 4);
            Assert.Equal(expect, a);
            Assert.Equal(b, a);
            Assert.Equal(uncached.Transcribe(audio, lang, 1), cached.Transcribe(audio, lang, 1));

            DecoderCache? cache = cached.LastDecoderCache;
            Assert.NotNull(cache);
            Assert.True(cache!.Lookups > 0);
            if (model.StartsWith("zh", StringComparison.Ordinal))
                Assert.True(cache.Hits > 0, "expected repeated zh decoder histories");
            Console.WriteLine($"{wav}: decoder cache lookups={cache.Lookups} hits={cache.Hits} nodes={cache.Count}");
            Assert.Null(uncached.LastDecoderCache);
        }
    }

    [Fact]
    public void Zh_Lstm_Weights_Stay_Quantized_And_Match_Float_Reference()
    {
        string path = Path.Combine(Root, "models", "zh.tzf.gz");
        TzfArchive w = TzfArchive.Load(path);
        Assert.True(w.TryTakeQuant("decoder.lstm.weight_ih_l0", out QuantMatrix ih, out _));
        Assert.True(w.TryTakeQuant("decoder.lstm.weight_hh_l0", out QuantMatrix hh, out _));
        Assert.True(w.TryTakeQuant("decoder.lstm_proj.weight", out QuantMatrix proj, out _));
        float[] bi = w.Take("decoder.lstm.bias_ih_l0", out _);
        float[] bh = w.Take("decoder.lstm.bias_hh_l0", out _);
        int hidden = bh.Length / 4;
        float[] bias = new float[4 * hidden];
        for (int i = 0; i < bias.Length; i++) bias[i] = bi[i] + bh[i];

        var qLstm = new Lstm(new Linear(ih, bias), new Linear(hh, null), new Linear(proj, null), 1f, hidden);
        var fLstm = new Lstm(
            new Linear(ih.Materialize(), 4 * hidden, ih.K, bias),
            new Linear(hh.Materialize(), 4 * hidden, hh.K, null),
            new Linear(proj.Materialize(), proj.N, proj.K, null),
            1f, hidden);
        Assert.True(qLstm.Ih.IsQuantized && qLstm.Hh.IsQuantized && qLstm.Proj.IsQuantized);
        Assert.False(fLstm.Ih.IsQuantized);

        float[] emb = w.Get("decoder.embedding.weight", out int[] es);
        int decDim = es[1];
        var rng = new Random(7);
        float[] hq = new float[hidden], cq = new float[hidden];
        float[] hf = new float[hidden], cf = new float[hidden];
        double maxDiff = 0;
        double scale = 0;
        for (int step = 0; step < 24; step++)
        {
            int id = step == 0 ? 0 : rng.Next(1, es[0]);
            ReadOnlySpan<float> x = emb.AsSpan(id * decDim, decDim);
            qLstm.Step(x, hq, cq);
            fLstm.Step(x, hf, cf);
            double dh = 0, mh = 0;
            for (int i = 0; i < hidden; i++) { dh = Math.Max(dh, Math.Abs(hq[i] - hf[i])); mh = Math.Max(mh, Math.Abs(hf[i])); }
            for (int i = 0; i < hidden; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(hq[i] - hf[i]));
                maxDiff = Math.Max(maxDiff, Math.Abs(cq[i] - cf[i]));
            }
            float[] pq = new float[proj.N], pf = new float[proj.N];
            qLstm.Project(hq, pq);
            fLstm.Project(hf, pf);
            for (int i = 0; i < pq.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(pq[i] - pf[i]));
                scale = Math.Max(scale, Math.Abs(pf[i]));
            }
        }
        // QuantMatrix INT8 kernels also quantize the activation row, so the match is close rather than bit-exact.
        Assert.True(maxDiff <= 0.05 * scale, $"quantized LSTM diverged from float reference: {maxDiff} (scale {scale})");

        AsrModel m = AsrModel.Load(path);
        string text = m.Transcribe(Path.Combine(Root, "testdata", "zh16.wav"), "zh-Hans", 4);
        Assert.Equal("不要问你的国家能为你做什么，而要问你能为你的国家做什么。", text);
    }
}
