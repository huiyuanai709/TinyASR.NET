using TinyAsr.Kernels;
using TinyAsr.Tzf;
using TinyAsr.Zapformer;
using TinyAsr.Zipformer;

namespace TinyAsr.Model;

public sealed partial class AsrModel
{
    static AsrModel FromArchive(TzfArchive w)
    {
        // Keep expanded codes until every load-time SelectRows / Materialize /
        // PermuteColumns has finished, then drop the copies covered by SIMD panels.
        TinyAsr.Kernels.QuantMatrix.BeginDeferredTrim();
        try
        {
            return FromArchiveCore(w);
        }
        finally
        {
            TinyAsr.Kernels.QuantMatrix.EndDeferredTrim();
        }
    }

    static AsrModel FromArchiveCore(TzfArchive w)
    {
        bool isZap = (w.Text.TryGetValue("arch", out string? arch) && arch == "zapformer") ||
                     (w.Config.TryGetValue("arch", out int ai) && ai == 1);

        int left = w.C("left_context", 0, 1 << 16);
        int chunk = w.C("chunk", 1, 1 << 16);
        int context = w.C("context", 1, 16);

        ZapEncoder? zap = null;
        Embed? embed = null;
        List<Stack> stacks = [];
        float[] outDown = [];
        int d0, encDim, posDim = 0;

        if (isZap)
        {
            zap = ZapEncoder.Load(w);
            d0 = zap.D0;
            encDim = zap.EncDim;
        }
        else
        {
            int nStacks = w.C("n_stacks", 1, 16);
            posDim = w.C("pos_dim", 2, 1024);
            for (int s = 0; s < nStacks; s++)
            {
                int dim = w.C($"encoder_dim.{s}", 4, 4096);
                int nl = w.C($"num_encoder_layers.{s}", 1, 64);
                int ds = w.C($"downsampling_factor.{s}", 1, 64);
                int heads = w.C($"num_heads.{s}", 1, 64);
                int qd = w.C($"query_head_dim.{s}", 1, 1024);
                int pd = w.C($"pos_head_dim.{s}", 1, 1024);
                int kernel = w.C($"cnn_module_kernel.{s}", 1, 255);
                int half = kernel / 2 + 1;
                int hid = 3 * dim / 4;
                string basePath = ds == 1 ? $"encoder.encoders.{s}" : $"encoder.encoders.{s}.encoder";
                var stack = new Stack { Dim = dim, Ds = ds };
                for (int l = 0; l < nl; l++)
                {
                    string path = $"{basePath}.layers.{l}";
                    stack.Layers.Add(LoadLayer(w, path, dim, heads, qd, pd, hid, kernel, half, posDim));
                }
                if (ds == 1)
                {
                    stack.Down = [];
                    stack.Combine = [];
                }
                else
                {
                    stack.Down = TensorUtil.Softmax(w.Vec($"encoder.encoders.{s}.downsample.bias", ds));
                    stack.Combine = w.Vec($"encoder.encoders.{s}.out_combiner.bypass_scale", dim);
                }
                stacks.Add(stack);
            }

            d0 = stacks[0].Dim;
            encDim = stacks.Max(st => st.Dim);
            outDown = TensorUtil.Softmax(w.Take("encoder.downsample_output.bias", out _));
            embed = Embed.Load(w, d0);
        }

        int nLangs = w.C("n_langs", 1, 256);
        var langs = new List<LangInfo>();
        for (int k = 0; k < nLangs; k++)
        {
            langs.Add(new LangInfo
            {
                Code = w.Text.TryGetValue($"lang.{k}", out string? code) ? code : $"lang{k}",
                Own = w.Text.TryGetValue($"lang.{k}.own", out string? own) ? own : "",
                Units = w.Text.TryGetValue($"lang.{k}.units", out string? units) ? units : "word",
                FullStop = w.Text.TryGetValue($"lang.{k}.full_stop", out string? fs) && fs.Length > 0 ? fs[0] : '.',
                Quotes = w.Text.TryGetValue($"lang.{k}.quotes", out string? q) && q.Length >= 2 ? q : null,
                Ends = w.Text.TryGetValue($"lang.{k}.ends", out string? ends) ? ends : "",
                Trim = w.Text.TryGetValue($"lang.{k}.trim", out string? trim) ? trim : "",
            });
        }
        float[] le = w.Get("lang_embed.weight", out _);
        var langVec = new List<float[]>();
        for (int k = 0; k < nLangs; k++)
        {
            float[] v = new float[d0];
            Array.Copy(le, k * d0, v, 0, d0);
            langVec.Add(v);
        }

        float[] demb = w.Take("decoder.embedding.weight", out int[] dd);
        int decDim = TensorUtil.Product(dd, 1);
        int decConv2K = w.Config.ContainsKey("dec_conv2_k") ? w.C("dec_conv2_k", 0, 16) : 0;
        int k1 = context;
        DecConv2? decConv2 = null;
        if (decConv2K > 1)
        {
            k1 = context - (decConv2K - 1);
            if (k1 <= 0 || decDim % 2 != 0)
                throw new TzfException("dec_conv2_k / context / dec_dim incompatible");
            float[] dwW = w.Vec("decoder.conv2_dw.weight", decDim * decConv2K);
            float[] dwB = w.Vec("decoder.conv2_dw.bias", decDim);
            Linear linIn = TensorUtil.Linear(w, "decoder.conv2_in", true, decDim, decDim);
            Linear linOut = TensorUtil.Linear(w, "decoder.conv2_out", false, decDim, decDim / 2);
            float gate = w.Scalar("decoder.conv2_gate.g");
            if (!float.IsFinite(gate)) throw new TzfException("decoder.conv2_gate.g");
            decConv2 = new DecConv2(decConv2K, dwW, dwB, linIn, linOut, gate);
        }
        float[] decConv = w.Vec("decoder.conv.weight", decDim * 4 * k1);

        var langDec = new List<float[]>();
        if (w.Has("lang_dec.weight"))
        {
            float[] ld = w.Get("lang_dec.weight", out _);
            for (int k = 0; k < nLangs; k++)
            {
                float[] v = new float[decDim];
                Array.Copy(ld, k * decDim, v, 0, decDim);
                langDec.Add(v);
            }
        }

        int shared = w.C("shared", 0, 1 << 16);
        int size = w.C("lang_size", 0, 1 << 16);
        Linear jEnc = TensorUtil.Linear(w, "joiner.encoder_proj", true, null, encDim);
        int jdim = jEnc.N;
        QuantMatrix? jq = w.TryTakeQuant("joiner.output_linear.weight", out QuantMatrix qj, out int[] jd) ? qj : null;
        float[]? jw = jq is null ? w.Take("joiner.output_linear.weight", out jd) : null;
        float[] jb = w.Vec("joiner.output_linear.bias", jd[0]);
        bool firstAll = !w.Config.TryGetValue("first_block_all", out int fb) || fb != 0;
        var joinerOut = new List<(Linear, uint[])>();
        var allOwn = new HashSet<char>();
        foreach (LangInfo L in langs) foreach (char ch in L.Own) allOwn.Add(ch);
        for (int k = 0; k < nLangs; k++)
        {
            var mine = new HashSet<char>(langs[k].Own);
            var theirs = new HashSet<char>(allOwn.Where(ch => !mine.Contains(ch)));
            uint first = (uint)((firstAll || k == 0) ? shared + size : shared);
            var ids = new List<uint>();
            for (uint i = 0; i < first; i++) ids.Add(i);
            if (k != 0)
            {
                for (uint i = (uint)(shared + k * size); i < (uint)(shared + (k + 1) * size); i++) ids.Add(i);
            }
            if (theirs.Count > 0)
            {
                ids.RemoveAll(i => i < w.Pieces.Count && w.Pieces[(int)i].Any(theirs.Contains));
            }
            uint[] idArr = ids.ToArray();
            float[] bias = new float[idArr.Length];
            for (int j = 0; j < idArr.Length; j++) bias[j] = jb[(int)idArr[j]];
            if (jq is not null)
            {
                joinerOut.Add((new Linear(jq.SelectRows(idArr), bias), idArr));
            }
            else
            {
                float[] rows = new float[idArr.Length * jdim];
                for (int j = 0; j < idArr.Length; j++)
                    Array.Copy(jw!, (int)idArr[j] * jdim, rows, j * jdim, jdim);
                joinerOut.Add((new Linear(rows, idArr.Length, jdim, bias), idArr));
            }
        }
        Linear jDec = TensorUtil.Linear(w, "joiner.decoder_proj", true, jdim, decDim);
        Linear? dur = w.Has("joiner.duration_linear.weight")
            ? TensorUtil.Linear(w, "joiner.duration_linear", true, null, jdim)
            : null;

        Lstm? lstm = null;
        if (w.Has("decoder.lstm.weight_ih_l0"))
        {
            float[] bh = w.Take("decoder.lstm.bias_hh_l0", out _);
            float[] bi = w.Take("decoder.lstm.bias_ih_l0", out _);
            int hidden = bh.Length / 4;
            float[] bias = new float[4 * hidden];
            for (int i = 0; i < bias.Length; i++) bias[i] = bi[i] + bh[i];
            // Keep INT8 (or INT4) LSTM weights packed in QuantMatrix when the archive stores them quantized.
            Linear ih = TensorUtil.LinearNamed(w, "decoder.lstm.weight_ih_l0", 4 * hidden, decDim, bias);
            Linear hh = TensorUtil.LinearNamed(w, "decoder.lstm.weight_hh_l0", 4 * hidden, hidden, null);
            Linear proj = TensorUtil.LinearNamed(w, "decoder.lstm_proj.weight", decDim, hidden, null);
            float gate = w.Scalar("decoder.lstm_gate_m.g");
            lstm = new Lstm(ih, hh, proj, gate, hidden);
        }

        var model = new AsrModel
        {
            Pieces = w.Pieces.ToList(),
            Languages = langs,
        };
        model._zap = zap;
        model._embed = embed!;
        model._stacks = stacks;
        model._outDown = outDown;
        model._langVec = langVec;
        model._langDec = langDec;
        model._decEmb = demb;
        model._decConv = decConv;
        model._decConv2 = decConv2;
        model._decDim = decDim;
        model._context = context;
        model._posDim = posDim;
        model._left = left;
        model._chunk = chunk;
        model._joinerEnc = jEnc;
        model._joinerDec = jDec;
        model._joinerOut = joinerOut;
        model._dur = dur;
        model._lstm = lstm;
        model._eou = EouHead.TryLoad(w, encDim, decDim);
        return model;
    }

    static Layer LoadLayer(TzfArchive w, string p, int dim, int heads, int qd, int pd, int hid, int kernel, int half, int posDim)
    {
        AttnWeights attn = ZipformerFactory.CreateAttn(
            TensorUtil.Linear(w, p + ".self_attn_weights.in_proj", true, 2 * heads * qd + heads * pd, dim),
            TensorUtil.Linear(w, p + ".self_attn_weights.linear_pos", false, heads * pd, posDim),
            heads, qd, pd);

        FeedForward Ff(string name)
        {
            string pn = p + "." + name;
            Linear inp = TensorUtil.Linear(w, pn + ".in_proj", true, null, dim);
            Linear output = TensorUtil.Linear(w, pn + ".out_proj", true, dim, inp.N);
            return ZipformerFactory.CreateFf(inp, output);
        }

        ConvModule Conv(string name)
        {
            string pn = p + "." + name;
            float[] sc = w.Vec(pn + ".depthwise_conv.chunkwise_conv_scale", 2 * dim * kernel);
            float[] left = sc.AsSpan(0, dim * kernel).ToArray();
            float[] right = sc.AsSpan(dim * kernel, dim * kernel).ToArray();
            float[] scale = new float[2 * kernel * dim];
            float[] lt = TensorUtil.Transpose(left, dim, kernel);
            float[] rt = TensorUtil.Transpose(right, dim, kernel);
            Array.Copy(lt, 0, scale, 0, lt.Length);
            Array.Copy(rt, 0, scale, lt.Length, rt.Length);
            return ZipformerFactory.CreateConv(
                TensorUtil.Linear(w, pn + ".in_proj", true, 2 * dim, dim),
                TensorUtil.Linear(w, pn + ".out_proj", true, dim, dim),
                TensorUtil.Transpose(w.Vec(pn + ".depthwise_conv.causal_conv.weight", dim * half), dim, half),
                w.Vec(pn + ".depthwise_conv.causal_conv.bias", dim),
                TensorUtil.Transpose(w.Vec(pn + ".depthwise_conv.chunkwise_conv.weight", dim * kernel), dim, kernel),
                w.Vec(pn + ".depthwise_conv.chunkwise_conv.bias", dim),
                scale, dim, kernel);
        }

        SelfAttn Sa(string name)
        {
            string pn = p + "." + name;
            Linear inp = TensorUtil.Linear(w, pn + ".in_proj", true, null, dim);
            Linear output = TensorUtil.Linear(w, pn + ".out_proj", true, dim, inp.N);
            return ZipformerFactory.CreateSa(inp, output, heads);
        }

        return ZipformerFactory.CreateLayer(
            attn,
            Ff("feed_forward1"), Ff("feed_forward2"), Ff("feed_forward3"),
            ZipformerFactory.CreateNonlin(
                TensorUtil.Linear(w, p + ".nonlin_attention.in_proj", true, 3 * hid, dim),
                TensorUtil.Linear(w, p + ".nonlin_attention.out_proj", true, dim, hid),
                hid),
            Sa("self_attn1"), Sa("self_attn2"),
            Conv("conv_module1"), Conv("conv_module2"),
            BiasNorm.Load(w, p + ".norm", dim),
            w.Vec(p + ".bypass.bypass_scale", dim),
            w.Vec(p + ".bypass_mid.bypass_scale", dim));
    }
}
