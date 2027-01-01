using TinyAsr.Kernels;
using TinyAsr.Onnx;

namespace TinyAsr.Vad;

public sealed class VadState
{
    public float[] H { get; } = new float[128];
    public float[] C { get; } = new float[128];
    public float[] Ctx { get; } = new float[64];

    // Per-state scratch buffers to avoid ~10 heap allocations per 32 ms chunk.
    internal readonly float[] BufA = new float[64 + SileroVad.Chunk + 64];
    internal readonly float[] BufFrames = new float[4 * 256];
    internal readonly float[] BufSpec = new float[4 * 258];
    internal readonly float[] BufH0 = new float[4 * 129];
    internal readonly float[] BufH1 = new float[4 * 128];
    internal readonly float[] BufCol = new float[4 * 129 * 3];
    internal readonly float[] BufGi = new float[4 * 128];
    internal readonly float[] BufGh = new float[4 * 128];
}

/// <summary>Silero VAD v5/v6 16 kHz branch: speech probability per 512-sample chunk.</summary>
public sealed class SileroVad
{
    public const int Chunk = 512;
    const int Ctx = 64;
    const int H = 128;

    readonly Linear _basis; // 258 x 256
    readonly (Linear Conv, int Stride, int Cin, int Cout)[] _convs;
    readonly Linear _wIh, _wHh;
    readonly float[] _outW;
    readonly float _outB;

    SileroVad(Linear basis, (Linear, int, int, int)[] convs, Linear wIh, Linear wHh, float[] outW, float outB)
    {
        _basis = basis;
        _convs = convs;
        _wIh = wIh;
        _wHh = wHh;
        _outW = outW;
        _outB = outB;
    }

    public static SileroVad Load(string path)
    {
        byte[] bytes = TinyAsr.IO.DecompressedModelCache.ReadFile(path);
        if (path.EndsWith(".gz", StringComparison.OrdinalIgnoreCase))
            return LoadGzip(bytes);
        return FromOnnx(bytes);
    }

    /// <summary>Loads a gzip-compressed Silero ONNX model from memory. Already-decompressed bytes (no 1F 8B magic) are read directly.</summary>
    public static SileroVad LoadGzip(ReadOnlySpan<byte> gzipBytes)
        => FromOnnx(TinyAsr.IO.GzipBytes.IsGzip(gzipBytes) ? TinyAsr.IO.GzipBytes.Decompress(gzipBytes) : gzipBytes);

    /// <summary>Loads a gzip or already-decompressed Silero ONNX model from memory without copying uncompressed bytes.</summary>
    public static SileroVad LoadGzip(byte[] gzipBytes)
        => FromOnnx(TinyAsr.IO.GzipBytes.DecompressIfGzip(gzipBytes));

    public static SileroVad FromOnnx(ReadOnlySpan<byte> onnx)
    {
        OnnxWeights g = OnnxWeights.Parse(onnx);
        string pfx = g.TryTensor("16k/stft.forward_basis_buffer", out _) ? "16k/" : "If_0_then_branch__Inline_0__";
        float[] Wn(string name, int n)
        {
            float[] v = g.Tensor(pfx + name);
            if (v.Length != n) throw new InvalidDataException($"silero weight {name} size {v.Length} != {n}");
            return v;
        }
        var basis = new Linear(Wn("stft.forward_basis_buffer", 258 * 256), 258, 256, null);
        (int cin, int cout, int stride)[] specs = [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)];
        var convs = new (Linear, int, int, int)[specs.Length];
        for (int i = 0; i < specs.Length; i++)
        {
            var (cin, cout, stride) = specs[i];
            var lin = new Linear(
                Wn($"encoder.{i}.reparam_conv.weight", cout * cin * 3),
                cout,
                cin * 3,
                Wn($"encoder.{i}.reparam_conv.bias", cout));
            convs[i] = (lin, stride, cin, cout);
        }
        float[] bi = Wn("decoder.rnn.bias_ih", 4 * H);
        float[] bh = Wn("decoder.rnn.bias_hh", 4 * H);
        float[] b = new float[4 * H];
        for (int i = 0; i < b.Length; i++) b[i] = bi[i] + bh[i];
        return new SileroVad(
            basis,
            convs,
            new Linear(Wn("decoder.rnn.weight_ih", 4 * H * H), 4 * H, H, b),
            new Linear(Wn("decoder.rnn.weight_hh", 4 * H * H), 4 * H, H, null),
            Wn("decoder.decoder.2.weight", H),
            Wn("decoder.decoder.2.bias", 1)[0]);
    }

    public float Forward(VadState st, ReadOnlySpan<float> x)
    {
        if (x.Length != Chunk) throw new ArgumentException("expected 512 samples");
        const int n = Ctx + Chunk;
        float[] a = st.BufA;
        st.Ctx.AsSpan().CopyTo(a);
        x.CopyTo(a.AsSpan(Ctx));
        for (int i = 0; i < 64; i++) a[n + i] = a[n - 2 - i];
        x.Slice(Chunk - Ctx).CopyTo(st.Ctx);

        const int t = 4; // (640 - 256) / 128 + 1
        float[] frames = st.BufFrames;
        for (int i = 0; i < t; i++)
            Array.Copy(a, i * 128, frames, i * 256, 256);

        float[] spec = st.BufSpec;
        _basis.ApplyInto(frames, t, spec);
        float[] cur = st.BufH0;
        float[] nxt = st.BufH1;
        for (int i = 0; i < t; i++)
        {
            int so = i * 258;
            int ho = i * 129;
            for (int k = 0; k < 129; k++)
            {
                float re = spec[so + k];
                float im = spec[so + 129 + k];
                cur[ho + k] = MathF.Sqrt(re * re + im * im);
            }
        }

        int framesN = t, ch = 129;
        float[] col = st.BufCol;
        foreach (var (conv, stride, cin, cout) in _convs)
        {
            int outT = (framesN - 1) / stride + 1;
            int colLen = outT * cin * 3;
            Im2ColInto(cur, framesN, ch, outT, stride, col.AsSpan(0, colLen));
            int outLen = outT * cout;
            conv.ApplyInto(col.AsSpan(0, colLen), outT, nxt.AsSpan(0, outLen));
            for (int i = 0; i < outLen; i++)
                if (nxt[i] < 0f) nxt[i] = 0f;
            (cur, nxt) = (nxt, cur);
            framesN = outT;
            ch = cout;
        }

        float[] gi = st.BufGi;
        float[] gh = st.BufGh;
        _wIh.ApplyInto(cur.AsSpan(0, H), 1, gi);
        _wHh.ApplyInto(st.H, 1, gh);
        for (int j = 0; j < H; j++)
        {
            float iG = Acts.Sigmoid(gi[j] + gh[j]);
            float fG = Acts.Sigmoid(gi[H + j] + gh[H + j]);
            float cG = MathF.Tanh(gi[2 * H + j] + gh[2 * H + j]);
            float oG = Acts.Sigmoid(gi[3 * H + j] + gh[3 * H + j]);
            st.C[j] = fG * st.C[j] + iG * cG;
            st.H[j] = oG * MathF.Tanh(st.C[j]);
        }
        float z = _outB;
        for (int j = 0; j < H; j++)
        {
            float hv = st.H[j];
            if (hv > 0f) z += hv * _outW[j];
        }
        return Acts.Sigmoid(z);
    }

    static void Im2ColInto(float[] x, int frames, int ch, int outFrames, int stride, Span<float> col)
    {
        col.Clear();
        for (int t = 0; t < outFrames; t++)
        {
            int tBase = t * ch * 3;
            for (int j = 0; j < 3; j++)
            {
                int src = t * stride + j - 1;
                if (src < 0 || src >= frames) continue;
                int sBase = src * ch;
                for (int i = 0; i < ch; i++)
                    col[tBase + i * 3 + j] = x[sBase + i];
            }
        }
    }
}
