using System.IO.Compression;
using TinyAsr.Kernels;
using TinyAsr.Onnx;

namespace TinyAsr.Vad;

public sealed class VadState
{
    public float[] H { get; } = new float[128];
    public float[] C { get; } = new float[128];
    public float[] Ctx { get; } = new float[64];
}

/// <summary>Silero VAD v5/v6 16 kHz branch: speech probability per 512-sample chunk.</summary>
public sealed class SileroVad
{
    public const int Chunk = 512;
    const int Ctx = 64;
    const int H = 128;

    readonly float[] _basis; // 258 x 256 row-major
    readonly List<(float[] W, float[] B, int Stride, int Cin, int Cout)> _convs = new();
    readonly float[] _wIh, _wHh, _b, _outW;
    readonly float _outB;

    SileroVad(float[] basis, List<(float[], float[], int, int, int)> convs, float[] wIh, float[] wHh, float[] b, float[] outW, float outB)
    {
        _basis = basis;
        _convs = convs;
        _wIh = wIh;
        _wHh = wHh;
        _b = b;
        _outW = outW;
        _outB = outB;
    }

    public static SileroVad Load(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        if (path.EndsWith(".gz", StringComparison.OrdinalIgnoreCase))
        {
            using var ms = new MemoryStream(bytes);
            using var gz = new GZipStream(ms, CompressionMode.Decompress);
            using var outMs = new MemoryStream();
            gz.CopyTo(outMs);
            bytes = outMs.ToArray();
        }
        return FromOnnx(bytes);
    }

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
        float[] basis = Wn("stft.forward_basis_buffer", 258 * 256);
        var convs = new List<(float[], float[], int, int, int)>();
        (int cin, int cout, int stride)[] specs = [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)];
        for (int i = 0; i < specs.Length; i++)
        {
            var (cin, cout, stride) = specs[i];
            convs.Add((Wn($"encoder.{i}.reparam_conv.weight", cout * cin * 3), Wn($"encoder.{i}.reparam_conv.bias", cout), stride, cin, cout));
        }
        float[] bi = Wn("decoder.rnn.bias_ih", 4 * H);
        float[] bh = Wn("decoder.rnn.bias_hh", 4 * H);
        float[] b = new float[4 * H];
        for (int i = 0; i < b.Length; i++) b[i] = bi[i] + bh[i];
        return new SileroVad(
            basis,
            convs,
            Wn("decoder.rnn.weight_ih", 4 * H * H),
            Wn("decoder.rnn.weight_hh", 4 * H * H),
            b,
            Wn("decoder.decoder.2.weight", H),
            Wn("decoder.decoder.2.bias", 1)[0]);
    }

    public float Forward(VadState st, ReadOnlySpan<float> x)
    {
        if (x.Length != Chunk) throw new ArgumentException("expected 512 samples");
        int n = Ctx + Chunk;
        float[] a = new float[n + 64];
        st.Ctx.AsSpan().CopyTo(a);
        x.CopyTo(a.AsSpan(Ctx));
        for (int i = 0; i < 64; i++) a[n + i] = a[n - 2 - i];
        x.Slice(Chunk - Ctx).CopyTo(st.Ctx);

        int t = (a.Length - 256) / 128 + 1;
        float[] frames = new float[t * 256];
        for (int i = 0; i < t; i++)
            Array.Copy(a, i * 128, frames, i * 256, 256);

        float[] spec = MatMul(frames, t, _basis, 258, 256, null);
        float[] h = new float[t * 129];
        for (int i = 0; i < t; i++)
            for (int k = 0; k < 129; k++)
            {
                float re = spec[i * 258 + k];
                float im = spec[i * 258 + 129 + k];
                h[i * 129 + k] = MathF.Sqrt(re * re + im * im);
            }
        int framesN = t, ch = 129;
        foreach (var (w, b, stride, cin, cout) in _convs)
        {
            int outT = (framesN - 1) / stride + 1;
            float[] col = Im2Col(h, framesN, ch, outT, stride);
            h = MatMul(col, outT, w, cout, cin * 3, b);
            for (int i = 0; i < h.Length; i++) h[i] = MathF.Max(h[i], 0);
            framesN = outT;
            ch = cout;
        }

        float[] gi = MatMul(h.AsSpan(0, H).ToArray(), 1, _wIh, 4 * H, H, _b);
        float[] gh = MatMul(st.H, 1, _wHh, 4 * H, H, null);
        for (int j = 0; j < H; j++)
        {
            float G(int k) => gi[k * H + j] + gh[k * H + j];
            float iG = Acts.Sigmoid(G(0));
            float fG = Acts.Sigmoid(G(1));
            float cG = MathF.Tanh(G(2));
            float oG = Acts.Sigmoid(G(3));
            st.C[j] = fG * st.C[j] + iG * cG;
            st.H[j] = oG * MathF.Tanh(st.C[j]);
        }
        float z = _outB;
        for (int j = 0; j < H; j++) z += MathF.Max(st.H[j], 0) * _outW[j];
        return Acts.Sigmoid(z);
    }

    static float[] Im2Col(float[] x, int frames, int ch, int outFrames, int stride)
    {
        float[] col = new float[outFrames * ch * 3];
        for (int t = 0; t < outFrames; t++)
        {
            for (int j = 0; j < 3; j++)
            {
                int src = t * stride + j - 1;
                if (src < 0 || src >= frames) continue;
                for (int i = 0; i < ch; i++)
                    col[t * ch * 3 + i * 3 + j] = x[src * ch + i];
            }
        }
        return col;
    }

    static float[] MatMul(float[] a, int m, float[] bRows, int n, int k, float[]? bias)
    {
        float[] y = new float[m * n];
        Gemm.MultiplyAT(a, bRows, y, m, k, n, bias);
        return y;
    }
}
