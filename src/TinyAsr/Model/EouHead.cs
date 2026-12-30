using TinyAsr.Kernels;
using TinyAsr.Tzf;

namespace TinyAsr.Model;

/// <summary>Optional end-of-turn head (eou_head.*): P(speaker finished) from last encoder frames + decoder state.</summary>
sealed class EouHead
{
    public const int HeadK = 50;

    readonly Linear _e, _att, _d, _out0, _out2;
    readonly float[] _pos; // HeadK x hidden

    EouHead(Linear e, float[] pos, Linear att, Linear d, Linear out0, Linear out2)
    {
        _e = e; _pos = pos; _att = att; _d = d; _out0 = out0; _out2 = out2;
    }

    public static EouHead? TryLoad(TzfArchive w, int encDim, int decDim)
    {
        if (!w.Has("eou_head.e.0.weight")) return null;
        Linear e = TensorUtil.Linear(w, "eou_head.e.0", true, null, encDim);
        int hd = e.N;
        Linear d = TensorUtil.Linear(w, "eou_head.d.0", true, null, decDim);
        Linear out0 = TensorUtil.Linear(w, "eou_head.out.0", true, null, 2 * hd + d.N);
        float[] pos = w.Vec("eou_head.pos", HeadK * hd);
        Linear att = TensorUtil.Linear(w, "eou_head.att", true, 1, hd);
        Linear out2 = TensorUtil.Linear(w, "eou_head.out.2", true, null, out0.N);
        return new EouHead(e, pos, att, d, out0, out2);
    }

    /// <summary>enc: HeadK x encDim right-aligned; valid = real frames in the window.</summary>
    public float Prob(ReadOnlySpan<float> enc, int valid, ReadOnlySpan<float> dec)
    {
        int k = HeadK;
        valid = Math.Clamp(valid, 1, k);
        int d = enc.Length / k;
        float[] h = _e.Apply(enc.Slice((k - valid) * d), valid);
        GeluErf(h);
        int hd = h.Length / valid;
        for (int i = 0; i < valid; i++)
        {
            ReadOnlySpan<float> p = _pos.AsSpan((k - valid + i) * hd, hd);
            Span<float> row = h.AsSpan(i * hd, hd);
            for (int j = 0; j < hd; j++) row[j] += p[j];
        }
        float[] sc = _att.Apply(h, valid);
        float m = float.NegativeInfinity;
        for (int i = 0; i < valid; i++) if (sc[i] > m) m = sc[i];
        float[] wts = new float[valid];
        float z = 0;
        for (int i = 0; i < valid; i++) { wts[i] = MathF.Exp(sc[i] - m); z += wts[i]; }
        float[] x = new float[2 * hd + dec.Length];
        for (int i = 0; i < valid; i++)
            for (int j = 0; j < hd; j++)
                x[j] += wts[i] / z * h[i * hd + j];
        h.AsSpan((valid - 1) * hd, hd).CopyTo(x.AsSpan(hd, hd));
        float[] dd = _d.Apply(dec, 1);
        GeluErf(dd);
        dd.AsSpan().CopyTo(x.AsSpan(2 * hd));
        float[] y = _out0.Apply(x, 1);
        GeluErf(y);
        float logit = _out2.Apply(y, 1)[0];
        return 1f / (1f + MathF.Exp(-logit));
    }

    /// <summary>Exact GELU via erf (Abramowitz &amp; Stegun), matching eou_head training.</summary>
    static void GeluErf(Span<float> x)
    {
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            x[i] = 0.5f * v * (1f + Erf(v * 0.70710678118f));
        }
    }

    static float Erf(float x)
    {
        float ax = MathF.Abs(x);
        float t = 1f / (1f + 0.3275911f * ax);
        float y = 1f - (((((1.0614054f * t - 1.4531521f) * t) + 1.4214137f) * t - 0.28449674f) * t + 0.2548296f) * t * MathF.Exp(-x * x);
        return x < 0 ? -y : y;
    }
}
