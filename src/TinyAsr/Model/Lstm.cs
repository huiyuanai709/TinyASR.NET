using TinyAsr.Kernels;

namespace TinyAsr.Model;

sealed class Lstm
{
    public Linear Ih { get; }
    public Linear Hh { get; }
    public Linear Proj { get; }
    public float Gate { get; }
    public int Hidden { get; }

    public Lstm(Linear ih, Linear hh, Linear proj, float gate, int hidden)
    {
        Ih = ih; Hh = hh; Proj = proj; Gate = gate; Hidden = hidden;
    }

    public void Step(float[] x, float[] h, float[] c)
    {
        int H = Hidden;
        float[] gates = Ih.ApplyPooled(x.AsSpan(0, Ih.K), 1);
        float[] hh = Hh.ApplyPooled(h.AsSpan(0, Hh.K), 1);
        SimdOps.AddScaled(gates.AsSpan(0, 4 * H), hh.AsSpan(0, 4 * H), 1f);
        SimdOps.SigmoidInPlace(gates.AsSpan(0, H));
        SimdOps.SigmoidInPlace(gates.AsSpan(H, H));
        SimdOps.TanhInPlace(gates.AsSpan(2 * H, H));
        SimdOps.SigmoidInPlace(gates.AsSpan(3 * H, H));
        for (int i = 0; i < H; i++)
            c[i] = gates[H + i] * c[i] + gates[i] * gates[2 * H + i];
        float[] ctBuf = BufPool.Rent(H);
        Span<float> ct = ctBuf.AsSpan(0, H);
        c.AsSpan(0, H).CopyTo(ct);
        SimdOps.TanhInPlace(ct);
        SimdOps.Multiply(h.AsSpan(0, H), gates.AsSpan(3 * H, H), ct);
        BufPool.Return(ctBuf);
        BufPool.Return(gates);
        BufPool.Return(hh);
    }
}

sealed class DecodingState
{
    public List<uint> Ctx { get; } = new();
    public float[] Out { get; set; } = [];
    public float[] H { get; set; } = [];
    public float[] C { get; set; } = [];
    public int Lang { get; set; }
    public int Skip { get; set; }
    public bool OutPooled { get; set; }
    public int Run { get; set; }

    DecodingState() { }

    public DecodingState(AsrModel m, int lang)
    {
        Lang = lang;
        for (int i = 0; i < m.ContextSize; i++) Ctx.Add(0);
        int n = m.LstmHidden;
        H = new float[n];
        C = new float[n];
        if (n > 0) m.LstmStepBlank(H, C);
        Out = m.InitDecoderOut(Ctx, H, lang);
        OutPooled = true;
    }

    public DecodingState Clone()
    {
        var c = new DecodingState
        {
            Lang = Lang,
            Skip = Skip,
            Run = Run,
            Out = (float[])Out.Clone(),
            H = (float[])H.Clone(),
            C = (float[])C.Clone(),
        };
        c.Ctx.AddRange(Ctx);
        return c;
    }
}
