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

    public void Step(ReadOnlySpan<float> x, float[] h, float[] c)
    {
        int H = Hidden;
        // Gate buffers live on the stack for the usual hidden sizes; rent only for unusually wide LSTMs.
        float[]? gatesRent = null, hhRent = null, ctRent = null;
        Span<float> gates = 4 * H <= 4096 ? stackalloc float[4 * H] : (gatesRent = BufPool.Rent(4 * H)).AsSpan(0, 4 * H);
        Span<float> hh = 4 * H <= 4096 ? stackalloc float[4 * H] : (hhRent = BufPool.Rent(4 * H)).AsSpan(0, 4 * H);
        Ih.ApplyInto(x.Slice(0, Ih.K), 1, gates);
        Hh.ApplyInto(h.AsSpan(0, Hh.K), 1, hh);
        SimdOps.AddScaled(gates, hh, 1f);
        SimdOps.SigmoidInPlace(gates.Slice(0, H));
        SimdOps.SigmoidInPlace(gates.Slice(H, H));
        SimdOps.TanhInPlace(gates.Slice(2 * H, H));
        SimdOps.SigmoidInPlace(gates.Slice(3 * H, H));
        // c = f * c + i * g ; h = o * tanh(c)
        Span<float> cs = c.AsSpan(0, H);
        for (int i = 0; i < H; i++)
            cs[i] = gates[H + i] * cs[i] + gates[i] * gates[2 * H + i];
        Span<float> ct = H <= 1024 ? stackalloc float[H] : (ctRent = BufPool.Rent(H)).AsSpan(0, H);
        cs.CopyTo(ct);
        SimdOps.TanhInPlace(ct);
        SimdOps.Multiply(h.AsSpan(0, H), gates.Slice(3 * H, H), ct);
        if (gatesRent is not null) BufPool.Return(gatesRent);
        if (hhRent is not null) BufPool.Return(hhRent);
        if (ctRent is not null) BufPool.Return(ctRent);
    }

    /// <summary>
    /// Batched LSTM step for <paramref name="batch"/> independent sequences (typically 2..4 in beam search).
    /// Reuses quantized weight panels across all sequences in the batch.
    /// </summary>
    public void StepBatch(ReadOnlySpan<float> xBatch, Span<float> hBatch, Span<float> cBatch, int batch)
    {
        if (batch <= 0) return;
        int H = Hidden;
        int stride4 = 4 * H;
        int total4 = batch * stride4;
        float[]? gatesRent = null, hhRent = null, ctRent = null;
        Span<float> gates = total4 <= 4096 ? stackalloc float[total4] : (gatesRent = BufPool.Rent(total4)).AsSpan(0, total4);
        Span<float> hh = total4 <= 4096 ? stackalloc float[total4] : (hhRent = BufPool.Rent(total4)).AsSpan(0, total4);
        Ih.ApplyInto(xBatch.Slice(0, batch * Ih.K), batch, gates);
        Hh.ApplyInto(hBatch.Slice(0, batch * Hh.K), batch, hh);
        SimdOps.AddScaled(gates, hh, 1f);
        Span<float> ct = H <= 1024 ? stackalloc float[H] : (ctRent = BufPool.Rent(H)).AsSpan(0, H);
        for (int b = 0; b < batch; b++)
        {
            Span<float> gb = gates.Slice(b * stride4, stride4);
            SimdOps.SigmoidInPlace(gb.Slice(0, H));
            SimdOps.SigmoidInPlace(gb.Slice(H, H));
            SimdOps.TanhInPlace(gb.Slice(2 * H, H));
            SimdOps.SigmoidInPlace(gb.Slice(3 * H, H));
            Span<float> cs = cBatch.Slice(b * H, H);
            for (int i = 0; i < H; i++)
                cs[i] = gb[H + i] * cs[i] + gb[i] * gb[2 * H + i];
            cs.CopyTo(ct);
            SimdOps.TanhInPlace(ct);
            SimdOps.Multiply(hBatch.Slice(b * H, H), gb.Slice(3 * H, H), ct);
        }
        if (gatesRent is not null) BufPool.Return(gatesRent);
        if (hhRent is not null) BufPool.Return(hhRent);
        if (ctRent is not null) BufPool.Return(ctRent);
    }

    /// <summary>Writes proj(h) into <paramref name="dst"/> without allocating.</summary>
    public void Project(float[] h, Span<float> dst) => Proj.ApplyInto(h.AsSpan(0, Proj.K), 1, dst);

    /// <summary>Batched projection for <paramref name="batch"/> hidden rows.</summary>
    public void ProjectBatch(ReadOnlySpan<float> hBatch, Span<float> dst, int batch)
        => Proj.ApplyInto(hBatch.Slice(0, batch * Proj.K), batch, dst.Slice(0, batch * Proj.N));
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
    /// <summary>Decoder-history trie node for this state within one beam search (0 = initial state).</summary>
    public int NodeId { get; set; }
    /// <summary>True when this object is owned by the decoder-history cache and must not be mutated.</summary>
    public bool Cached { get; set; }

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
            NodeId = NodeId,
            Out = (float[])Out.Clone(),
            H = (float[])H.Clone(),
            C = (float[])C.Clone(),
        };
        c.Ctx.AddRange(Ctx);
        return c;
    }
}
