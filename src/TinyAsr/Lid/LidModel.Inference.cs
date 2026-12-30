using TinyAsr.Kernels;

namespace TinyAsr.Lid;

public sealed partial class LidModel
{
    public float[] Predict(float[] audio, LidMode mode = LidMode.Fast)
    {
        int n = Math.Min(audio.Length, MaxSamples);
        int padded = mode == LidMode.Exact
            ? MaxSamples
            : Math.Max(1, (n + 2 * Hop - 1) / (2 * Hop)) * 2 * Hop;
        float[] x = new float[padded];
        Array.Copy(audio, 0, x, 0, n);
        float[] mel = LogMel(x);
        int valid = Math.Clamp(n / (2 * Hop), 1, padded / (2 * Hop));
        return Classify(mel, padded / Hop, valid);
    }

    public List<(string Lang, float Prob)> Top(float[] probs, int n)
    {
        int len = Math.Min(probs.Length, _langs.Count);
        int k = Math.Min(n, len);
        var best = new List<int>(k + 1);
        for (int i = 0; i < len; i++)
        {
            float p = probs[i];
            if (best.Count < k || p > probs[best[^1]])
            {
                int pos = best.FindIndex(j => p > probs[j]);
                if (pos < 0) pos = best.Count;
                best.Insert(pos, i);
                if (best.Count > k) best.RemoveAt(best.Count - 1);
            }
        }
        return best.Select(i => (_langs[i], probs[i])).ToList();
    }

    public (string Lang, float Prob)? Detect(float[] audio, IEnumerable<string> candidates)
    {
        string[] cand = candidates.ToArray();
        float[] probs = Restrict(Predict(audio, LidMode.Fast), cand);
        int best = -1; float bp = float.NegativeInfinity;
        for (int i = 0; i < Math.Min(probs.Length, _langs.Count); i++)
        {
            bool ok = cand.Length == 0
                ? _langs[i] != "other" && _langs[i] != "nospeech"
                : cand.Any(c => Allows(c, _langs[i]));
            if (!ok) continue;
            if (probs[i] > bp) { bp = probs[i]; best = i; }
        }
        if (best < 0) return null;
        string lang = _langs[best];
        string? listed = cand.FirstOrDefault(c => Allows(c, lang));
        string code = listed is not null && listed.Length >= lang.Length ? listed : lang;
        return (code, probs[best]);
    }

    public float[] Restrict(float[] probs, string[] allowed)
    {
        int n = Math.Min(probs.Length, _langs.Count);
        bool[] ok = new bool[n];
        for (int i = 0; i < n; i++) ok[i] = allowed.Any(a => Allows(a, _langs[i]));
        if (!ok.Any(b => b)) return (float[])probs.Clone();
        int other = _langs.FindIndex(l => l == "other");
        if (other >= n) other = -1;
        float[] output = new float[probs.Length];
        for (int i = 0; i < n; i++)
        {
            if (ok[i] || i == other) { output[i] += probs[i]; continue; }
            int best = -1; float bp = float.NegativeInfinity;
            foreach (int j in _sisters[i])
                if (j < n && ok[j] && probs[j] > bp) { bp = probs[j]; best = j; }
            int dest = best >= 0 ? best : other;
            if (dest >= 0) output[dest] += probs[i];
        }
        float sum = output.Sum();
        if (sum > 0) for (int i = 0; i < output.Length; i++) output[i] /= sum;
        return output;
    }

    static string BaseTag(string code)
    {
        int i = code.IndexOfAny(['-', '_']);
        return i < 0 ? code : code[..i];
    }

    static bool Allows(string allowed, string lang)
    {
        if (string.Equals(allowed, lang, StringComparison.OrdinalIgnoreCase)) return true;
        if (string.Equals(BaseTag(allowed), lang, StringComparison.OrdinalIgnoreCase)) return true;
        return BaseTag(allowed).Length == allowed.Length && string.Equals(allowed, BaseTag(lang), StringComparison.OrdinalIgnoreCase);
    }

    float[] LogMel(float[] audio)
    {
        int frames = audio.Length / Hop;
        long last = audio.Length - 1;
        float[] power = new float[frames * NBins];
        float[] win = new float[NFft];
        for (int t = 0; t < frames; t++)
        {
            long start = (long)t * Hop - NFft / 2;
            if (start >= 0 && start + NFft <= audio.Length)
                Array.Copy(audio, (int)start, win, 0, NFft);
            else
            {
                for (int k = 0; k < NFft; k++)
                {
                    long i = start + k;
                    if (i < 0) i = -i;
                    if (i > last) i = 2 * last - i;
                    win[k] = audio[(int)Math.Clamp(i, 0, last)];
                }
            }
            _fft.Power(win, power.AsSpan(t * NBins, NBins));
        }
        float[] mel = new float[frames * _nMels];
        Gemm.MultiplyAT(power, _melFilters, mel, frames, NBins, _nMels, null);
        float log10e = MathF.Log10(MathF.E);
        float max = float.NegativeInfinity;
        for (int i = 0; i < mel.Length; i++)
        {
            mel[i] = MathF.Log(MathF.Max(mel[i], 1e-10f)) * log10e;
            if (mel[i] > max) max = mel[i];
        }
        for (int i = 0; i < mel.Length; i++)
            mel[i] = (MathF.Max(mel[i], max - 8f) + 4f) / 4f;
        return mel;
    }

    float[] Classify(float[] mel, int frames, int valid)
    {
        int d = _d;
        float[] col = Im2Col(mel, frames, _nMels, frames, 1);
        float[] h = _conv1.Apply(col, frames);
        GeluInPlace(h);
        int t = frames / 2;
        col = Im2Col(h, frames, d, t, 2);
        float[] x = _conv2.Apply(col, t);
        GeluInPlace(x);
        for (int i = 0; i < x.Length && i < _pos.Length; i++) x[i] += _pos[i];
        for (int li = 0; li < _layers.Count; li++)
        {
            int rows = li + 1 == _layers.Count ? valid : t;
            x = Layer(x, t, rows, _layers[li]);
        }
        LayerNorm(x, d, _lnOutW, _lnOutB);
        float[] score = new float[valid];
        for (int i = 0; i < valid; i++)
        {
            float s = _poolB[0];
            for (int c = 0; c < d; c++) s += x[i * d + c] * _pool[c];
            score[i] = s;
        }
        SoftmaxInPlace(score);
        float[] pooled = new float[d];
        for (int i = 0; i < valid; i++)
            for (int c = 0; c < d; c++) pooled[c] += score[i] * x[i * d + c];
        LayerNorm(pooled, d, _normW, _normB);
        float[] probs = _head.Apply(pooled, 1);
        SoftmaxInPlace(probs);
        return probs;
    }

    float[] Layer(float[] x, int t, int rows, LidLayer l)
    {
        int d = _d, heads = _heads, dh = d / heads;
        float[] h = (float[])x.Clone();
        LayerNorm(h, d, l.Ln1W, l.Ln1B);
        float[] qkv = l.Qkv.Apply(h, t);
        float[] ctx = new float[rows * d];
        for (int hd = 0; hd < heads; hd++)
        {
            int col0 = hd * dh;
            float[] qh = new float[rows * dh];
            for (int i = 0; i < rows; i++)
                Array.Copy(qkv, i * 3 * d + col0, qh, i * dh, dh);
            float[] att = new float[rows * t];
            for (int i = 0; i < rows; i++)
            {
                for (int j = 0; j < t; j++)
                {
                    float sum = 0;
                    int kBase = j * 3 * d + d + col0;
                    for (int c = 0; c < dh; c++) sum += qh[i * dh + c] * qkv[kBase + c];
                    att[i * t + j] = sum;
                }
                SoftmaxInPlace(att.AsSpan(i * t, t));
            }
            for (int i = 0; i < rows; i++)
            {
                for (int c = 0; c < dh; c++)
                {
                    float sum = 0;
                    for (int j = 0; j < t; j++)
                        sum += att[i * t + j] * qkv[j * 3 * d + 2 * d + col0 + c];
                    ctx[i * d + col0 + c] = sum;
                }
            }
        }
        float[] y = new float[rows * d];
        Array.Copy(x, 0, y, 0, rows * d);
        float[] o = l.O.Apply(ctx, rows);
        for (int i = 0; i < y.Length; i++) y[i] += o[i];
        h = (float[])y.Clone();
        LayerNorm(h, d, l.Ln2W, l.Ln2B);
        float[] f = l.Fc1.Apply(h, rows);
        GeluInPlace(f);
        o = l.Fc2.Apply(f, rows);
        for (int i = 0; i < y.Length; i++) y[i] += o[i];
        return y;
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

    static void GeluInPlace(Span<float> x)
    {
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            x[i] = 0.5f * v * (1f + MathF.Tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
        }
    }

    static void SoftmaxInPlace(Span<float> x)
    {
        float m = float.NegativeInfinity;
        for (int i = 0; i < x.Length; i++) if (x[i] > m) m = x[i];
        float s = 0;
        for (int i = 0; i < x.Length; i++) { x[i] = MathF.Exp(x[i] - m); s += x[i]; }
        if (s > 0) for (int i = 0; i < x.Length; i++) x[i] /= s;
    }

    static void LayerNorm(Span<float> x, int d, float[] w, float[] b)
    {
        int rows = x.Length / d;
        for (int r = 0; r < rows; r++)
        {
            Span<float> row = x.Slice(r * d, d);
            float mean = 0;
            for (int i = 0; i < d; i++) mean += row[i];
            mean /= d;
            float var = 0;
            for (int i = 0; i < d; i++) { float z = row[i] - mean; var += z * z; }
            float inv = 1f / MathF.Sqrt(var / d + 1e-5f);
            for (int i = 0; i < d; i++) row[i] = (row[i] - mean) * inv * w[i] + b[i];
        }
    }
}
