using System.Text;
using TinyAsr.Kernels;

namespace TinyAsr.Par;

public sealed partial class TinyPar
{
    /// <summary>Predict [p0,p1,p2] for each sentence (break BEFORE sentence i).</summary>
    public List<float[]> PredictProbs(IReadOnlyList<string> sents, IReadOnlyList<float?> pauses, string langCode)
    {
        int n = sents.Count;
        if (n == 0) return new List<float[]>();
        int lid = LangId(langCode);
        ReadOnlySpan<float> lEmb = _langEmb.AsSpan(lid * LangEmbDim, LangEmbDim);

        var cSets = new HashSet<string>[n];
        var wSets = new HashSet<string>[n];
        for (int i = 0; i < n; i++)
        {
            cSets[i] = LexicalSet(sents[i]);
            wSets[i] = WordSet(sents[i]);
        }

        float[] feats = new float[n * InDim];
        for (int i = 0; i < n; i++)
        {
            string s = sents[i];
            var chars = s.ToCharArray(); // Unicode code units; fine for BMP-heavy ASR text
            // Use rune-aware length via StringInfo for char counts matching Rust chars()
            int clen = 0;
            foreach (var _ in s.EnumerateRunes()) clen++;
            string head = TakeRunes(s, 24);
            string body = TakeRunes(s, 220);
            string tail = clen > 20 ? TakeLastRunes(s, 20) : s;

            Span<float> feat = feats.AsSpan(i * InDim, InDim);
            EmbedBag(head, feat[..EmbDim]);
            EmbedBag(body, feat.Slice(EmbDim, EmbDim));
            EmbedBag(tail, feat.Slice(2 * EmbDim, EmbDim));

            float wlen = s.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length;
            Rune lastCh = default, firstCh = default;
            bool hasLast = false, hasFirst = false;
            foreach (var r in s.EnumerateRunes())
            {
                if (!hasFirst) { firstCh = r; hasFirst = true; }
                lastCh = r; hasLast = true;
            }
            if (!hasLast) { lastCh = new Rune(' '); firstCh = new Rune(' '); }

            float simPrev1 = i > 0 ? Jaccard(cSets[i - 1], cSets[i]) : 0f;
            float simPrev2;
            if (i >= 2)
            {
                var u = new HashSet<string>(cSets[i - 1]);
                u.UnionWith(cSets[i - 2]);
                simPrev2 = Jaccard(u, cSets[i]);
            }
            else simPrev2 = i == 1 ? simPrev1 : 0f;
            float simPrev3 = 0f;
            if (i > 0)
            {
                var u = new HashSet<string>();
                for (int k = Math.Max(0, i - 3); k < i; k++) u.UnionWith(cSets[k]);
                simPrev3 = Jaccard(u, cSets[i]);
            }
            float simNext1 = i + 1 < n ? Jaccard(cSets[i], cSets[i + 1]) : 0f;
            float wsimPrev = i > 0 ? Jaccard(wSets[i - 1], wSets[i]) : 0f;

            float pauseVal = 0f, hasPause = 0f;
            if (i > 0 && i < pauses.Count && pauses[i] is float sec)
            {
                pauseVal = Math.Clamp(sec, 0f, 4f) / 4f;
                hasPause = 1f;
            }

            Span<float> sc = feat.Slice(3 * EmbDim, NScalars);
            sc[0] = MathF.Log(1f + clen) / 5f;
            sc[1] = MathF.Log(1f + wlen) / 4f;
            sc[2] = lastCh.Value is '?' or '\u061F' or '\uFF1F' ? 1f : 0f;
            sc[3] = lastCh.Value is '!' or '\uFF01' ? 1f : 0f;
            sc[4] = lastCh.Value == ':' ? 1f : 0f;
            sc[5] = s.EndsWith("...", StringComparison.Ordinal) || s.EndsWith('\u2026') ? 1f : 0f;
            sc[6] = chars.Any(c => c is >= '0' and <= '9') ? 1f : 0f;
            sc[7] = firstCh.Value is '"' or '\'' or '\u00AB' or '\u201C' or '\u2014' or '-' ? 1f : 0f;
            sc[8] = simPrev1; sc[9] = simPrev2; sc[10] = simPrev3; sc[11] = simNext1; sc[12] = wsimPrev;
            sc[13] = pauseVal; sc[14] = hasPause;
            lEmb.CopyTo(feat.Slice(3 * EmbDim + NScalars, LangEmbDim));
        }

        float[] linIn = _inW.Apply(feats, n);
        float[] h = new float[n * DModel];
        for (int i = 0; i < n; i++)
        {
            Span<float> dst = h.AsSpan(i * DModel, DModel);
            LayerNormRow(linIn.AsSpan(i * DModel, DModel), _inNw, _inNb, dst);
            int pos = Math.Min(i, MaxPos - 1);
            ReadOnlySpan<float> pe = _posEmb.AsSpan(pos * DModel, DModel);
            for (int d = 0; d < DModel; d++)
                dst[d] = Gelu(dst[d]) + pe[d];
        }

        float[] normBuf = new float[n * DModel];
        float[] qkv = new float[n * 3 * DModel];
        float[] attnOut = new float[n * DModel];
        float[] projBuf = new float[n * DModel];
        float[] ffMid = new float[n * FfnDim];
        float[] scores = new float[n];
        float invSqrtHd = 1f / MathF.Sqrt(HeadDim);

        foreach (ParLayer layer in _layers)
        {
            for (int i = 0; i < n; i++)
                LayerNormRow(h.AsSpan(i * DModel, DModel), layer.N1W, layer.N1B, normBuf.AsSpan(i * DModel, DModel));
            layer.Qkv.ApplyInto(normBuf, n, qkv);

            Array.Clear(attnOut);
            for (int head = 0; head < NHeads; head++)
            {
                int ho = head * HeadDim;
                for (int i = 0; i < n; i++)
                {
                    ReadOnlySpan<float> qi = qkv.AsSpan(i * 3 * DModel + ho, HeadDim);
                    float mx = float.NegativeInfinity;
                    for (int j = 0; j < n; j++)
                    {
                        ReadOnlySpan<float> kj = qkv.AsSpan(j * 3 * DModel + DModel + ho, HeadDim);
                        float dot = 0;
                        for (int d = 0; d < HeadDim; d++) dot += qi[d] * kj[d];
                        float scv = dot * invSqrtHd;
                        scores[j] = scv;
                        if (scv > mx) mx = scv;
                    }
                    float sum = 0;
                    for (int j = 0; j < n; j++)
                    {
                        float w = MathF.Exp(scores[j] - mx);
                        scores[j] = w;
                        sum += w;
                    }
                    float invSum = 1f / sum;
                    Span<float> dst = attnOut.AsSpan(i * DModel + ho, HeadDim);
                    for (int j = 0; j < n; j++)
                    {
                        float w = scores[j] * invSum;
                        ReadOnlySpan<float> vj = qkv.AsSpan(j * 3 * DModel + 2 * DModel + ho, HeadDim);
                        for (int d = 0; d < HeadDim; d++) dst[d] += w * vj[d];
                    }
                }
            }
            layer.Out.ApplyInto(attnOut, n, projBuf);
            for (int k = 0; k < h.Length; k++) h[k] += projBuf[k];

            for (int i = 0; i < n; i++)
                LayerNormRow(h.AsSpan(i * DModel, DModel), layer.N2W, layer.N2B, normBuf.AsSpan(i * DModel, DModel));
            layer.Ff1.ApplyInto(normBuf, n, ffMid);
            for (int k = 0; k < ffMid.Length; k++) ffMid[k] = Gelu(ffMid[k]);
            layer.Ff2.ApplyInto(ffMid, n, projBuf);
            for (int k = 0; k < h.Length; k++) h[k] += projBuf[k];
        }

        float[] pairsN = new float[n * 2 * DModel];
        float[] pairTmp = new float[2 * DModel];
        for (int i = 0; i < n; i++)
        {
            int prev = Math.Max(0, i - 1);
            h.AsSpan(prev * DModel, DModel).CopyTo(pairTmp.AsSpan(0, DModel));
            h.AsSpan(i * DModel, DModel).CopyTo(pairTmp.AsSpan(DModel, DModel));
            LayerNormRow(pairTmp, _hNw, _hNb, pairsN.AsSpan(i * 2 * DModel, 2 * DModel));
        }
        float[] h1 = _h1W.Apply(pairsN, n);
        for (int k = 0; k < h1.Length; k++) h1[k] = Gelu(h1[k]);
        float[] logits = _h3W.Apply(h1, n);

        var probs = new List<float[]>(n);
        for (int i = 0; i < n; i++)
        {
            float l0 = logits[i * 3], l1 = logits[i * 3 + 1], l2 = logits[i * 3 + 2];
            float mx = MathF.Max(l0, MathF.Max(l1, l2));
            float e0 = MathF.Exp(l0 - mx), e1 = MathF.Exp(l1 - mx), e2 = MathF.Exp(l2 - mx);
            float inv = 1f / (e0 + e1 + e2);
            probs.Add([e0 * inv, e1 * inv, e2 * inv]);
        }
        return probs;
    }

    void AccumEmbRow(int bucket, Span<float> output)
    {
        float sc = _embSc[bucket];
        ReadOnlySpan<byte> row = _embQ4.AsSpan(bucket * 32, 32);
        for (int j = 0; j < 32; j++)
        {
            byte b = row[j];
            output[2 * j] += ((b & 0x0f) - 8) * sc;
            output[2 * j + 1] += ((b >> 4) - 8) * sc;
        }
    }

    void EmbedBag(string s, Span<float> output)
    {
        output.Clear();
        string lower = s.Trim().ToLowerInvariant();
        string padded = " " + lower + " ";
        var chars = padded.EnumerateRunes().ToArray();
        int ngram = chars.Any(c => IsCjk(c.Value)) ? 2 : 3;
        if (chars.Length < ngram)
        {
            AccumEmbRow((int)(Fnv1a32(Encoding.UTF8.GetBytes(padded)) % NumBuckets), output);
            return;
        }
        int count = 0;
        var sb = new StringBuilder(16);
        for (int i = 0; i <= chars.Length - ngram; i++)
        {
            sb.Clear();
            for (int k = 0; k < ngram; k++) sb.Append(chars[i + k].ToString());
            AccumEmbRow((int)(Fnv1a32(Encoding.UTF8.GetBytes(sb.ToString())) % NumBuckets), output);
            count++;
        }
        if (count > 0)
        {
            float inv = 1f / count;
            for (int i = 0; i < output.Length; i++) output[i] *= inv;
        }
    }

    static uint Fnv1a32(ReadOnlySpan<byte> bytes)
    {
        uint h = 2166136261;
        foreach (byte b in bytes) { h ^= b; h *= 16777619; }
        return h;
    }

    internal static bool IsCjk(int cp) =>
        cp is (>= 0x3040 and <= 0x30FF) or (>= 0x3400 and <= 0x4DBF) or (>= 0x4E00 and <= 0x9FFF) or (>= 0xAC00 and <= 0xD7AF);

    static string TakeRunes(string s, int n)
    {
        var sb = new StringBuilder();
        int c = 0;
        foreach (var r in s.EnumerateRunes())
        {
            if (c >= n) break;
            sb.Append(r.ToString());
            c++;
        }
        return sb.ToString();
    }

    static string TakeLastRunes(string s, int n)
    {
        var list = s.EnumerateRunes().ToList();
        if (list.Count <= n) return s;
        var sb = new StringBuilder();
        for (int i = list.Count - n; i < list.Count; i++) sb.Append(list[i].ToString());
        return sb.ToString();
    }

    internal static HashSet<string> LexicalSet(string s)
    {
        string lower = s.Trim().ToLowerInvariant();
        var chars = lower.EnumerateRunes().Take(220).ToArray();
        int n = chars.Any(c => IsCjk(c.Value)) ? 2 : 4;
        var set = new HashSet<string>(StringComparer.Ordinal);
        if (chars.Length < n)
        {
            if (lower.Length > 0) set.Add(lower);
            return set;
        }
        var sb = new StringBuilder();
        for (int i = 0; i <= chars.Length - n; i++)
        {
            sb.Clear();
            for (int k = 0; k < n; k++) sb.Append(chars[i + k].ToString());
            set.Add(sb.ToString());
        }
        return set;
    }

    internal static HashSet<string> WordSet(string s)
    {
        var set = new HashSet<string>(StringComparer.Ordinal);
        var cur = new StringBuilder();
        foreach (var r in s.ToLowerInvariant().EnumerateRunes())
        {
            if (Rune.IsLetterOrDigit(r) || r.Value == '_')
                cur.Append(r.ToString());
            else if (cur.Length > 0)
            {
                string tok = cur.ToString();
                cur.Clear();
                if (tok.EnumerateRunes().Count() >= 3) set.Add(tok);
            }
        }
        if (cur.Length > 0)
        {
            string tok = cur.ToString();
            if (tok.EnumerateRunes().Count() >= 3) set.Add(tok);
        }
        return set;
    }

    internal static float Jaccard(HashSet<string> a, HashSet<string> b)
    {
        if (a.Count == 0 || b.Count == 0) return 0f;
        int inter = a.Count(b.Contains);
        return inter / (float)(a.Count + b.Count - inter);
    }

    static float Gelu(float x) => 0.5f * x * (1f + MathF.Tanh(0.7978845608f * (x + 0.044715f * x * x * x)));

    static void LayerNormRow(ReadOnlySpan<float> x, float[] w, float[] b, Span<float> output)
    {
        int d = x.Length;
        float mean = 0;
        for (int i = 0; i < d; i++) mean += x[i];
        mean /= d;
        float var = 0;
        for (int i = 0; i < d; i++) { float t = x[i] - mean; var += t * t; }
        float inv = 1f / MathF.Sqrt(var / d + 1e-5f);
        for (int i = 0; i < d; i++) output[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}
