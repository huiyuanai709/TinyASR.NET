using System.IO.Compression;
using System.Text;
using System.Text.Json;
using TinyAsr.Kernels;

namespace TinyAsr.Par;

/// <summary>TPAR4 paragraph / line-break model (tinypar): 0=space, 1=\n, 2=\n\n.</summary>
public sealed partial class TinyPar
{
    public const int MinParaChars = 300;
    internal const int NumBuckets = 8192;
    internal const int EmbDim = 64;
    internal const int LangEmbDim = 16;
    internal const int NScalars = 15;
    internal const int InDim = EmbDim * 3 + NScalars + LangEmbDim;
    internal const int DModel = 160;
    internal const int NHeads = 4;
    internal const int HeadDim = DModel / NHeads;
    internal const int FfnDim = 320;
    internal const int NLayers = 4;
    public const int MaxPos = 64;
    public const int MinBlockSents = 2;
    public const int MinBlockChars = 180;
    public const float BalancedTauPp = 0.50f;

    readonly List<string> _langList;
    readonly float _tauPp, _tauNl;
    readonly byte[] _embQ4;
    readonly float[] _embSc;
    readonly float[] _langEmb;
    readonly Linear _inW;
    readonly float[] _inNw, _inNb, _posEmb;
    readonly List<ParLayer> _layers;
    readonly float[] _hNw, _hNb;
    readonly Linear _h1W, _h3W;

    TinyPar(
        List<string> langList, float tauPp, float tauNl, byte[] embQ4, float[] embSc, float[] langEmb,
        Linear inW, float[] inNw, float[] inNb, float[] posEmb, List<ParLayer> layers,
        float[] hNw, float[] hNb, Linear h1W, Linear h3W)
    {
        _langList = langList; _tauPp = tauPp; _tauNl = tauNl;
        _embQ4 = embQ4; _embSc = embSc; _langEmb = langEmb;
        _inW = inW; _inNw = inNw; _inNb = inNb; _posEmb = posEmb;
        _layers = layers; _hNw = hNw; _hNb = hNb; _h1W = h1W; _h3W = h3W;
    }

    public float TauPp => _tauPp;
    public float TauNl => _tauNl;
    public IReadOnlyList<string> Languages => _langList;

    public static TinyPar Load(string path)
    {
        byte[] bytes = TinyAsr.IO.DecompressedModelCache.ReadFile(path);
        if (path.EndsWith(".gz", StringComparison.OrdinalIgnoreCase))
            return LoadGzip(bytes);
        return FromBytes(bytes);
    }

    /// <summary>Loads a gzip-compressed tinypar model from memory.</summary>
    /// <summary>Loads a gzip-compressed tinypar model from memory. Already-decompressed bytes (no 1F 8B magic) are read directly.</summary>
    public static TinyPar LoadGzip(ReadOnlySpan<byte> gzipBytes)
        => FromBytes(TinyAsr.IO.GzipBytes.IsGzip(gzipBytes) ? TinyAsr.IO.GzipBytes.Decompress(gzipBytes) : gzipBytes);

    /// <summary>Loads a gzip or already-decompressed tinypar model from memory without copying uncompressed bytes.</summary>
    public static TinyPar LoadGzip(byte[] gzipBytes)
        => FromBytes(TinyAsr.IO.GzipBytes.DecompressIfGzip(gzipBytes));

    public static TinyPar FromBytes(ReadOnlySpan<byte> data)
    {
        if (data.Length < 12 || !data[..8].SequenceEqual("TPAR4\0\0\0"u8))
            throw new InvalidDataException("not a TPAR4 paragraph model");
        int hlen = (int)System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(8, 4));
        if (hlen > data.Length - 12 || hlen > 1024 * 1024)
            throw new InvalidDataException("truncated or oversized TPAR4 header");
        string hdr = Encoding.UTF8.GetString(data.Slice(12, hlen));
        using var doc = JsonDocument.Parse(hdr);
        var root = doc.RootElement;
        var meta = root.TryGetProperty("meta", out var m) ? m : root;
        var langs = new List<string>();
        foreach (var el in meta.GetProperty("lang_list").EnumerateArray())
            langs.Add(el.GetString()!);
        if (langs.Count is 0 or > 512) throw new InvalidDataException("invalid TPAR4 lang_list");
        float tauPp = meta.TryGetProperty("tau_pp", out var tpp) ? tpp.GetSingle() : 0.34f;
        float tauNl = meta.TryGetProperty("tau_nl", out var tnl) ? tnl.GetSingle() : 0.45f;
        if (!float.IsFinite(tauPp) || !float.IsFinite(tauNl)) throw new InvalidDataException("non-finite TPAR4 thresholds");
        tauPp = Math.Clamp(tauPp, 0.05f, 0.95f);
        tauNl = Math.Clamp(tauNl, 0.05f, 0.95f);

        var specs = new List<TensorSpec>();
        foreach (var t in root.GetProperty("tensors").EnumerateArray())
        {
            string name = t.GetProperty("name").GetString()!;
            string dtype = t.GetProperty("dtype").GetString()!;
            int numel = 1;
            foreach (var d in t.GetProperty("shape").EnumerateArray())
                numel = checked(numel * d.GetInt32());
            bool isQ4 = dtype == "q4g64";
            specs.Add(new TensorSpec(
                name, isQ4, numel,
                isQ4 ? t.GetProperty("n_packed").GetInt32() : 0,
                isQ4 ? t.GetProperty("n_scales").GetInt32() : 0,
                isQ4 ? 0 : t.GetProperty("n_bytes").GetInt32()));
        }

        int off = 12 + hlen;
        byte[]? embQ4 = null;
        float[]? embSc = null;
        var map = new Dictionary<string, float[]>(StringComparer.Ordinal);
        foreach (var sp in specs)
        {
            if (sp.Numel is 0 or > 2_000_000) throw new InvalidDataException("invalid TPAR4 tensor numel");
            if (sp.Name == "emb.weight" && sp.IsQ4 && sp.Numel == NumBuckets * EmbDim)
            {
                if (off + sp.NPacked + sp.NScales > data.Length || sp.NPacked != NumBuckets * 32 || sp.NScales != NumBuckets * 2)
                    throw new InvalidDataException("truncated TPAR4 emb tensor");
                embQ4 = data.Slice(off, sp.NPacked).ToArray();
                var scBytes = data.Slice(off + sp.NPacked, sp.NScales);
                embSc = new float[NumBuckets];
                for (int g = 0; g < NumBuckets; g++)
                {
                    float v = F16ToF32(System.Buffers.Binary.BinaryPrimitives.ReadUInt16LittleEndian(scBytes.Slice(2 * g, 2)));
                    if (!float.IsFinite(v)) throw new InvalidDataException("non-finite TPAR4 emb scale");
                    embSc[g] = v;
                }
                off += sp.NPacked + sp.NScales;
                continue;
            }
            float[] vals;
            if (sp.IsQ4)
            {
                int end = off + sp.NPacked + sp.NScales;
                int needGroups = (sp.Numel + 63) / 64;
                int needPacked = (sp.Numel + 1) / 2;
                if (end > data.Length || sp.NPacked < needPacked || sp.NScales % 2 != 0 || sp.NScales / 2 < needGroups)
                    throw new InvalidDataException("truncated TPAR4 q4 tensor");
                var packed = data.Slice(off, sp.NPacked);
                var scBytes = data.Slice(off + sp.NPacked, sp.NScales);
                off = end;
                int nGroups = sp.NScales / 2;
                float[] scales = new float[nGroups];
                for (int g = 0; g < nGroups; g++)
                {
                    float v = F16ToF32(System.Buffers.Binary.BinaryPrimitives.ReadUInt16LittleEndian(scBytes.Slice(2 * g, 2)));
                    if (!float.IsFinite(v)) throw new InvalidDataException("non-finite TPAR4 scale");
                    scales[g] = v;
                }
                vals = new float[sp.Numel];
                int idx = 0;
                for (int bi = 0; bi < packed.Length && idx < sp.Numel; bi++)
                {
                    byte b = packed[bi];
                    vals[idx] = ((b & 0x0f) - 8) * scales[idx / 64];
                    idx++;
                    if (idx >= sp.Numel) break;
                    vals[idx] = ((b >> 4) - 8) * scales[idx / 64];
                    idx++;
                }
            }
            else
            {
                int expect = checked(sp.Numel * 2);
                if (off + sp.NBytes > data.Length || sp.NBytes != expect)
                    throw new InvalidDataException("truncated TPAR4 f16 tensor");
                var raw = data.Slice(off, sp.NBytes);
                off += sp.NBytes;
                vals = new float[sp.Numel];
                for (int i = 0; i < sp.Numel; i++)
                {
                    float v = F16ToF32(System.Buffers.Binary.BinaryPrimitives.ReadUInt16LittleEndian(raw.Slice(2 * i, 2)));
                    if (!float.IsFinite(v)) throw new InvalidDataException("non-finite TPAR4 f16 weight");
                    vals[i] = v;
                }
            }
            map[sp.Name] = vals;
        }

        float[] Take(string name, int expect)
        {
            if (!map.Remove(name, out float[]? v) || v.Length != expect)
                throw new InvalidDataException("missing/bad TPAR4 tensor " + name);
            return v;
        }
        Linear Lin(string wName, string bName, int n, int k)
            => new Linear(Take(wName, n * k), n, k, Take(bName, n));

        if (embQ4 is null || embSc is null) throw new InvalidDataException("missing TPAR4 emb.weight");
        float[] langEmb = Take("lang_emb.weight", langs.Count * LangEmbDim);
        Linear inW = Lin("in_proj.0.weight", "in_proj.0.bias", DModel, InDim);
        float[] inNw = Take("in_proj.1.weight", DModel);
        float[] inNb = Take("in_proj.1.bias", DModel);
        float[] posEmb = Take("pos_emb.weight", MaxPos * DModel);
        var layers = new List<ParLayer>(NLayers);
        for (int l = 0; l < NLayers; l++)
        {
            string p = "encoder.layers." + l;
            layers.Add(new ParLayer
            {
                Qkv = Lin(p + ".self_attn.in_proj_weight", p + ".self_attn.in_proj_bias", 3 * DModel, DModel),
                Out = Lin(p + ".self_attn.out_proj.weight", p + ".self_attn.out_proj.bias", DModel, DModel),
                Ff1 = Lin(p + ".linear1.weight", p + ".linear1.bias", FfnDim, DModel),
                Ff2 = Lin(p + ".linear2.weight", p + ".linear2.bias", DModel, FfnDim),
                N1W = Take(p + ".norm1.weight", DModel), N1B = Take(p + ".norm1.bias", DModel),
                N2W = Take(p + ".norm2.weight", DModel), N2B = Take(p + ".norm2.bias", DModel),
            });
        }
        float[] hNw = Take("head.0.weight", 2 * DModel);
        float[] hNb = Take("head.0.bias", 2 * DModel);
        Linear h1 = Lin("head.1.weight", "head.1.bias", DModel, 2 * DModel);
        Linear h3 = Lin("head.3.weight", "head.3.bias", 3, DModel);

        return new TinyPar(langs, tauPp, tauNl, embQ4, embSc, langEmb, inW, inNw, inNb, posEmb, layers, hNw, hNb, h1, h3);
    }

    public int LangId(string code)
    {
        int dash = code.IndexOfAny(['-', '_']);
        string baseTag = dash < 0 ? code : code[..dash];
        for (int i = 0; i < _langList.Count; i++)
            if (string.Equals(_langList[i], baseTag, StringComparison.OrdinalIgnoreCase))
                return i;
        return 0;
    }

    record TensorSpec(string Name, bool IsQ4, int Numel, int NPacked, int NScales, int NBytes);

    internal sealed class ParLayer
    {
        public Linear Qkv = null!, Out = null!, Ff1 = null!, Ff2 = null!;
        public float[] N1W = Array.Empty<float>(), N1B = Array.Empty<float>();
        public float[] N2W = Array.Empty<float>(), N2B = Array.Empty<float>();
    }

    internal static float F16ToF32(ushort bits)
    {
        uint sign = (uint)(bits >> 15) << 31;
        uint exp = (uint)((bits >> 10) & 0x1f);
        uint mant = (uint)(bits & 0x3ff);
        if (exp == 0)
        {
            if (mant == 0) return BitConverter.UInt32BitsToSingle(sign);
            int e = -14;
            while ((mant & 0x400) == 0) { mant <<= 1; e--; }
            mant &= 0x3ff;
            return BitConverter.UInt32BitsToSingle(sign | ((uint)(e + 127) << 23) | (mant << 13));
        }
        if (exp == 31) return BitConverter.UInt32BitsToSingle(sign | 0x7f800000u | (mant << 13));
        return BitConverter.UInt32BitsToSingle(sign | ((exp + 112) << 23) | (mant << 13));
    }
}
