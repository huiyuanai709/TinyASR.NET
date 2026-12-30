using System.IO.Compression;
using TinyAsr.Kernels;

namespace TinyAsr.Lid;

public enum LidMode { Fast, Exact }

public sealed partial class LidModel
{
    public const int SampleRate = 16000;
    internal const int Hop = 160;
    internal const int NFft = 400;
    internal const int NBins = NFft / 2 + 1;
    internal const int MaxSamples = 30 * SampleRate;
    internal const int MaxPos = MaxSamples / Hop / 2;

    readonly int _nMels, _d, _heads;
    readonly List<string> _langs;
    readonly List<int[]> _sisters;
    readonly float[] _melFilters;
    readonly LidFft _fft = new();
    readonly float[] _pos;
    readonly Linear _conv1, _conv2;
    readonly List<LidLayer> _layers;
    readonly float[] _lnOutW, _lnOutB, _pool, _poolB, _normW, _normB;
    readonly Linear _head;

    LidModel(int nMels, int d, int heads, List<string> langs, List<int[]> sisters, float[] melFilters, float[] pos,
        Linear conv1, Linear conv2, List<LidLayer> layers,
        float[] lnOutW, float[] lnOutB, float[] pool, float[] poolB, float[] normW, float[] normB, Linear head)
    {
        _nMels = nMels; _d = d; _heads = heads; _langs = langs; _sisters = sisters;
        _melFilters = melFilters; _pos = pos; _conv1 = conv1; _conv2 = conv2; _layers = layers;
        _lnOutW = lnOutW; _lnOutB = lnOutB; _pool = pool; _poolB = poolB; _normW = normW; _normB = normB; _head = head;
    }

    public IReadOnlyList<string> Languages => _langs;

    public static LidModel Load(string path)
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
        return FromBytes(bytes);
    }

    public static LidModel FromBytes(ReadOnlySpan<byte> buf)
    {
        var r = new Reader(buf);
        if (!r.Take(4).SequenceEqual("TLID"u8) || r.U32() != 1)
            throw new InvalidDataException("not a tinylid v1 model file");
        int nMels = r.U32(), d = r.U32(), heads = r.U32(), nLayers = r.U32(), nLangs = r.U32();
        if (heads == 0 || d % heads != 0 || d % 2 != 0 || nLayers > 64 || nMels is < 1 or > 1024 || d > 8192 || nLangs > 4096)
            throw new InvalidDataException("bad model header");
        int[] ffn = new int[nLayers];
        for (int i = 0; i < nLayers; i++)
        {
            ffn[i] = r.U32();
            if (ffn[i] > 65536) throw new InvalidDataException("bad model header");
        }
        var langs = new List<string>(nLangs);
        var sisterNames = new List<string[]>(nLangs);
        for (int i = 0; i < nLangs; i++)
        {
            int len = r.U8();
            string raw = System.Text.Encoding.UTF8.GetString(r.Take(len));
            int z = raw.IndexOf('\0');
            string code = z < 0 ? raw : raw[..z];
            string rest = z < 0 ? "" : raw[(z + 1)..];
            langs.Add(Renamed(code));
            sisterNames.Add(rest.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(Renamed).ToArray());
        }
        var sisters = ResolveSisters(langs, sisterNames);
        float[] melFilters = r.F32s(nMels * NBins);
        Linear conv1 = r.Linear(d, nMels * 3, true);
        Linear conv2 = r.Linear(d, d * 3, true);
        float qScale = 1f / MathF.Sqrt(d / heads);
        var layers = new List<LidLayer>(nLayers);
        foreach (int f in ffn)
        {
            layers.Add(new LidLayer
            {
                Ln1W = r.Vec(d), Ln1B = r.Vec(d),
                Qkv = r.LinearQkv(d, qScale),
                O = r.Linear(d, d, true),
                Ln2W = r.Vec(d), Ln2B = r.Vec(d),
                Fc1 = r.Linear(f, d, true),
                Fc2 = r.Linear(d, f, true),
            });
        }
        float[] lnOutW = r.Vec(d), lnOutB = r.Vec(d);
        float[] pool = r.Mat(1, d), poolB = r.Vec(1);
        float[] normW = r.Vec(d), normB = r.Vec(d);
        Linear head = r.Linear(nLangs, d, true);
        if (r.Pos != buf.Length) throw new InvalidDataException("trailing bytes in model file");
        return new LidModel(nMels, d, heads, langs, sisters, melFilters, Sinusoids(MaxPos, d),
            conv1, conv2, layers, lnOutW, lnOutB, pool, poolB, normW, normB, head);
    }
    static float[] Sinusoids(int len, int d)
    {
        int half = d / 2;
        double inc = Math.Log(10000.0) / (half - 1);
        float[] p = new float[len * d];
        for (int t = 0; t < len; t++)
            for (int i = 0; i < half; i++)
            {
                double ang = t * Math.Exp(-inc * i);
                p[t * d + i] = (float)Math.Sin(ang);
                p[t * d + half + i] = (float)Math.Cos(ang);
            }
        return p;
    }

    static string Renamed(string code) => code switch { "ckb" => "ku-Sorani", "kmr" => "ku-Kurmanji", _ => code };

    static readonly string[][] DefaultGroups =
    [
        ["uk", "ru", "be"], ["id", "ms"], ["bs", "hr", "sr"], ["cs", "sk"],
        ["da", "no", "nb", "nn"], ["hi", "ur", "mr"], ["bg", "mk"], ["zh", "yue"], ["th", "lo"],
    ];

    static List<int[]> ResolveSisters(List<string> langs, List<string[]> names)
    {
        int IndexOf(string c)
        {
            for (int i = 0; i < langs.Count; i++)
                if (string.Equals(langs[i], c, StringComparison.OrdinalIgnoreCase)) return i;
            return -1;
        }
        var outList = new List<int[]>(langs.Count);
        if (names.Any(n => n.Length > 0))
        {
            for (int i = 0; i < names.Count; i++)
            {
                var s = new List<int>();
                foreach (string c in names[i])
                {
                    int j = IndexOf(c);
                    if (j >= 0 && j != i) s.Add(j);
                }
                outList.Add(s.ToArray());
            }
            return outList;
        }
        for (int i = 0; i < langs.Count; i++) outList.Add([]);
        foreach (string[] g in DefaultGroups)
        {
            var members = g.Select(IndexOf).Where(j => j >= 0).ToList();
            foreach (int i in members)
                outList[i] = members.Where(j => j != i).ToArray();
        }
        return outList;
    }

    internal sealed class LidLayer
    {
        public float[] Ln1W = Array.Empty<float>(), Ln1B = Array.Empty<float>();
        public Linear Qkv = null!, O = null!, Fc1 = null!, Fc2 = null!;
        public float[] Ln2W = Array.Empty<float>(), Ln2B = Array.Empty<float>();
    }

    ref struct Reader
    {
        ReadOnlySpan<byte> _buf; int _pos;
        public Reader(ReadOnlySpan<byte> buf) { _buf = buf; _pos = 0; }
        public int Pos => _pos;
        public ReadOnlySpan<byte> Take(int n)
        {
            if (_pos + n > _buf.Length) throw new InvalidDataException("model file truncated");
            var s = _buf.Slice(_pos, n); _pos += n; return s;
        }
        public byte U8() => Take(1)[0];
        public int U32() => (int)System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(Take(4));
        public float[] F32s(int n)
        {
            var raw = Take(n * 4); float[] v = new float[n];
            for (int i = 0; i < n; i++)
                v[i] = BitConverter.Int32BitsToSingle(System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(raw.Slice(i * 4, 4)));
            return v;
        }
        public float[] Vec(int n) => Mat(n, 1);
        public float[] Mat(int rows, int cols)
        {
            int kind = U8();
            if (U32() != rows || U32() != cols) throw new InvalidDataException("unexpected tensor shape");
            int n = checked(rows * cols);
            if (kind == 0) return F32s(n);
            if (kind != 1) throw new InvalidDataException("unknown tensor kind");
            int group = U32();
            if (group == 0 || n % group != 0 || n % 2 != 0) throw new InvalidDataException("bad quantization group");
            float[] scales = new float[n / group];
            var sc = Take(n / group * 2);
            for (int i = 0; i < scales.Length; i++)
                scales[i] = F16ToF32(System.Buffers.Binary.BinaryPrimitives.ReadUInt16LittleEndian(sc.Slice(i * 2, 2)));
            var packed = Take(n / 2).ToArray();
            float[] data = new float[n];
            for (int i = 0; i < n; i++)
            {
                byte b = packed[i / 2];
                int nib = (i % 2 == 0) ? (b & 15) : (b >> 4);
                data[i] = (nib - 8) * scales[i / group];
            }
            return data;
        }
        public Linear Linear(int rows, int cols, bool bias)
        {
            float[] w = Mat(rows, cols);
            float[]? b = bias ? Vec(rows) : null;
            return new Linear(w, rows, cols, b);
        }
        public Linear LinearQkv(int d, float qScale)
        {
            float[] q = Mat(d, d); float[] qb = Vec(d);
            float[] k = Mat(d, d);
            float[] v = Mat(d, d); float[] vb = Vec(d);
            for (int i = 0; i < q.Length; i++) q[i] *= qScale;
            for (int i = 0; i < qb.Length; i++) qb[i] *= qScale;
            float[] w = new float[3 * d * d];
            Array.Copy(q, 0, w, 0, d * d);
            Array.Copy(k, 0, w, d * d, d * d);
            Array.Copy(v, 0, w, 2 * d * d, d * d);
            float[] bias = new float[3 * d];
            Array.Copy(qb, 0, bias, 0, d);
            Array.Copy(vb, 0, bias, 2 * d, d);
            return new Linear(w, 3 * d, d, bias);
        }
    }

    static float F16ToF32(ushort bits)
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
