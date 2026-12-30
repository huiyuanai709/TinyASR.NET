using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;

namespace TinyAsr.Tzf;

/// <summary>TZF1–TZF7 model archive reader. Integer weights are dequantized to float32 at load for correctness.</summary>
public sealed class TzfArchive
{
    public string Magic { get; }
    public IReadOnlyDictionary<string, int> Config { get; }
    public IReadOnlyDictionary<string, string> Text { get; }
    public IReadOnlyList<string> Pieces { get; }
    readonly Dictionary<string, float[]> _tensors;
    readonly Dictionary<string, int[]> _shapes;

    TzfArchive(
        string magic,
        Dictionary<string, int> cfg,
        Dictionary<string, string> text,
        Dictionary<string, float[]> tensors,
        Dictionary<string, int[]> shapes,
        List<string> pieces)
    {
        Magic = magic;
        Config = cfg;
        Text = text;
        _tensors = tensors;
        _shapes = shapes;
        Pieces = pieces;
    }

    public static TzfArchive Load(string path)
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
        return Parse(bytes);
    }

    public static TzfArchive Parse(ReadOnlySpan<byte> data)
    {
        var r = new Cursor(data);
        Span<byte> magicBuf = stackalloc byte[4];
        r.ReadExact(magicBuf);
        string magic = Encoding.ASCII.GetString(magicBuf);
        bool v2 = magic is "TZF2" or "TZF3" or "TZF4" or "TZF5" or "TZF6" or "TZF7";
        bool v3 = magic is "TZF3" or "TZF4" or "TZF5" or "TZF6" or "TZF7";
        if (magic is not ("TZF1" or "TZF2" or "TZF3" or "TZF4" or "TZF5" or "TZF6" or "TZF7"))
        {
            throw new TzfException("not a tinyasr model file (TZF1–TZF7)");
        }

        int nCfg = r.U32();
        var cfg = new Dictionary<string, int>(nCfg, StringComparer.Ordinal);
        for (int i = 0; i < nCfg; i++)
        {
            cfg[r.Str()] = r.I32();
        }

        var text = new Dictionary<string, string>(StringComparer.Ordinal);
        if (v3)
        {
            int nText = r.U32();
            for (int i = 0; i < nText; i++)
            {
                text[r.Str()] = r.Str();
            }
        }

        int nT = r.U32();
        var tensors = new Dictionary<string, float[]>(nT, StringComparer.Ordinal);
        var shapes = new Dictionary<string, int[]>(nT, StringComparer.Ordinal);
        for (int ti = 0; ti < nT; ti++)
        {
            string name = r.Str();
            bool integer = v2 && r.U8() == 1;
            int nd = r.U8();
            var dims = new int[nd];
            long n = 1;
            for (int d = 0; d < nd; d++)
            {
                dims[d] = r.U32();
                n *= dims[d];
            }
            if (n > int.MaxValue)
            {
                throw new TzfException("tensor too large");
            }
            int count = (int)n;
            float[] values;
            if (!integer)
            {
                r.Align4();
                values = new float[count];
                for (int i = 0; i < count; i++)
                {
                    values[i] = BitConverter.Int32BitsToSingle(r.I32());
                }
            }
            else
            {
                byte bits = r.U8();
                int group = r.U32();
                byte st = r.U8();
                if (dims.Length == 0 || count == 0 || group == 0)
                {
                    throw new TzfException("bad integer tensor");
                }
                r.Align4();
                int rows = dims[0];
                int cols = count / rows;
                int row = ((cols + group - 1) / group) * group;
                int total = rows * row;
                int rawLen = bits == 8 ? total : (total + 1) / 2;
                byte[] raw = r.ReadBytes(rawLen);
                r.Align4();
                int ns = total / group;
                int scaleBytes = ns * (st == 1 ? 2 : 4);
                byte[] scaleRaw = r.ReadBytes(scaleBytes);
                float[] scales = new float[ns];
                if (st == 1)
                {
                    for (int i = 0; i < ns; i++)
                    {
                        short h = BinaryPrimitives.ReadInt16LittleEndian(scaleRaw.AsSpan(i * 2, 2));
                        scales[i] = (float)BitConverter.Int16BitsToHalf(h);
                    }
                }
                else
                {
                    for (int i = 0; i < ns; i++)
                    {
                        scales[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(scaleRaw.AsSpan(i * 4, 4)));
                    }
                }
                // Dequantize to dense float32 of the logical shape (rows x cols), ignoring row padding beyond cols.
                values = new float[count];
                for (int rowI = 0; rowI < rows; rowI++)
                {
                    for (int c = 0; c < cols; c++)
                    {
                        int idx = rowI * row + c;
                        sbyte code;
                        if (bits == 8)
                        {
                            code = unchecked((sbyte)raw[idx]);
                        }
                        else
                        {
                            byte b = raw[idx / 2];
                            int nib = (idx % 2 == 0) ? (b & 15) : (b >> 4);
                            code = (sbyte)(nib - 8);
                        }
                        float scale = scales[rowI * (row / group) + c / group];
                        values[rowI * cols + c] = code * scale;
                    }
                }
            }
            tensors[name] = values;
            shapes[name] = dims;
        }

        int nPieces = r.U32();
        var pieces = new List<string>(nPieces);
        for (int i = 0; i < nPieces; i++)
        {
            pieces.Add(r.Str());
        }

        return new TzfArchive(magic, cfg, text, tensors, shapes, pieces);
    }

    public bool Has(string name) => _tensors.ContainsKey(name);

    public int C(string key, int lo, int hi)
    {
        if (!Config.TryGetValue(key, out int v) || v < lo || v > hi)
        {
            throw new TzfException($"setting '{key}' missing or out of range");
        }
        return v;
    }

    public int COr(string key, int fallback) => Config.TryGetValue(key, out int v) ? v : fallback;

    public float[] Take(string name, out int[] shape)
    {
        if (!_tensors.Remove(name, out float[]? data) || !_shapes.Remove(name, out shape!))
        {
            throw new TzfException($"missing tensor '{name}'");
        }
        return data;
    }

    public float[] Get(string name, out int[] shape)
    {
        if (!_tensors.TryGetValue(name, out float[]? data) || !_shapes.TryGetValue(name, out shape!))
        {
            throw new TzfException($"missing tensor '{name}'");
        }
        return data;
    }

    public float[] Vec(string name, int expected)
    {
        float[] v = Take(name, out int[] shape);
        int n = 1;
        foreach (int d in shape) n *= d;
        if (n != expected)
        {
            throw new TzfException($"tensor '{name}' expected {expected} values, got {n}");
        }
        return v;
    }

    public float Scalar(string name)
    {
        float[] v = Take(name, out _);
        if (v.Length != 1)
        {
            throw new TzfException($"scalar '{name}' has length {v.Length}");
        }
        return v[0];
    }

    sealed class Cursor
    {
        readonly byte[] _data;
        int _pos;

        public Cursor(ReadOnlySpan<byte> data)
        {
            _data = data.ToArray();
        }

        public void ReadExact(Span<byte> dst)
        {
            if (_pos + dst.Length > _data.Length) throw new TzfException("truncated model file");
            _data.AsSpan(_pos, dst.Length).CopyTo(dst);
            _pos += dst.Length;
        }

        public byte[] ReadBytes(int n)
        {
            if (_pos + n > _data.Length) throw new TzfException("truncated model file");
            byte[] b = _data.AsSpan(_pos, n).ToArray();
            _pos += n;
            return b;
        }

        public void Align4()
        {
            int pad = (4 - (_pos % 4)) % 4;
            if (pad != 0)
            {
                if (_pos + pad > _data.Length) throw new TzfException("truncated model file");
                _pos += pad;
            }
        }

        public byte U8()
        {
            if (_pos >= _data.Length) throw new TzfException("truncated model file");
            return _data[_pos++];
        }

        public int U16()
        {
            if (_pos + 2 > _data.Length) throw new TzfException("truncated model file");
            int v = BinaryPrimitives.ReadUInt16LittleEndian(_data.AsSpan(_pos, 2));
            _pos += 2;
            return v;
        }

        public int U32()
        {
            if (_pos + 4 > _data.Length) throw new TzfException("truncated model file");
            int v = unchecked((int)BinaryPrimitives.ReadUInt32LittleEndian(_data.AsSpan(_pos, 4)));
            _pos += 4;
            return v;
        }

        public int I32()
        {
            if (_pos + 4 > _data.Length) throw new TzfException("truncated model file");
            int v = BinaryPrimitives.ReadInt32LittleEndian(_data.AsSpan(_pos, 4));
            _pos += 4;
            return v;
        }

        public string Str()
        {
            int n = U16();
            if (_pos + n > _data.Length) throw new TzfException("truncated model file");
            string s = Encoding.UTF8.GetString(_data, _pos, n);
            _pos += n;
            return s;
        }
    }
}
