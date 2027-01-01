using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;
using TinyAsr.Kernels;

namespace TinyAsr.Tzf;

public abstract class TensorStorage
{
    public abstract float[] AsFloat32(int[] shape);
}

public sealed class FloatTensor : TensorStorage
{
    public float[] Values { get; }
    public FloatTensor(float[] values) => Values = values;
    public override float[] AsFloat32(int[] shape) => Values;
}

public sealed class IntTensor : TensorStorage
{
    public byte Bits { get; }
    public int Group { get; }
    public int RowStride { get; }
    public byte[] Raw { get; }
    public float[] Scales { get; }
    public byte ScaleType { get; }

    public IntTensor(byte bits, int group, int rowStride, byte[] raw, float[] scales, byte scaleType)
    {
        Bits = bits;
        Group = group;
        RowStride = rowStride;
        Raw = raw;
        Scales = scales;
        ScaleType = scaleType;
    }

    public override float[] AsFloat32(int[] shape)
    {
        int rows = shape[0];
        int cols = 1;
        for (int i = 1; i < shape.Length; i++) cols *= shape[i];
        float[] values = new float[rows * cols];
        int ngFile = RowStride / Group;
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                int idx = r * RowStride + c;
                sbyte code;
                if (Bits == 8) code = unchecked((sbyte)Raw[idx]);
                else
                {
                    byte b = Raw[idx / 2];
                    int nib = (idx % 2 == 0) ? (b & 15) : (b >> 4);
                    code = (sbyte)(nib - 8);
                }
                values[r * cols + c] = code * Scales[r * ngFile + c / Group];
            }
        }
        return values;
    }

    public bool TryAsQuant(int[] shape, out QuantMatrix? quant)
    {
        quant = null;
        int rows = shape[0];
        int cols = 1;
        for (int i = 1; i < shape.Length; i++) cols *= shape[i];
        // Match tinyasr: keep integer Linear when groups tile the row in steps of 16.
        if (RowStride != cols || Group <= 0 || cols % Group != 0 || Group % 16 != 0)
            return false;
        quant = QuantMatrix.FromTzf(rows, cols, RowStride, Bits, Group, Raw, Scales);
        return true;
    }
}

/// <summary>TZF1–TZF7 model archive reader. Integer tensors stay packed until requested as float or QuantMatrix.</summary>
public sealed class TzfArchive
{
    public string Magic { get; }
    public IReadOnlyDictionary<string, int> Config { get; }
    public IReadOnlyDictionary<string, string> Text { get; }
    public IReadOnlyList<string> Pieces { get; }
    readonly Dictionary<string, TensorStorage> _tensors;
    readonly Dictionary<string, int[]> _shapes;

    TzfArchive(
        string magic,
        Dictionary<string, int> cfg,
        Dictionary<string, string> text,
        Dictionary<string, TensorStorage> tensors,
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
        byte[] bytes = TinyAsr.IO.DecompressedModelCache.ReadFile(path);
        if (path.EndsWith(".gz", StringComparison.OrdinalIgnoreCase))
            return LoadGzip(bytes);
        return Parse(bytes);
    }

    /// <summary>
    /// Loads a gzip-compressed TZF archive from memory (browser / download cache).
    /// Already-decompressed TZF bytes (no 1F 8B magic) are parsed directly.
    /// </summary>
    public static TzfArchive LoadGzip(ReadOnlySpan<byte> gzipBytes)
    {
        if (!TinyAsr.IO.GzipBytes.IsGzip(gzipBytes))
            return Parse(gzipBytes);
        byte[] bytes = TinyAsr.IO.GzipBytes.Decompress(gzipBytes);
        return ParseOwned(bytes);
    }

    /// <summary>
    /// Loads a gzip-compressed TZF archive from memory. Already-decompressed TZF bytes (no 1F 8B magic)
    /// are parsed directly from <paramref name="gzipBytes"/> without copying the archive.
    /// </summary>
    public static TzfArchive LoadGzip(byte[] gzipBytes)
    {
        ArgumentNullException.ThrowIfNull(gzipBytes);
        if (!TinyAsr.IO.GzipBytes.IsGzip(gzipBytes))
            return ParseOwned(gzipBytes);
        return ParseOwned(TinyAsr.IO.GzipBytes.Decompress(gzipBytes));
    }

    /// <summary>Loads raw or gzip TZF bytes. Gzip is detected by the 1F 8B magic.</summary>
    public static TzfArchive LoadBytes(ReadOnlySpan<byte> data)
    {
        if (!TinyAsr.IO.GzipBytes.IsGzip(data))
            return Parse(data);
        return ParseOwned(TinyAsr.IO.GzipBytes.Decompress(data, gzip: true));
    }

    /// <summary>Loads raw or gzip TZF bytes without copying the archive when it is not gzip.</summary>
    public static TzfArchive LoadBytes(byte[] data)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (!TinyAsr.IO.GzipBytes.IsGzip(data))
            return ParseOwned(data);
        return ParseOwned(TinyAsr.IO.GzipBytes.Decompress(data, gzip: true));
    }

    public static TzfArchive Parse(ReadOnlySpan<byte> data) => ParseCore(new Cursor(data.ToArray()));

    /// <summary>Parses an uncompressed TZF archive, reading directly from <paramref name="data"/> without copying it.</summary>
    static TzfArchive ParseOwned(byte[] data) => ParseCore(new Cursor(data));

    static TzfArchive ParseCore(Cursor r)
    {
        Span<byte> magicBuf = stackalloc byte[4];
        r.ReadExact(magicBuf);
        string magic = Encoding.ASCII.GetString(magicBuf);
        bool v2 = magic is "TZF2" or "TZF3" or "TZF4" or "TZF5" or "TZF6" or "TZF7";
        bool v3 = magic is "TZF3" or "TZF4" or "TZF5" or "TZF6" or "TZF7";
        if (magic is not ("TZF1" or "TZF2" or "TZF3" or "TZF4" or "TZF5" or "TZF6" or "TZF7"))
            throw new TzfException("not a tinyasr model file (TZF1–TZF7)");

        int nCfg = r.U32();
        var cfg = new Dictionary<string, int>(nCfg, StringComparer.Ordinal);
        for (int i = 0; i < nCfg; i++) cfg[r.Str()] = r.I32();

        var text = new Dictionary<string, string>(StringComparer.Ordinal);
        if (v3)
        {
            int nText = r.U32();
            for (int i = 0; i < nText; i++) text[r.Str()] = r.Str();
        }

        int nT = r.U32();
        var tensors = new Dictionary<string, TensorStorage>(nT, StringComparer.Ordinal);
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
            if (n > int.MaxValue) throw new TzfException("tensor too large");
            int count = (int)n;
            TensorStorage storage;
            if (!integer)
            {
                r.Align4();
                float[] values = new float[count];
                for (int i = 0; i < count; i++)
                    values[i] = BitConverter.Int32BitsToSingle(r.I32());
                storage = new FloatTensor(values);
            }
            else
            {
                byte bits = r.U8();
                int group = r.U32();
                byte st = r.U8();
                if (dims.Length == 0 || count == 0 || group == 0)
                    throw new TzfException("bad integer tensor");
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
                        scales[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(scaleRaw.AsSpan(i * 4, 4)));
                }
                storage = new IntTensor(bits, group, row, raw, scales, st);
            }
            tensors[name] = storage;
            shapes[name] = dims;
        }

        int nPieces = r.U32();
        var pieces = new List<string>(nPieces);
        for (int i = 0; i < nPieces; i++) pieces.Add(r.Str());
        return new TzfArchive(magic, cfg, text, tensors, shapes, pieces);
    }

    public bool Has(string name) => _tensors.ContainsKey(name);

    public int C(string key, int lo, int hi)
    {
        if (!Config.TryGetValue(key, out int v) || v < lo || v > hi)
            throw new TzfException($"setting '{key}' missing or out of range");
        return v;
    }

    public int COr(string key, int fallback) => Config.TryGetValue(key, out int v) ? v : fallback;

    public float[] Take(string name, out int[] shape)
    {
        if (!_tensors.Remove(name, out TensorStorage? data) || !_shapes.Remove(name, out shape!))
            throw new TzfException($"missing tensor '{name}'");
        return data.AsFloat32(shape);
    }

    public bool TryTakeQuant(string name, out QuantMatrix quant, out int[] shape)
    {
        quant = null!;
        shape = null!;
        if (!_tensors.TryGetValue(name, out TensorStorage? data) || !_shapes.TryGetValue(name, out shape!))
            return false;
        if (data is not IntTensor it || !it.TryAsQuant(shape, out QuantMatrix? q) || q is null)
            return false;
        _tensors.Remove(name);
        _shapes.Remove(name);
        quant = q;
        return true;
    }

    public float[] Get(string name, out int[] shape)
    {
        if (!_tensors.TryGetValue(name, out TensorStorage? data) || !_shapes.TryGetValue(name, out shape!))
            throw new TzfException($"missing tensor '{name}'");
        return data.AsFloat32(shape);
    }

    public IntTensor? GetInt(string name, out int[] shape)
    {
        shape = null!;
        if (!_tensors.TryGetValue(name, out TensorStorage? data) || !_shapes.TryGetValue(name, out shape!))
            return null;
        return data as IntTensor;
    }

    public float[] Vec(string name, int expected)
    {
        float[] v = Take(name, out int[] shape);
        int n = 1;
        foreach (int d in shape) n *= d;
        if (n != expected)
            throw new TzfException($"tensor '{name}' expected {expected} values, got {n}");
        return v;
    }

    public float Scalar(string name)
    {
        float[] v = Take(name, out _);
        if (v.Length != 1) throw new TzfException($"scalar '{name}' has length {v.Length}");
        return v[0];
    }

    sealed class Cursor
    {
        readonly byte[] _data;
        int _pos;
        public Cursor(byte[] data) => _data = data;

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
