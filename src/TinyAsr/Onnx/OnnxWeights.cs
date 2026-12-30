using System.Buffers.Binary;
using System.Text;

namespace TinyAsr.Onnx;

/// <summary>Minimal ONNX protobuf reader: collect initializer / Constant tensors by name (for Silero VAD).</summary>
public sealed class OnnxWeights
{
    readonly Dictionary<string, float[]> _f32 = new(StringComparer.Ordinal);

    public static OnnxWeights Parse(ReadOnlySpan<byte> model)
    {
        var g = new OnnxWeights();
        bool found = false;
        foreach (var (num, value) in Fields(model.ToArray()))
        {
            if (num == 7)
            {
                g.ParseGraph(value.Bytes.ToArray(), 0);
                found = true;
            }
        }
        if (!found) throw new InvalidDataException("not an ONNX model");
        return g;
    }

    public float[] Tensor(string name)
    {
        if (!_f32.TryGetValue(name, out float[]? v))
            throw new KeyNotFoundException(name);
        return v;
    }

    public bool TryTensor(string name, out float[] values) => _f32.TryGetValue(name, out values!);

    void ParseGraph(byte[] b, int depth)
    {
        if (depth > 8) throw new InvalidDataException("ONNX subgraphs too deep");
        foreach (var (num, value) in Fields(b))
        {
            if (num == 1) ParseNode(value.Bytes.ToArray(), depth);
            else if (num == 5)
            {
                var (name, data) = ParseTensor(value.Bytes.ToArray());
                if (data is not null) _f32[name] = data;
            }
        }
    }

    void ParseNode(byte[] b, int depth)
    {
        string op = "";
        string? output = null;
        float[]? constant = null;
        foreach (var (num, value) in Fields(b))
        {
            if (num == 2 && output is null) output = value.String;
            else if (num == 4) op = value.String;
            else if (num == 5)
            {
                foreach (var (an, av) in Fields(value.Bytes.ToArray()))
                {
                    if (an == 5)
                    {
                        var (_, data) = ParseTensor(av.Bytes.ToArray());
                        constant = data;
                    }
                    else if (an == 6) ParseGraph(av.Bytes.ToArray(), depth + 1);
                }
            }
        }
        if (op == "Constant" && constant is not null && output is not null)
            _f32[output] = constant;
    }

    static (string name, float[]? data) ParseTensor(byte[] b)
    {
        var dims = new List<long>();
        int ty = 0;
        string name = "";
        byte[]? raw = null;
        var floats = new List<float>();
        foreach (var (num, value) in Fields(b))
        {
            if (num == 1) value.AddInts(dims);
            else if (num == 2) ty = (int)value.Int;
            else if (num == 4) value.AddFloats(floats);
            else if (num == 8) name = value.String;
            else if (num == 9) raw = value.Bytes.ToArray();
        }
        long n = 1;
        foreach (long d in dims) n *= d;
        if (floats.Count > 0)
        {
            if (floats.Count != n) throw new InvalidDataException($"float count {floats.Count} != {n}");
            return (name, floats.ToArray());
        }
        if (ty != 1) return (name, null); // only float32 weights are kept for Silero
        if (raw is null) return (name, null);
        if (raw.Length < n * 4) throw new InvalidDataException("raw tensor truncated");
        float[] outArr = new float[n];
        for (int i = 0; i < n; i++)
            outArr[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i * 4, 4)));
        return (name, outArr);
    }

    readonly struct ProtoValue
    {
        public readonly byte Kind; // 0 varint, 1 bytes, 2 fixed32
        public readonly ulong Varint;
        public readonly ReadOnlyMemory<byte> Memory;
        public readonly uint Fixed32;
        public ProtoValue(ulong v) { Kind = 0; Varint = v; Memory = default; Fixed32 = 0; }
        public ProtoValue(ReadOnlyMemory<byte> b) { Kind = 1; Varint = 0; Memory = b; Fixed32 = 0; }
        public ProtoValue(uint f) { Kind = 2; Varint = 0; Memory = default; Fixed32 = f; }
        public ReadOnlySpan<byte> Bytes => Memory.Span;
        public string String => Encoding.UTF8.GetString(Bytes);
        public long Int => (long)Varint;
        public void AddInts(List<long> outList)
        {
            if (Kind == 0) outList.Add((long)Varint);
            else if (Kind == 1)
            {
                ReadOnlySpan<byte> b = Bytes;
                int p = 0;
                while (p < b.Length) outList.Add((long)ReadVarint(b, ref p));
            }
            else throw new InvalidDataException("unexpected field");
        }
        public void AddFloats(List<float> outList)
        {
            if (Kind == 2) outList.Add(BitConverter.UInt32BitsToSingle(Fixed32));
            else if (Kind == 1)
            {
                ReadOnlySpan<byte> b = Bytes;
                for (int i = 0; i + 4 <= b.Length; i += 4)
                    outList.Add(BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(b.Slice(i, 4))));
            }
            else throw new InvalidDataException("unexpected field");
        }
    }

    static IEnumerable<(ulong num, ProtoValue value)> Fields(byte[] buf)
    {
        int p = 0;
        while (p < buf.Length)
        {
            ulong key = ReadVarint(buf, ref p);
            ulong num = key >> 3;
            int wire = (int)(key & 7);
            ProtoValue value;
            if (wire == 0) value = new ProtoValue(ReadVarint(buf, ref p));
            else if (wire == 1) { p += 8; value = new ProtoValue(0UL); }
            else if (wire == 2)
            {
                int len = (int)ReadVarint(buf, ref p);
                value = new ProtoValue(buf.AsMemory(p, len));
                p += len;
            }
            else if (wire == 5)
            {
                uint f = BinaryPrimitives.ReadUInt32LittleEndian(buf.AsSpan(p, 4));
                p += 4;
                value = new ProtoValue(f);
            }
            else throw new InvalidDataException("bad wire type");
            yield return (num, value);
        }
    }

    static ulong ReadVarint(ReadOnlySpan<byte> b, ref int p)
    {
        ulong v = 0;
        for (int shift = 0; shift < 64; shift += 7)
        {
            if (p >= b.Length) throw new InvalidDataException("truncated");
            byte c = b[p++];
            v |= (ulong)(c & 0x7f) << shift;
            if ((c & 0x80) == 0) return v;
        }
        throw new InvalidDataException("bad varint");
    }
}
