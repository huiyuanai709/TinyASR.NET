using TinyAsr.Tzf;

namespace TinyAsr.Kernels;

public static class TensorUtil
{
    public static Linear Linear(TzfArchive w, string key, bool bias, int? n, int k)
    {
        string wname = key + ".weight";
        if (w.TryTakeQuant(wname, out QuantMatrix quant, out int[] qshape))
        {
            int rows = qshape[0];
            int cols = Product(qshape, 1);
            if (rows == 0 || (n is int nn && nn != rows) || cols != k || quant.K != k)
                throw new TzfException($"quant linear '{key}' shape mismatch");
            float[]? qb = bias ? w.Vec(key + ".bias", quant.N) : null;
            return new Linear(quant, qb);
        }

        float[] weight = w.Take(wname, out int[] shape);
        int rows2 = shape[0];
        int cols2 = Product(shape, 1);
        if (rows2 == 0 || (n is int n2 && n2 != rows2) || cols2 != k)
            throw new TzfException($"linear '{key}' shape mismatch: got [{string.Join(',', shape)}] want n={n} k={k}");
        float[]? b = bias ? w.Vec(key + ".bias", rows2) : null;
        return new Linear(weight, rows2, k, b);
    }

    public static Linear ConvLinear(TzfArchive w, string key, int cout, int cin)
    {
        int kk = 9 * cin;
        float[]? b = w.Vec(key + ".bias", cout);
        string wname = key + ".weight";

        if (w.TryTakeQuant(wname, out QuantMatrix quant, out int[] qshape))
        {
            if (qshape[0] != cout || Product(qshape, 1) != kk || quant.Group != kk)
            {
                float[] densed = quant.Materialize();
                float[] permQ = new float[cout * kk];
                for (int i = 0; i < cout * kk; i++)
                {
                    int p = i % kk;
                    int j = i / kk;
                    int src = (p % cin) * 9 + p / cin;
                    permQ[i] = densed[j * kk + src];
                }
                return new Linear(permQ, cout, kk, b);
            }
            QuantMatrix permuted = quant.PermuteColumns(p => (p % cin) * 9 + p / cin);
            return new Linear(permuted, b);
        }

        float[] weight = w.Take(wname, out int[] shape);
        if (shape[0] != cout || Product(shape, 1) != kk)
            throw new TzfException($"conv '{key}' shape mismatch");
        float[] perm = new float[cout * kk];
        for (int i = 0; i < cout * kk; i++)
        {
            int p = i % kk;
            int j = i / kk;
            int src = (p % cin) * 9 + p / cin;
            perm[i] = weight[j * kk + src];
        }
        return new Linear(perm, cout, kk, b);
    }

    public static int Product(int[] shape, int from)
    {
        int n = 1;
        for (int i = from; i < shape.Length; i++) n *= shape[i];
        return n;
    }

    public static float[] Transpose(float[] x, int rows, int cols)
    {
        float[] t = new float[rows * cols];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                t[c * rows + r] = x[r * cols + c];
        return t;
    }

    public static void Add(Span<float> x, ReadOnlySpan<float> y)
    {
        for (int i = 0; i < x.Length; i++) x[i] += y[i];
    }

    public static void Bypass(ReadOnlySpan<float> orig, Span<float> x, ReadOnlySpan<float> scale)
    {
        int d = scale.Length;
        for (int i = 0; i < x.Length; i++)
        {
            float o = orig[i];
            x[i] = o + (x[i] - o) * scale[i % d];
        }
    }

    public static float[] Softmax(ReadOnlySpan<float> b)
    {
        float m = float.NegativeInfinity;
        for (int i = 0; i < b.Length; i++) if (b[i] > m) m = b[i];
        float[] e = new float[b.Length];
        float s = 0;
        for (int i = 0; i < b.Length; i++)
        {
            e[i] = MathF.Exp(b[i] - m);
            s += e[i];
        }
        for (int i = 0; i < e.Length; i++) e[i] /= s;
        return e;
    }
}

public sealed class BiasNorm
{
    readonly float[] _bias;
    readonly float _scale;

    public BiasNorm(float[] bias, float scale)
    {
        _bias = bias;
        _scale = scale;
    }

    public static BiasNorm Load(TzfArchive w, string key, int dim)
    {
        float[] bias = w.Vec(key + ".bias", dim);
        float logScale = w.Scalar(key + ".log_scale");
        return new BiasNorm(bias, MathF.Exp(logScale));
    }

    public void Apply(Span<float> x)
    {
        int dim = _bias.Length;
        int t = x.Length / dim;
        for (int i = 0; i < t; i++)
        {
            Span<float> row = x.Slice(i * dim, dim);
            double sum = 0;
            for (int c = 0; c < dim; c++)
            {
                float diff = row[c] - _bias[c];
                sum += diff * diff;
            }
            float inv = _scale / MathF.Sqrt((float)(sum / dim));
            for (int c = 0; c < dim; c++) row[c] *= inv;
        }
    }
}
