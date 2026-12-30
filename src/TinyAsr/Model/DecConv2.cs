using TinyAsr.Kernels;

namespace TinyAsr.Model;

/// <summary>Optional second decoder conv stage (TZF7 Zapformer packs with dec_conv2_k &gt; 1).</summary>
sealed class DecConv2
{
    public int K2 { get; }
    public float[] DwW { get; } // dec_dim x k2
    public float[] DwB { get; }
    public Linear LinIn { get; }
    public Linear LinOut { get; }
    public float Gate { get; }

    public DecConv2(int k2, float[] dwW, float[] dwB, Linear linIn, Linear linOut, float gate)
    {
        K2 = k2; DwW = dwW; DwB = dwB; LinIn = linIn; LinOut = linOut; Gate = gate;
    }
}
