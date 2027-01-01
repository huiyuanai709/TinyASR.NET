using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Wasm;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace TinyAsr.Kernels;

/// <summary>
/// Row-major integer weights (n x k) with one scale per group of columns.
/// Int4 codes are expanded to int8 in -8..7 while packing SIMD panels, then the expanded
/// copy is trimmed away (panels keep the packed layout; at most 3 tail rows remain).
/// GEMM dequantizes a panel of
/// outputs once per Apply and reuses it across input rows (Magika / SimdPaddleOCR style),
/// with AVX2/FMA (and AVX-512 when available) broadcast-FMA microkernels.
/// </summary>
public sealed partial class QuantMatrix
{
    const int PanelAvx2 = 8;
    const int PanelAvx512 = 16;
    const int Mr = 8;
    public int N { get; }
    public int K { get; }
    public int Group { get; }
    // Expanded int8 codes. When panel packing succeeds this holds only the tail rows
    // (N % 4), starting at row _codesRowBase; packed panels cover the rest.
    sbyte[] _codes;
    readonly float[] _scales;
    readonly bool _isInt4;
    readonly sbyte[]? _wasmPackedCodes;
    readonly float[]? _packedScales;
    // First row stored in _codes when the leading rows live only in packed panels.
    int _codesRowBase;

    public QuantMatrix(int n, int k, int group, sbyte[] codes, float[] scales)
        : this(n, k, group, codes, scales, isInt4: false) { }

    internal QuantMatrix(int n, int k, int group, sbyte[] codes, float[] scales, bool isInt4)
    {
        if (n <= 0 || k <= 0 || group <= 0 || k % group != 0)
            throw new ArgumentException("invalid quant shape");
        if (codes.Length < n * k || scales.Length < n * (k / group))
            throw new ArgumentException("quant buffer too small");
        N = n;
        K = k;
        Group = group;
        _codes = codes;
        _scales = scales;
        _isInt4 = isInt4;
        _codesRowBase = 0;
        if (Avx2.IsSupported && (group & 31) == 0 && n >= 4)
        {
            if (isInt4 && group <= 256)
                PackAvx2Int4Panels(n, k, group, codes, scales, out _avx2PackedU4, out _packedScales);
            else
                PackAvx2Int8Panels(n, k, group, codes, scales, out _avx2PackedCodes, out _packedScales);
        }
        else if ((PackedSimd.IsSupported || AdvSimd.Arm64.IsSupported) && (group & 15) == 0 && n >= 4)
        {
            PackWasmPanels(n, k, group, codes, scales, out _wasmPackedCodes, out _packedScales);
        }
        if (DeferredTrimDepth > 0)
        {
            // Model loading still reads expanded codes (SelectRows / Materialize /
            // PermuteColumns). Trimming now would make those calls rebuild a full
            // expanded copy and raise the load-time peak, so defer until the load ends.
            (_deferredTrim ??= new List<QuantMatrix>()).Add(this);
        }
        else
        {
            TrimExpandedCodesAfterPack();
        }
    }

    [ThreadStatic] static int DeferredTrimDepth;
    [ThreadStatic] static List<QuantMatrix>? _deferredTrim;

    /// <summary>
    /// Starts a model-load scope in which newly packed matrices keep their expanded
    /// codes until <see cref="EndDeferredTrim"/> releases them.
    /// </summary>
    internal static void BeginDeferredTrim() => DeferredTrimDepth++;

    /// <summary>Ends a model-load scope and trims expanded codes of matrices packed inside it.</summary>
    internal static void EndDeferredTrim()
    {
        if (DeferredTrimDepth > 0) DeferredTrimDepth--;
        if (DeferredTrimDepth != 0) return;
        List<QuantMatrix>? pending = _deferredTrim;
        _deferredTrim = null;
        if (pending is null) return;
        foreach (QuantMatrix m in pending) m.TrimExpandedCodesAfterPack();
    }

    /// <summary>
    /// Drops the expanded weight copy for rows already covered by SIMD panels.
    /// Tail rows (at most 3) stay in <see cref="_codes"/> for the scalar remainder path.
    /// </summary>
    void TrimExpandedCodesAfterPack()
    {
        bool packed = _avx2PackedU4 is not null || _avx2PackedCodes is not null || _wasmPackedCodes is not null;
        if (!packed) return;
        int packedRows = (N >> 2) << 2;
        if (packedRows <= 0) return;
        if (packedRows >= N)
        {
            _codes = [];
            _codesRowBase = N;
            return;
        }
        int tailRows = N - packedRows;
        sbyte[] tail = new sbyte[tailRows * K];
        Array.Copy(_codes, packedRows * K, tail, 0, tail.Length);
        _codes = tail;
        _codesRowBase = packedRows;
    }

    bool HasFullExpandedCodes => _codesRowBase == 0 && _codes.Length >= N * K;

    sbyte[] GetFullCodes()
    {
        if (HasFullExpandedCodes) return _codes;
        sbyte[] full = new sbyte[N * K];
        int packedRows = _codesRowBase;
        if (packedRows > 0)
            UnpackPackedRows(full.AsSpan(0, packedRows * K), packedRows);
        if (packedRows < N && _codes.Length > 0)
            Array.Copy(_codes, 0, full, packedRows * K, (N - packedRows) * K);
        return full;
    }

    void UnpackPackedRows(Span<sbyte> dest, int packedRows)
    {
        int nPanels = packedRows >> 2;
        int k = K;
        if (_avx2PackedU4 is not null)
        {
            ref byte src = ref _avx2PackedU4[0];
            for (int t = 0; t < nPanels; t++)
            {
                int j0 = t << 2;
                int srcOff = t * k * 4;
                for (int p = 0; p < k; p += 32)
                {
                    for (int r = 0; r < 4; r++)
                    {
                        int dstRow = (j0 + r) * k + p;
                        int so = srcOff + r * 32;
                        for (int i = 0; i < 32; i++)
                            dest[dstRow + i] = (sbyte)(Unsafe.Add(ref src, so + i) - 8);
                    }
                    srcOff += 128;
                }
            }
            return;
        }
        sbyte[]? packed = _avx2PackedCodes ?? _wasmPackedCodes;
        if (packed is null) return;
        ref sbyte srcW = ref packed[0];
        int stride = _avx2PackedCodes is not null ? 32 : 16;
        int panelBytes = stride * 4;
        for (int t = 0; t < nPanels; t++)
        {
            int j0 = t << 2;
            int srcOff = t * k * 4;
            for (int p = 0; p < k; p += stride)
            {
                for (int r = 0; r < 4; r++)
                {
                    int dstRow = (j0 + r) * k + p;
                    int so = srcOff + r * stride;
                    for (int i = 0; i < stride; i++)
                        dest[dstRow + i] = Unsafe.Add(ref srcW, so + i);
                }
                srcOff += panelBytes;
            }
        }
    }

    /// <summary>
    /// Prepacks weights and scales into contiguous 4-row panels for WASM PackedSimd:
    /// - packedCodes: [panel t = j0/4][p/16][row 0..3 x 16 bytes], strictly sequential 64-byte strides.
    /// - packedScales: [panel t = j0/4][g][4 floats], ready for single Vector128.LoadUnsafe per group.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void PackWasmPanels(int n, int k, int group, sbyte[] codes, float[] scales, out sbyte[] packedCodes, out float[] packedScales)
    {
        int nPanels = n >> 2;
        int ng = k / group;
        packedCodes = new sbyte[nPanels * k * 4];
        packedScales = new float[nPanels * ng * 4];

        ref sbyte srcW = ref codes[0];
        ref sbyte dstW = ref packedCodes[0];
        ref float srcS = ref scales[0];
        ref float dstS = ref packedScales[0];

        for (int t = 0; t < nPanels; t++)
        {
            int j0 = t << 2;
            int w0 = j0 * k;
            int w1 = w0 + k;
            int w2 = w1 + k;
            int w3 = w2 + k;
            int dstOff = t * k * 4;
            for (int p = 0; p < k; p += 16)
            {
                Vector128.LoadUnsafe(ref srcW, (nuint)(w0 + p)).StoreUnsafe(ref dstW, (nuint)dstOff);
                Vector128.LoadUnsafe(ref srcW, (nuint)(w1 + p)).StoreUnsafe(ref dstW, (nuint)(dstOff + 16));
                Vector128.LoadUnsafe(ref srcW, (nuint)(w2 + p)).StoreUnsafe(ref dstW, (nuint)(dstOff + 32));
                Vector128.LoadUnsafe(ref srcW, (nuint)(w3 + p)).StoreUnsafe(ref dstW, (nuint)(dstOff + 48));
                dstOff += 64;
            }

            int s0 = j0 * ng;
            int s1 = s0 + ng;
            int s2 = s1 + ng;
            int s3 = s2 + ng;
            int dsOff = t * ng * 4;
            for (int g = 0; g < ng; g++)
            {
                Unsafe.Add(ref dstS, dsOff) = Unsafe.Add(ref srcS, s0 + g);
                Unsafe.Add(ref dstS, dsOff + 1) = Unsafe.Add(ref srcS, s1 + g);
                Unsafe.Add(ref dstS, dsOff + 2) = Unsafe.Add(ref srcS, s2 + g);
                Unsafe.Add(ref dstS, dsOff + 3) = Unsafe.Add(ref srcS, s3 + g);
                dsOff += 4;
            }
        }
    }

    public static QuantMatrix FromTzf(int rows, int cols, int rowStride, int bits, int group, ReadOnlySpan<byte> raw, ReadOnlySpan<float> scales)
    {
        if (group <= 0 || cols % group != 0)
            throw new ArgumentException("group must divide cols");
        sbyte[] codes = new sbyte[rows * cols];
        int ng = cols / group;
        float[] sc = new float[rows * ng];
        int scaleRowGroups = rowStride / group;
        if (rowStride == cols)
        {
            int total = rows * cols;
            if (bits == 8)
            {
                MemoryMarshal.Cast<byte, sbyte>(raw.Slice(0, total)).CopyTo(codes);
            }
            else
            {
                int pairs = total >> 1;
                ref byte rawRef = ref MemoryMarshal.GetReference(raw);
                ref sbyte dstRef = ref codes[0];
                for (int p = 0; p < pairs; p++)
                {
                    byte b = Unsafe.Add(ref rawRef, p);
                    Unsafe.Add(ref dstRef, p * 2) = (sbyte)((b & 15) - 8);
                    Unsafe.Add(ref dstRef, p * 2 + 1) = (sbyte)((b >> 4) - 8);
                }
                if ((total & 1) != 0)
                    codes[total - 1] = (sbyte)((raw[pairs] & 15) - 8);
            }
            scales.Slice(0, rows * ng).CopyTo(sc);
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < cols; c++)
                {
                    int idx = r * rowStride + c;
                    sbyte code;
                    if (bits == 8) code = unchecked((sbyte)raw[idx]);
                    else
                    {
                        byte b = raw[idx / 2];
                        int nib = (idx % 2 == 0) ? (b & 15) : (b >> 4);
                        code = (sbyte)(nib - 8);
                    }
                    codes[r * cols + c] = code;
                }
                for (int g = 0; g < ng; g++)
                    sc[r * ng + g] = scales[r * scaleRowGroups + g];
            }
        }
        return new QuantMatrix(rows, cols, group, codes, sc, isInt4: bits == 4);
    }

    public QuantMatrix SelectRows(ReadOnlySpan<uint> rowIds)
    {
        int newN = rowIds.Length;
        int ng = K / Group;
        sbyte[] full = GetFullCodes();
        sbyte[] codes = new sbyte[newN * K];
        float[] scales = new float[newN * ng];
        for (int j = 0; j < newN; j++)
        {
            int id = (int)rowIds[j];
            Array.Copy(full, id * K, codes, j * K, K);
            Array.Copy(_scales, id * ng, scales, j * ng, ng);
        }
        return new QuantMatrix(newN, K, Group, codes, scales, _isInt4);
    }

    public float[] Materialize()
    {
        float[] w = new float[N * K];
        int ng = K / Group;
        sbyte[] codes = GetFullCodes();
        for (int j = 0; j < N; j++)
            for (int c = 0; c < K; c++)
                w[j * K + c] = codes[j * K + c] * _scales[j * ng + c / Group];
        return w;
    }

    public void GemmInto(ReadOnlySpan<float> a, int m, Span<float> y, float[]? bias)
    {
        if (a.Length < m * K || y.Length < m * N)
            throw new ArgumentException("buffer size");

        for (int i = 0; i < m; i++)
        {
            if (bias is null) y.Slice(i * N, N).Clear();
            else bias.AsSpan(0, N).CopyTo(y.Slice(i * N, N));
        }

        if (m == 0) return;

        int ng = K / Group;
        if (PackedSimd.IsSupported && (Group & 15) == 0)
        {
            GemmInt8PackedSimd(a, m, y, ng);
            return;
        }
        if (Avx2.IsSupported && (Group & 31) == 0)
        {
            GemmInt8Avx2(a, m, y, ng);
            return;
        }
        if (AdvSimd.Arm64.IsSupported && (Group & 15) == 0)
        {
            GemmInt8Arm64(a, m, y, ng);
            return;
        }

        bool use512 = Avx512F.IsSupported && N >= PanelAvx512;
        int panelW = use512 ? PanelAvx512 : PanelAvx2;
        float[] panel = ArrayPool<float>.Shared.Rent(K * panelW);
        try
        {
            bool avx2 = Avx2.IsSupported;
            bool fma = Fma.IsSupported;
            for (int j0 = 0; j0 < N; j0 += panelW)
            {
                int width = Math.Min(panelW, N - j0);
                DequantPanel(panel, j0, width, ng, panelW);

                if (width == PanelAvx512 && use512)
                    GemmPanelAvx512(a, m, y, j0, panel);
                else if (width >= PanelAvx2 && avx2)
                {
                    if (width == panelW || width == PanelAvx2)
                        GemmPanelAvx2(a, m, y, j0, panel, fma, panelW, Math.Min(width, PanelAvx2));
                    else
                    {
                        // width in (8, 16): AVX2 on first 8, scalar on rem using same panel stride
                        GemmPanelAvx2(a, m, y, j0, panel, fma, panelW, PanelAvx2);
                        GemmPanelScalar(a, m, y, j0 + PanelAvx2, width - PanelAvx2, panel, panelW, PanelAvx2);
                    }
                }
                else if (width == PanelAvx2 && Vector128.IsHardwareAccelerated)
                    GemmPanel128(a, m, y, j0, panel, panelW);
                else
                    GemmPanelScalar(a, m, y, j0, width, panel, panelW, 0);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(panel);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> HorizontalSum4(Vector128<int> d0, Vector128<int> d1, Vector128<int> d2, Vector128<int> d3)
    {
        Vector128<int> t01 = Vector128.Create(d0.GetLower(), d1.GetLower()) + Vector128.Create(d0.GetUpper(), d1.GetUpper());
        Vector128<int> t23 = Vector128.Create(d2.GetLower(), d3.GetLower()) + Vector128.Create(d2.GetUpper(), d3.GetUpper());
        Vector128<int> even = Vector128.Create(0, 2, 0, 2);
        Vector128<int> odd = Vector128.Create(1, 3, 1, 3);
        Vector128<int> s01 = Vector128.Shuffle(t01, even) + Vector128.Shuffle(t01, odd);
        Vector128<int> s23 = Vector128.Shuffle(t23, even) + Vector128.Shuffle(t23, odd);
        return Vector128.Create(s01.GetLower(), s23.GetLower());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static float HorizontalMax4(Vector128<float> v)
    {
        Vector128<float> m = PackedSimd.PseudoMax(v, Vector128.Shuffle(v, Vector128.Create(2, 3, 0, 1)));
        m = PackedSimd.PseudoMax(m, Vector128.Shuffle(m, Vector128.Create(1, 0, 3, 2)));
        return m.ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void GemmInt8PackedSimd(ReadOnlySpan<float> a, int m, Span<float> y, int ng)
    {
        int k = K;
        int n = N;
        int group = Group;
        sbyte[] qa = ArrayPool<sbyte>.Shared.Rent(m * k);
        float[] sa = ArrayPool<float>.Shared.Rent(m * ng);
        try
        {
            // Quantize activations A (m x k) per group of 'group' columns into int8 (-127..127)
            ref float aRef = ref MemoryMarshal.GetReference(a);
            ref sbyte qaRef = ref qa[0];
            ref float saRef = ref sa[0];

            for (int i = 0; i < m; i++)
            {
                int rowA = i * k;
                int rowS = i * ng;
                for (int g = 0; g < ng; g++)
                {
                    int c0 = rowA + g * group;
                    ref float aGrp = ref Unsafe.Add(ref aRef, c0);
                    Vector128<float> vmax = Vector128<float>.Zero;
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<float> m0 = PackedSimd.Abs(Vector128.LoadUnsafe(ref aGrp, (nuint)p));
                        Vector128<float> m1 = PackedSimd.Abs(Vector128.LoadUnsafe(ref aGrp, (nuint)(p + 4)));
                        Vector128<float> m2 = PackedSimd.Abs(Vector128.LoadUnsafe(ref aGrp, (nuint)(p + 8)));
                        Vector128<float> m3 = PackedSimd.Abs(Vector128.LoadUnsafe(ref aGrp, (nuint)(p + 12)));
                        vmax = PackedSimd.PseudoMax(vmax, PackedSimd.PseudoMax(PackedSimd.PseudoMax(m0, m1), PackedSimd.PseudoMax(m2, m3)));
                    }
                    float maxAbs = HorizontalMax4(vmax);
                    if (maxAbs == 0f)
                    {
                        Unsafe.Add(ref saRef, rowS + g) = 0f;
                        qa.AsSpan(c0, group).Clear();
                        continue;
                    }
                    Unsafe.Add(ref saRef, rowS + g) = maxAbs * (1f / 127f);
                    Vector128<float> invV = Vector128.Create(127f / maxAbs);
                    ref sbyte qaGrp = ref Unsafe.Add(ref qaRef, c0);
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<int> q0 = PackedSimd.ConvertToInt32Saturate(PackedSimd.RoundToNearest(Vector128.LoadUnsafe(ref aGrp, (nuint)p) * invV));
                        Vector128<int> q1 = PackedSimd.ConvertToInt32Saturate(PackedSimd.RoundToNearest(Vector128.LoadUnsafe(ref aGrp, (nuint)(p + 4)) * invV));
                        Vector128<int> q2 = PackedSimd.ConvertToInt32Saturate(PackedSimd.RoundToNearest(Vector128.LoadUnsafe(ref aGrp, (nuint)(p + 8)) * invV));
                        Vector128<int> q3 = PackedSimd.ConvertToInt32Saturate(PackedSimd.RoundToNearest(Vector128.LoadUnsafe(ref aGrp, (nuint)(p + 12)) * invV));
                        Vector128<short> s0 = PackedSimd.ConvertNarrowingSaturateSigned(q0, q1);
                        Vector128<short> s1 = PackedSimd.ConvertNarrowingSaturateSigned(q2, q3);
                        PackedSimd.ConvertNarrowingSaturateSigned(s0, s1).StoreUnsafe(ref qaGrp, (nuint)p);
                    }
                }
            }

            ref float yRef = ref MemoryMarshal.GetReference(y);
            int nPanels = n >> 2;
            if (nPanels > 0 && _wasmPackedCodes is not null && _packedScales is not null)
            {
                if (_isInt4 && group <= 256)
                    GemmWasmInt4Packed(ref qaRef, ref saRef, ref _wasmPackedCodes[0], ref _packedScales[0], ref yRef, m, n, k, group, ng, nPanels);
                else
                    GemmWasmInt8Packed(ref qaRef, ref saRef, ref _wasmPackedCodes[0], ref _packedScales[0], ref yRef, m, n, k, group, ng, nPanels);
            }

            int j0 = nPanels << 2;
            if (j0 < n)
            {
                ref sbyte wRef = ref _codes[0];
                ref float swRef = ref _scales[0];
                int codeBase = _codesRowBase;
                for (; j0 < n; j0++)
                {
                    int wOff = (j0 - codeBase) * k;
                    int sOff = j0 * ng;
                    for (int i = 0; i < m; i++)
                    {
                        int aOff = i * k;
                        int saOff = i * ng;
                        float sum = 0f;
                        for (int g = 0; g < ng; g++)
                        {
                            int c0 = g * group;
                            Vector128<int> d = Vector128<int>.Zero;
                            for (int p = 0; p < group; p += 16)
                            {
                                int cp = c0 + p;
                                Vector128<sbyte> va = Vector128.LoadUnsafe(ref qaRef, (nuint)(aOff + cp));
                                Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wRef, (nuint)(wOff + cp));
                                d += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                            }
                            sum += Vector128.Sum(d) * (Unsafe.Add(ref saRef, saOff + g) * Unsafe.Add(ref swRef, sOff + g));
                        }
                        Unsafe.Add(ref yRef, i * n + j0) += sum;
                    }
                }
            }
        }
        finally
        {
            ArrayPool<sbyte>.Shared.Return(qa);
            ArrayPool<float>.Shared.Return(sa);
        }
    }

    /// <summary>
    /// Prepacked INT4 WASM SIMD128 kernel (|a| <= 127, |w| <= 8 => up to 16 steps of 16 elems = 256 in int16).
    /// Uses 3x4 register blocking for m >= 3, 2x4 for m == 2, and 1x8 / 1x4 for single-row inference.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void GemmWasmInt4Packed(
        ref sbyte qaRef, ref float saRef,
        ref sbyte wPackedRef, ref float swPackedRef,
        ref float yRef,
        int m, int n, int k, int group, int ng, int nPanels)
    {
        int panelCodeStride = k * 4;
        int panelScaleStride = ng * 4;

        if (m == 1)
        {
            int t = 0;
            for (; t <= nPanels - 2; t += 2)
            {
                int j0 = t << 2;
                ref sbyte wp0 = ref Unsafe.Add(ref wPackedRef, t * panelCodeStride);
                ref sbyte wp1 = ref Unsafe.Add(ref wp0, panelCodeStride);
                ref float swp0 = ref Unsafe.Add(ref swPackedRef, t * panelScaleStride);
                ref float swp1 = ref Unsafe.Add(ref swp0, panelScaleStride);
                Vector128<float> f0 = Vector128<float>.Zero;
                Vector128<float> f1 = Vector128<float>.Zero;
                ref sbyte ap = ref qaRef;

                for (int g = 0; g < ng; g++)
                {
                    Vector128<short> s0 = Vector128<short>.Zero, s1 = Vector128<short>.Zero, s2 = Vector128<short>.Zero, s3 = Vector128<short>.Zero;
                    Vector128<short> s4 = Vector128<short>.Zero, s5 = Vector128<short>.Zero, s6 = Vector128<short>.Zero, s7 = Vector128<short>.Zero;
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<sbyte> va = Vector128.LoadUnsafe(ref ap);
                        ap = ref Unsafe.Add(ref ap, 16);

                        Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wp0);
                        s0 += PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw);
                        vw = Vector128.LoadUnsafe(ref wp0, 16);
                        s1 += PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw);
                        vw = Vector128.LoadUnsafe(ref wp0, 32);
                        s2 += PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw);
                        vw = Vector128.LoadUnsafe(ref wp0, 48);
                        s3 += PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw);
                        wp0 = ref Unsafe.Add(ref wp0, 64);

                        vw = Vector128.LoadUnsafe(ref wp1);
                        s4 += PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw);
                        vw = Vector128.LoadUnsafe(ref wp1, 16);
                        s5 += PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw);
                        vw = Vector128.LoadUnsafe(ref wp1, 32);
                        s6 += PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw);
                        vw = Vector128.LoadUnsafe(ref wp1, 48);
                        s7 += PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw);
                        wp1 = ref Unsafe.Add(ref wp1, 64);
                    }
                    Vector128<float> sav = Vector128.Create(Unsafe.Add(ref saRef, g));
                    Vector128<int> sum0 = HorizontalSum4(
                        PackedSimd.AddPairwiseWidening(s0), PackedSimd.AddPairwiseWidening(s1),
                        PackedSimd.AddPairwiseWidening(s2), PackedSimd.AddPairwiseWidening(s3));
                    Vector128<int> sum1 = HorizontalSum4(
                        PackedSimd.AddPairwiseWidening(s4), PackedSimd.AddPairwiseWidening(s5),
                        PackedSimd.AddPairwiseWidening(s6), PackedSimd.AddPairwiseWidening(s7));
                    f0 += PackedSimd.ConvertToSingle(sum0) * (Vector128.LoadUnsafe(ref swp0, (nuint)(g * 4)) * sav);
                    f1 += PackedSimd.ConvertToSingle(sum1) * (Vector128.LoadUnsafe(ref swp1, (nuint)(g * 4)) * sav);
                }
                ref float yd0 = ref Unsafe.Add(ref yRef, j0);
                (Vector128.LoadUnsafe(ref yd0) + f0).StoreUnsafe(ref yd0);
                ref float yd1 = ref Unsafe.Add(ref yd0, 4);
                (Vector128.LoadUnsafe(ref yd1) + f1).StoreUnsafe(ref yd1);
            }
            for (; t < nPanels; t++)
            {
                int j0 = t << 2;
                ref sbyte wp = ref Unsafe.Add(ref wPackedRef, t * panelCodeStride);
                ref float swp = ref Unsafe.Add(ref swPackedRef, t * panelScaleStride);
                Vector128<float> f0 = Vector128<float>.Zero;
                ref sbyte ap = ref qaRef;
                for (int g = 0; g < ng; g++)
                {
                    Vector128<short> s0 = Vector128<short>.Zero, s1 = Vector128<short>.Zero, s2 = Vector128<short>.Zero, s3 = Vector128<short>.Zero;
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<sbyte> va = Vector128.LoadUnsafe(ref ap);
                        ap = ref Unsafe.Add(ref ap, 16);
                        Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wp);
                        s0 += PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw);
                        vw = Vector128.LoadUnsafe(ref wp, 16);
                        s1 += PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw);
                        vw = Vector128.LoadUnsafe(ref wp, 32);
                        s2 += PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw);
                        vw = Vector128.LoadUnsafe(ref wp, 48);
                        s3 += PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw);
                        wp = ref Unsafe.Add(ref wp, 64);
                    }
                    Vector128<int> sum0 = HorizontalSum4(
                        PackedSimd.AddPairwiseWidening(s0), PackedSimd.AddPairwiseWidening(s1),
                        PackedSimd.AddPairwiseWidening(s2), PackedSimd.AddPairwiseWidening(s3));
                    f0 += PackedSimd.ConvertToSingle(sum0) * (Vector128.LoadUnsafe(ref swp, (nuint)(g * 4)) * Vector128.Create(Unsafe.Add(ref saRef, g)));
                }
                ref float yd0 = ref Unsafe.Add(ref yRef, j0);
                (Vector128.LoadUnsafe(ref yd0) + f0).StoreUnsafe(ref yd0);
            }
            return;
        }

        for (int t = 0; t < nPanels; t++)
        {
            int j0 = t << 2;
            ref sbyte wPanelBase = ref Unsafe.Add(ref wPackedRef, t * panelCodeStride);
            ref float swPanelBase = ref Unsafe.Add(ref swPackedRef, t * panelScaleStride);

            int i = 0;
            for (; i <= m - 3; i += 3)
            {
                ref sbyte wp = ref wPanelBase;
                ref sbyte a0 = ref Unsafe.Add(ref qaRef, i * k);
                ref sbyte a1 = ref Unsafe.Add(ref a0, k);
                ref sbyte a2 = ref Unsafe.Add(ref a1, k);
                int saOff0 = i * ng, saOff1 = saOff0 + ng, saOff2 = saOff1 + ng;
                Vector128<float> f0 = Vector128<float>.Zero;
                Vector128<float> f1 = Vector128<float>.Zero;
                Vector128<float> f2 = Vector128<float>.Zero;

                for (int g = 0; g < ng; g++)
                {
                    Vector128<short> s00 = Vector128<short>.Zero, s01 = Vector128<short>.Zero, s02 = Vector128<short>.Zero, s03 = Vector128<short>.Zero;
                    Vector128<short> s10 = Vector128<short>.Zero, s11 = Vector128<short>.Zero, s12 = Vector128<short>.Zero, s13 = Vector128<short>.Zero;
                    Vector128<short> s20 = Vector128<short>.Zero, s21 = Vector128<short>.Zero, s22 = Vector128<short>.Zero, s23 = Vector128<short>.Zero;

                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<sbyte> va0 = Vector128.LoadUnsafe(ref a0);
                        Vector128<sbyte> va1 = Vector128.LoadUnsafe(ref a1);
                        Vector128<sbyte> va2 = Vector128.LoadUnsafe(ref a2);
                        a0 = ref Unsafe.Add(ref a0, 16);
                        a1 = ref Unsafe.Add(ref a1, 16);
                        a2 = ref Unsafe.Add(ref a2, 16);

                        Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wp);
                        s00 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                        s10 += PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw);
                        s20 += PackedSimd.MultiplyWideningLower(va2, vw) + PackedSimd.MultiplyWideningUpper(va2, vw);

                        vw = Vector128.LoadUnsafe(ref wp, 16);
                        s01 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                        s11 += PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw);
                        s21 += PackedSimd.MultiplyWideningLower(va2, vw) + PackedSimd.MultiplyWideningUpper(va2, vw);

                        vw = Vector128.LoadUnsafe(ref wp, 32);
                        s02 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                        s12 += PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw);
                        s22 += PackedSimd.MultiplyWideningLower(va2, vw) + PackedSimd.MultiplyWideningUpper(va2, vw);

                        vw = Vector128.LoadUnsafe(ref wp, 48);
                        s03 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                        s13 += PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw);
                        s23 += PackedSimd.MultiplyWideningLower(va2, vw) + PackedSimd.MultiplyWideningUpper(va2, vw);

                        wp = ref Unsafe.Add(ref wp, 64);
                    }

                    Vector128<float> sw = Vector128.LoadUnsafe(ref swPanelBase, (nuint)(g * 4));
                    Vector128<int> sum0 = HorizontalSum4(
                        PackedSimd.AddPairwiseWidening(s00), PackedSimd.AddPairwiseWidening(s01),
                        PackedSimd.AddPairwiseWidening(s02), PackedSimd.AddPairwiseWidening(s03));
                    Vector128<int> sum1 = HorizontalSum4(
                        PackedSimd.AddPairwiseWidening(s10), PackedSimd.AddPairwiseWidening(s11),
                        PackedSimd.AddPairwiseWidening(s12), PackedSimd.AddPairwiseWidening(s13));
                    Vector128<int> sum2 = HorizontalSum4(
                        PackedSimd.AddPairwiseWidening(s20), PackedSimd.AddPairwiseWidening(s21),
                        PackedSimd.AddPairwiseWidening(s22), PackedSimd.AddPairwiseWidening(s23));

                    f0 += PackedSimd.ConvertToSingle(sum0) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff0 + g)));
                    f1 += PackedSimd.ConvertToSingle(sum1) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff1 + g)));
                    f2 += PackedSimd.ConvertToSingle(sum2) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff2 + g)));
                }

                ref float y0 = ref Unsafe.Add(ref yRef, i * n + j0);
                (Vector128.LoadUnsafe(ref y0) + f0).StoreUnsafe(ref y0);
                ref float y1 = ref Unsafe.Add(ref y0, n);
                (Vector128.LoadUnsafe(ref y1) + f1).StoreUnsafe(ref y1);
                ref float y2 = ref Unsafe.Add(ref y1, n);
                (Vector128.LoadUnsafe(ref y2) + f2).StoreUnsafe(ref y2);
            }

            if (i <= m - 2)
            {
                ref sbyte wp = ref wPanelBase;
                ref sbyte a0 = ref Unsafe.Add(ref qaRef, i * k);
                ref sbyte a1 = ref Unsafe.Add(ref a0, k);
                int saOff0 = i * ng, saOff1 = saOff0 + ng;
                Vector128<float> f0 = Vector128<float>.Zero;
                Vector128<float> f1 = Vector128<float>.Zero;

                for (int g = 0; g < ng; g++)
                {
                    Vector128<short> s00 = Vector128<short>.Zero, s01 = Vector128<short>.Zero, s02 = Vector128<short>.Zero, s03 = Vector128<short>.Zero;
                    Vector128<short> s10 = Vector128<short>.Zero, s11 = Vector128<short>.Zero, s12 = Vector128<short>.Zero, s13 = Vector128<short>.Zero;

                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<sbyte> va0 = Vector128.LoadUnsafe(ref a0);
                        Vector128<sbyte> va1 = Vector128.LoadUnsafe(ref a1);
                        a0 = ref Unsafe.Add(ref a0, 16);
                        a1 = ref Unsafe.Add(ref a1, 16);

                        Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wp);
                        s00 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                        s10 += PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw);

                        vw = Vector128.LoadUnsafe(ref wp, 16);
                        s01 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                        s11 += PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw);

                        vw = Vector128.LoadUnsafe(ref wp, 32);
                        s02 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                        s12 += PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw);

                        vw = Vector128.LoadUnsafe(ref wp, 48);
                        s03 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                        s13 += PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw);

                        wp = ref Unsafe.Add(ref wp, 64);
                    }

                    Vector128<float> sw = Vector128.LoadUnsafe(ref swPanelBase, (nuint)(g * 4));
                    Vector128<int> sum0 = HorizontalSum4(
                        PackedSimd.AddPairwiseWidening(s00), PackedSimd.AddPairwiseWidening(s01),
                        PackedSimd.AddPairwiseWidening(s02), PackedSimd.AddPairwiseWidening(s03));
                    Vector128<int> sum1 = HorizontalSum4(
                        PackedSimd.AddPairwiseWidening(s10), PackedSimd.AddPairwiseWidening(s11),
                        PackedSimd.AddPairwiseWidening(s12), PackedSimd.AddPairwiseWidening(s13));

                    f0 += PackedSimd.ConvertToSingle(sum0) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff0 + g)));
                    f1 += PackedSimd.ConvertToSingle(sum1) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff1 + g)));
                }

                ref float y0 = ref Unsafe.Add(ref yRef, i * n + j0);
                (Vector128.LoadUnsafe(ref y0) + f0).StoreUnsafe(ref y0);
                ref float y1 = ref Unsafe.Add(ref y0, n);
                (Vector128.LoadUnsafe(ref y1) + f1).StoreUnsafe(ref y1);
                i += 2;
            }

            if (i < m)
            {
                ref sbyte wp = ref wPanelBase;
                ref sbyte a0 = ref Unsafe.Add(ref qaRef, i * k);
                int saOff0 = i * ng;
                Vector128<float> f0 = Vector128<float>.Zero;

                for (int g = 0; g < ng; g++)
                {
                    Vector128<short> s00 = Vector128<short>.Zero, s01 = Vector128<short>.Zero, s02 = Vector128<short>.Zero, s03 = Vector128<short>.Zero;
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<sbyte> va0 = Vector128.LoadUnsafe(ref a0);
                        a0 = ref Unsafe.Add(ref a0, 16);

                        Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wp);
                        s00 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                        vw = Vector128.LoadUnsafe(ref wp, 16);
                        s01 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                        vw = Vector128.LoadUnsafe(ref wp, 32);
                        s02 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);
                        vw = Vector128.LoadUnsafe(ref wp, 48);
                        s03 += PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw);

                        wp = ref Unsafe.Add(ref wp, 64);
                    }
                    Vector128<float> sw = Vector128.LoadUnsafe(ref swPanelBase, (nuint)(g * 4));
                    Vector128<int> sum0 = HorizontalSum4(
                        PackedSimd.AddPairwiseWidening(s00), PackedSimd.AddPairwiseWidening(s01),
                        PackedSimd.AddPairwiseWidening(s02), PackedSimd.AddPairwiseWidening(s03));
                    f0 += PackedSimd.ConvertToSingle(sum0) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff0 + g)));
                }
                ref float y0 = ref Unsafe.Add(ref yRef, i * n + j0);
                (Vector128.LoadUnsafe(ref y0) + f0).StoreUnsafe(ref y0);
            }
        }
    }

    /// <summary>
    /// Prepacked INT8 (or large-group INT4) WASM SIMD128 kernel.
    /// Uses 3x4 register blocking for m >= 3, 2x4 for m == 2, and 1x8 / 1x4 for single-row inference.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void GemmWasmInt8Packed(
        ref sbyte qaRef, ref float saRef,
        ref sbyte wPackedRef, ref float swPackedRef,
        ref float yRef,
        int m, int n, int k, int group, int ng, int nPanels)
    {
        int panelCodeStride = k * 4;
        int panelScaleStride = ng * 4;

        if (m == 1)
        {
            int t = 0;
            for (; t <= nPanels - 2; t += 2)
            {
                int j0 = t << 2;
                ref sbyte wp0 = ref Unsafe.Add(ref wPackedRef, t * panelCodeStride);
                ref sbyte wp1 = ref Unsafe.Add(ref wp0, panelCodeStride);
                ref float swp0 = ref Unsafe.Add(ref swPackedRef, t * panelScaleStride);
                ref float swp1 = ref Unsafe.Add(ref swp0, panelScaleStride);
                Vector128<float> f0 = Vector128<float>.Zero;
                Vector128<float> f1 = Vector128<float>.Zero;
                ref sbyte ap = ref qaRef;

                for (int g = 0; g < ng; g++)
                {
                    Vector128<int> d0 = Vector128<int>.Zero, d1 = Vector128<int>.Zero, d2 = Vector128<int>.Zero, d3 = Vector128<int>.Zero;
                    Vector128<int> d4 = Vector128<int>.Zero, d5 = Vector128<int>.Zero, d6 = Vector128<int>.Zero, d7 = Vector128<int>.Zero;
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<sbyte> va = Vector128.LoadUnsafe(ref ap);
                        ap = ref Unsafe.Add(ref ap, 16);

                        Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wp0);
                        d0 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                        vw = Vector128.LoadUnsafe(ref wp0, 16);
                        d1 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                        vw = Vector128.LoadUnsafe(ref wp0, 32);
                        d2 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                        vw = Vector128.LoadUnsafe(ref wp0, 48);
                        d3 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                        wp0 = ref Unsafe.Add(ref wp0, 64);

                        vw = Vector128.LoadUnsafe(ref wp1);
                        d4 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                        vw = Vector128.LoadUnsafe(ref wp1, 16);
                        d5 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                        vw = Vector128.LoadUnsafe(ref wp1, 32);
                        d6 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                        vw = Vector128.LoadUnsafe(ref wp1, 48);
                        d7 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                        wp1 = ref Unsafe.Add(ref wp1, 64);
                    }
                    Vector128<float> sav = Vector128.Create(Unsafe.Add(ref saRef, g));
                    f0 += PackedSimd.ConvertToSingle(HorizontalSum4(d0, d1, d2, d3)) * (Vector128.LoadUnsafe(ref swp0, (nuint)(g * 4)) * sav);
                    f1 += PackedSimd.ConvertToSingle(HorizontalSum4(d4, d5, d6, d7)) * (Vector128.LoadUnsafe(ref swp1, (nuint)(g * 4)) * sav);
                }
                ref float yd0 = ref Unsafe.Add(ref yRef, j0);
                (Vector128.LoadUnsafe(ref yd0) + f0).StoreUnsafe(ref yd0);
                ref float yd1 = ref Unsafe.Add(ref yd0, 4);
                (Vector128.LoadUnsafe(ref yd1) + f1).StoreUnsafe(ref yd1);
            }
            for (; t < nPanels; t++)
            {
                int j0 = t << 2;
                ref sbyte wp = ref Unsafe.Add(ref wPackedRef, t * panelCodeStride);
                ref float swp = ref Unsafe.Add(ref swPackedRef, t * panelScaleStride);
                Vector128<float> f0 = Vector128<float>.Zero;
                ref sbyte ap = ref qaRef;
                for (int g = 0; g < ng; g++)
                {
                    Vector128<int> d0 = Vector128<int>.Zero, d1 = Vector128<int>.Zero, d2 = Vector128<int>.Zero, d3 = Vector128<int>.Zero;
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<sbyte> va = Vector128.LoadUnsafe(ref ap);
                        ap = ref Unsafe.Add(ref ap, 16);
                        Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wp);
                        d0 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                        vw = Vector128.LoadUnsafe(ref wp, 16);
                        d1 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                        vw = Vector128.LoadUnsafe(ref wp, 32);
                        d2 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                        vw = Vector128.LoadUnsafe(ref wp, 48);
                        d3 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va, vw) + PackedSimd.MultiplyWideningUpper(va, vw));
                        wp = ref Unsafe.Add(ref wp, 64);
                    }
                    f0 += PackedSimd.ConvertToSingle(HorizontalSum4(d0, d1, d2, d3)) * (Vector128.LoadUnsafe(ref swp, (nuint)(g * 4)) * Vector128.Create(Unsafe.Add(ref saRef, g)));
                }
                ref float yd0 = ref Unsafe.Add(ref yRef, j0);
                (Vector128.LoadUnsafe(ref yd0) + f0).StoreUnsafe(ref yd0);
            }
            return;
        }

        for (int t = 0; t < nPanels; t++)
        {
            int j0 = t << 2;
            ref sbyte wPanelBase = ref Unsafe.Add(ref wPackedRef, t * panelCodeStride);
            ref float swPanelBase = ref Unsafe.Add(ref swPackedRef, t * panelScaleStride);

            int i = 0;
            for (; i <= m - 3; i += 3)
            {
                ref sbyte wp = ref wPanelBase;
                ref sbyte a0 = ref Unsafe.Add(ref qaRef, i * k);
                ref sbyte a1 = ref Unsafe.Add(ref a0, k);
                ref sbyte a2 = ref Unsafe.Add(ref a1, k);
                int saOff0 = i * ng, saOff1 = saOff0 + ng, saOff2 = saOff1 + ng;
                Vector128<float> f0 = Vector128<float>.Zero;
                Vector128<float> f1 = Vector128<float>.Zero;
                Vector128<float> f2 = Vector128<float>.Zero;

                for (int g = 0; g < ng; g++)
                {
                    Vector128<int> d00 = Vector128<int>.Zero, d01 = Vector128<int>.Zero, d02 = Vector128<int>.Zero, d03 = Vector128<int>.Zero;
                    Vector128<int> d10 = Vector128<int>.Zero, d11 = Vector128<int>.Zero, d12 = Vector128<int>.Zero, d13 = Vector128<int>.Zero;
                    Vector128<int> d20 = Vector128<int>.Zero, d21 = Vector128<int>.Zero, d22 = Vector128<int>.Zero, d23 = Vector128<int>.Zero;

                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<sbyte> va0 = Vector128.LoadUnsafe(ref a0);
                        Vector128<sbyte> va1 = Vector128.LoadUnsafe(ref a1);
                        Vector128<sbyte> va2 = Vector128.LoadUnsafe(ref a2);
                        a0 = ref Unsafe.Add(ref a0, 16);
                        a1 = ref Unsafe.Add(ref a1, 16);
                        a2 = ref Unsafe.Add(ref a2, 16);

                        Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wp);
                        d00 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                        d10 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw));
                        d20 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va2, vw) + PackedSimd.MultiplyWideningUpper(va2, vw));

                        vw = Vector128.LoadUnsafe(ref wp, 16);
                        d01 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                        d11 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw));
                        d21 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va2, vw) + PackedSimd.MultiplyWideningUpper(va2, vw));

                        vw = Vector128.LoadUnsafe(ref wp, 32);
                        d02 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                        d12 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw));
                        d22 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va2, vw) + PackedSimd.MultiplyWideningUpper(va2, vw));

                        vw = Vector128.LoadUnsafe(ref wp, 48);
                        d03 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                        d13 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw));
                        d23 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va2, vw) + PackedSimd.MultiplyWideningUpper(va2, vw));

                        wp = ref Unsafe.Add(ref wp, 64);
                    }

                    Vector128<float> sw = Vector128.LoadUnsafe(ref swPanelBase, (nuint)(g * 4));
                    f0 += PackedSimd.ConvertToSingle(HorizontalSum4(d00, d01, d02, d03)) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff0 + g)));
                    f1 += PackedSimd.ConvertToSingle(HorizontalSum4(d10, d11, d12, d13)) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff1 + g)));
                    f2 += PackedSimd.ConvertToSingle(HorizontalSum4(d20, d21, d22, d23)) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff2 + g)));
                }

                ref float y0 = ref Unsafe.Add(ref yRef, i * n + j0);
                (Vector128.LoadUnsafe(ref y0) + f0).StoreUnsafe(ref y0);
                ref float y1 = ref Unsafe.Add(ref y0, n);
                (Vector128.LoadUnsafe(ref y1) + f1).StoreUnsafe(ref y1);
                ref float y2 = ref Unsafe.Add(ref y1, n);
                (Vector128.LoadUnsafe(ref y2) + f2).StoreUnsafe(ref y2);
            }

            if (i <= m - 2)
            {
                ref sbyte wp = ref wPanelBase;
                ref sbyte a0 = ref Unsafe.Add(ref qaRef, i * k);
                ref sbyte a1 = ref Unsafe.Add(ref a0, k);
                int saOff0 = i * ng, saOff1 = saOff0 + ng;
                Vector128<float> f0 = Vector128<float>.Zero;
                Vector128<float> f1 = Vector128<float>.Zero;

                for (int g = 0; g < ng; g++)
                {
                    Vector128<int> d00 = Vector128<int>.Zero, d01 = Vector128<int>.Zero, d02 = Vector128<int>.Zero, d03 = Vector128<int>.Zero;
                    Vector128<int> d10 = Vector128<int>.Zero, d11 = Vector128<int>.Zero, d12 = Vector128<int>.Zero, d13 = Vector128<int>.Zero;

                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<sbyte> va0 = Vector128.LoadUnsafe(ref a0);
                        Vector128<sbyte> va1 = Vector128.LoadUnsafe(ref a1);
                        a0 = ref Unsafe.Add(ref a0, 16);
                        a1 = ref Unsafe.Add(ref a1, 16);

                        Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wp);
                        d00 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                        d10 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw));

                        vw = Vector128.LoadUnsafe(ref wp, 16);
                        d01 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                        d11 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw));

                        vw = Vector128.LoadUnsafe(ref wp, 32);
                        d02 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                        d12 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw));

                        vw = Vector128.LoadUnsafe(ref wp, 48);
                        d03 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                        d13 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va1, vw) + PackedSimd.MultiplyWideningUpper(va1, vw));

                        wp = ref Unsafe.Add(ref wp, 64);
                    }

                    Vector128<float> sw = Vector128.LoadUnsafe(ref swPanelBase, (nuint)(g * 4));
                    f0 += PackedSimd.ConvertToSingle(HorizontalSum4(d00, d01, d02, d03)) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff0 + g)));
                    f1 += PackedSimd.ConvertToSingle(HorizontalSum4(d10, d11, d12, d13)) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff1 + g)));
                }

                ref float y0 = ref Unsafe.Add(ref yRef, i * n + j0);
                (Vector128.LoadUnsafe(ref y0) + f0).StoreUnsafe(ref y0);
                ref float y1 = ref Unsafe.Add(ref y0, n);
                (Vector128.LoadUnsafe(ref y1) + f1).StoreUnsafe(ref y1);
                i += 2;
            }

            if (i < m)
            {
                ref sbyte wp = ref wPanelBase;
                ref sbyte a0 = ref Unsafe.Add(ref qaRef, i * k);
                int saOff0 = i * ng;
                Vector128<float> f0 = Vector128<float>.Zero;

                for (int g = 0; g < ng; g++)
                {
                    Vector128<int> d00 = Vector128<int>.Zero, d01 = Vector128<int>.Zero, d02 = Vector128<int>.Zero, d03 = Vector128<int>.Zero;
                    for (int p = 0; p < group; p += 16)
                    {
                        Vector128<sbyte> va0 = Vector128.LoadUnsafe(ref a0);
                        a0 = ref Unsafe.Add(ref a0, 16);

                        Vector128<sbyte> vw = Vector128.LoadUnsafe(ref wp);
                        d00 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                        vw = Vector128.LoadUnsafe(ref wp, 16);
                        d01 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                        vw = Vector128.LoadUnsafe(ref wp, 32);
                        d02 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));
                        vw = Vector128.LoadUnsafe(ref wp, 48);
                        d03 += PackedSimd.AddPairwiseWidening(PackedSimd.MultiplyWideningLower(va0, vw) + PackedSimd.MultiplyWideningUpper(va0, vw));

                        wp = ref Unsafe.Add(ref wp, 64);
                    }
                    Vector128<float> sw = Vector128.LoadUnsafe(ref swPanelBase, (nuint)(g * 4));
                    f0 += PackedSimd.ConvertToSingle(HorizontalSum4(d00, d01, d02, d03)) * (sw * Vector128.Create(Unsafe.Add(ref saRef, saOff0 + g)));
                }
                ref float y0 = ref Unsafe.Add(ref yRef, i * n + j0);
                (Vector128.LoadUnsafe(ref y0) + f0).StoreUnsafe(ref y0);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void GemmPanel128(ReadOnlySpan<float> a, int m, Span<float> y, int j0, float[] panel, int panelStride)
    {
        ref float aBase = ref MemoryMarshal.GetReference(a);
        ref float pBase = ref panel[0];
        ref float yBase = ref MemoryMarshal.GetReference(y);
        int k = K;
        int n = N;
        int i = 0;
        for (; i <= m - 4; i += 4)
        {
            Vector128<float> z0a = Vector128<float>.Zero, z0b = Vector128<float>.Zero;
            Vector128<float> z1a = Vector128<float>.Zero, z1b = Vector128<float>.Zero;
            Vector128<float> z2a = Vector128<float>.Zero, z2b = Vector128<float>.Zero;
            Vector128<float> z3a = Vector128<float>.Zero, z3b = Vector128<float>.Zero;
            int r0 = i * k, r1 = (i + 1) * k, r2 = (i + 2) * k, r3 = (i + 3) * k;
            for (int p = 0; p < k; p++)
            {
                ref float bp = ref Unsafe.Add(ref pBase, p * panelStride);
                Vector128<float> b0 = Vector128.LoadUnsafe(ref bp);
                Vector128<float> b1 = Vector128.LoadUnsafe(ref Unsafe.Add(ref bp, 4));
                Vector128<float> a0 = Vector128.Create(Unsafe.Add(ref aBase, r0 + p));
                z0a += a0 * b0; z0b += a0 * b1;
                Vector128<float> a1 = Vector128.Create(Unsafe.Add(ref aBase, r1 + p));
                z1a += a1 * b0; z1b += a1 * b1;
                Vector128<float> a2 = Vector128.Create(Unsafe.Add(ref aBase, r2 + p));
                z2a += a2 * b0; z2b += a2 * b1;
                Vector128<float> a3 = Vector128.Create(Unsafe.Add(ref aBase, r3 + p));
                z3a += a3 * b0; z3b += a3 * b1;
            }
            AddStore128Pair(ref yBase, i, j0, n, z0a, z0b);
            AddStore128Pair(ref yBase, i + 1, j0, n, z1a, z1b);
            AddStore128Pair(ref yBase, i + 2, j0, n, z2a, z2b);
            AddStore128Pair(ref yBase, i + 3, j0, n, z3a, z3b);
        }
        for (; i < m; i++)
        {
            Vector128<float> z0a = Vector128<float>.Zero, z0b = Vector128<float>.Zero;
            int r0 = i * k;
            for (int p = 0; p < k; p++)
            {
                ref float bp = ref Unsafe.Add(ref pBase, p * panelStride);
                Vector128<float> a0 = Vector128.Create(Unsafe.Add(ref aBase, r0 + p));
                z0a += a0 * Vector128.LoadUnsafe(ref bp);
                z0b += a0 * Vector128.LoadUnsafe(ref Unsafe.Add(ref bp, 4));
            }
            AddStore128Pair(ref yBase, i, j0, n, z0a, z0b);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void AddStore128(ref float yBase, int row, int j0, int n, Vector128<float> z)
    {
        ref float d0 = ref Unsafe.Add(ref yBase, row * n + j0);
        (Vector128.LoadUnsafe(ref d0) + z).StoreUnsafe(ref d0);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void AddStore128Pair(ref float yBase, int row, int j0, int n, Vector128<float> za, Vector128<float> zb)
    {
        ref float d0 = ref Unsafe.Add(ref yBase, row * n + j0);
        (Vector128.LoadUnsafe(ref d0) + za).StoreUnsafe(ref d0);
        ref float d1 = ref Unsafe.Add(ref d0, 4);
        (Vector128.LoadUnsafe(ref d1) + zb).StoreUnsafe(ref d1);
    }

    void GemmPanelAvx2(ReadOnlySpan<float> a, int m, Span<float> y, int j0, float[] panel, bool fma, int panelStride, int width)
    {
        // width is 8 for full Vector256 store; if somehow less, fall back.
        if (width < PanelAvx2)
        {
            GemmPanelScalar(a, m, y, j0, width, panel, panelStride, 0);
            return;
        }
        int i = 0;
        for (; i + Mr <= m; i += Mr)
            KernelAvx2_Mx8(a, i, Mr, y, j0, panel, fma, panelStride);
        for (; i + 4 <= m; i += 4)
            KernelAvx2_Mx8(a, i, 4, y, j0, panel, fma, panelStride);
        for (; i < m; i++)
            KernelAvx2_Mx8(a, i, 1, y, j0, panel, fma, panelStride);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void KernelAvx2_Mx8(ReadOnlySpan<float> a, int i0, int rows, Span<float> y, int j0, float[] panel, bool fma, int panelStride)
    {
        Vector256<float> z0 = Vector256<float>.Zero, z1 = Vector256<float>.Zero, z2 = Vector256<float>.Zero, z3 = Vector256<float>.Zero;
        Vector256<float> z4 = Vector256<float>.Zero, z5 = Vector256<float>.Zero, z6 = Vector256<float>.Zero, z7 = Vector256<float>.Zero;

        ref float aBase = ref MemoryMarshal.GetReference(a);
        ref float pBase = ref panel[0];
        int k = K;

        for (int p = 0; p < k; p++)
        {
            Vector256<float> bv = Vector256.LoadUnsafe(ref Unsafe.Add(ref pBase, p * panelStride));
            if (rows > 0) z0 = Madd(Vector256.Create(Unsafe.Add(ref aBase, i0 * k + p)), bv, z0, fma);
            if (rows > 1) z1 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 1) * k + p)), bv, z1, fma);
            if (rows > 2) z2 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 2) * k + p)), bv, z2, fma);
            if (rows > 3) z3 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 3) * k + p)), bv, z3, fma);
            if (rows > 4) z4 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 4) * k + p)), bv, z4, fma);
            if (rows > 5) z5 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 5) * k + p)), bv, z5, fma);
            if (rows > 6) z6 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 6) * k + p)), bv, z6, fma);
            if (rows > 7) z7 = Madd(Vector256.Create(Unsafe.Add(ref aBase, (i0 + 7) * k + p)), bv, z7, fma);
        }

        AddStore256(y, i0 + 0, j0, z0);
        if (rows > 1) AddStore256(y, i0 + 1, j0, z1);
        if (rows > 2) AddStore256(y, i0 + 2, j0, z2);
        if (rows > 3) AddStore256(y, i0 + 3, j0, z3);
        if (rows > 4) AddStore256(y, i0 + 4, j0, z4);
        if (rows > 5) AddStore256(y, i0 + 5, j0, z5);
        if (rows > 6) AddStore256(y, i0 + 6, j0, z6);
        if (rows > 7) AddStore256(y, i0 + 7, j0, z7);
    }

    void GemmPanelAvx512(ReadOnlySpan<float> a, int m, Span<float> y, int j0, float[] panel)
    {
        int i = 0;
        for (; i + Mr <= m; i += Mr)
            KernelAvx512_Mx16(a, i, Mr, y, j0, panel);
        for (; i + 4 <= m; i += 4)
            KernelAvx512_Mx16(a, i, 4, y, j0, panel);
        for (; i < m; i++)
            KernelAvx512_Mx16(a, i, 1, y, j0, panel);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void KernelAvx512_Mx16(ReadOnlySpan<float> a, int i0, int rows, Span<float> y, int j0, float[] panel)
    {
        Vector512<float> z0 = Vector512<float>.Zero, z1 = Vector512<float>.Zero, z2 = Vector512<float>.Zero, z3 = Vector512<float>.Zero;
        Vector512<float> z4 = Vector512<float>.Zero, z5 = Vector512<float>.Zero, z6 = Vector512<float>.Zero, z7 = Vector512<float>.Zero;
        ref float aBase = ref MemoryMarshal.GetReference(a);
        ref float pBase = ref panel[0];
        int k = K;
        const int ps = PanelAvx512;
        for (int p = 0; p < k; p++)
        {
            Vector512<float> bv = Vector512.LoadUnsafe(ref Unsafe.Add(ref pBase, p * ps));
            if (rows > 0) z0 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, i0 * k + p)), bv, z0);
            if (rows > 1) z1 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 1) * k + p)), bv, z1);
            if (rows > 2) z2 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 2) * k + p)), bv, z2);
            if (rows > 3) z3 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 3) * k + p)), bv, z3);
            if (rows > 4) z4 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 4) * k + p)), bv, z4);
            if (rows > 5) z5 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 5) * k + p)), bv, z5);
            if (rows > 6) z6 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 6) * k + p)), bv, z6);
            if (rows > 7) z7 = Madd512(Vector512.Create(Unsafe.Add(ref aBase, (i0 + 7) * k + p)), bv, z7);
        }
        AddStore512(y, i0 + 0, j0, z0);
        if (rows > 1) AddStore512(y, i0 + 1, j0, z1);
        if (rows > 2) AddStore512(y, i0 + 2, j0, z2);
        if (rows > 3) AddStore512(y, i0 + 3, j0, z3);
        if (rows > 4) AddStore512(y, i0 + 4, j0, z4);
        if (rows > 5) AddStore512(y, i0 + 5, j0, z5);
        if (rows > 6) AddStore512(y, i0 + 6, j0, z6);
        if (rows > 7) AddStore512(y, i0 + 7, j0, z7);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector256<float> Madd(Vector256<float> a, Vector256<float> b, Vector256<float> c, bool fma)
        => fma ? Fma.MultiplyAdd(a, b, c) : Avx.Add(Avx.Multiply(a, b), c);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<float> Madd512(Vector512<float> a, Vector512<float> b, Vector512<float> c)
        => Avx512F.FusedMultiplyAdd(a, b, c);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    void AddStore256(Span<float> y, int row, int j0, Vector256<float> z)
    {
        ref float dst = ref y[row * N + j0];
        Avx.Add(Vector256.LoadUnsafe(ref dst), z).StoreUnsafe(ref dst);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    void AddStore512(Span<float> y, int row, int j0, Vector512<float> z)
    {
        ref float dst = ref y[row * N + j0];
        Avx512F.Add(Vector512.LoadUnsafe(ref dst), z).StoreUnsafe(ref dst);
    }

    /// <summary>Scalar panel GEMM. colOffset shifts into panel columns when finishing a partial AVX2 tile.</summary>
    void GemmPanelScalar(ReadOnlySpan<float> a, int m, Span<float> y, int j0, int width, float[] panel, int panelStride, int colOffset)
    {
        Span<float> acc = stackalloc float[PanelAvx512];
        for (int i = 0; i < m; i++)
        {
            ReadOnlySpan<float> ai = a.Slice(i * K, K);
            Span<float> yi = y.Slice(i * N + j0, width);
            acc.Clear();
            for (int p = 0; p < K; p++)
            {
                float av = ai[p];
                int baseP = p * panelStride + colOffset;
                for (int j = 0; j < width; j++)
                    acc[j] += av * panel[baseP + j];
            }
            for (int j = 0; j < width; j++) yi[j] += acc[j];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void DequantPanel(float[] panel, int j0, int width, int ng, int panelStride)
    {
        int group = Group;
        // Contiguous dequant per output column, then transpose into K x panelStride panel.
        float[] cols = ArrayPool<float>.Shared.Rent(K * width);
        try
        {
            sbyte[] codes = HasFullExpandedCodes ? _codes : GetFullCodes();
            for (int j = 0; j < width; j++)
            {
                int src = j0 + j;
                Span<float> col = cols.AsSpan(j * K, K);
                int codeRow = src * K;
                int scaleRow = src * ng;
                for (int g = 0; g < ng; g++)
                {
                    float scale = _scales[scaleRow + g];
                    int c0 = g * group;
                    int p = 0;
                    ref sbyte code0 = ref codes[codeRow + c0];
                    if (Avx2.IsSupported && group >= 8)
                    {
                        Vector256<float> sv = Vector256.Create(scale);
                        for (; p <= group - 8; p += 8)
                        {
                            Vector128<sbyte> vb = Vector128.LoadUnsafe(ref Unsafe.Add(ref code0, p));
                            Vector256<float> vf = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(vb));
                            Avx.Multiply(vf, sv).StoreUnsafe(ref col[c0 + p]);
                        }
                    }
                    else if (Vector128.IsHardwareAccelerated && group >= 16)
                    {
                        Vector128<float> sv = Vector128.Create(scale);
                        for (; p <= group - 16; p += 16)
                        {
                            Vector128<sbyte> vb = Vector128.LoadUnsafe(ref Unsafe.Add(ref code0, p));
                            (Vector128<short> lo16, Vector128<short> hi16) = Vector128.Widen(vb);
                            (Vector128<int> i0, Vector128<int> i1) = Vector128.Widen(lo16);
                            (Vector128<int> i2, Vector128<int> i3) = Vector128.Widen(hi16);
                            (Vector128.ConvertToSingle(i0) * sv).StoreUnsafe(ref col[c0 + p]);
                            (Vector128.ConvertToSingle(i1) * sv).StoreUnsafe(ref col[c0 + p + 4]);
                            (Vector128.ConvertToSingle(i2) * sv).StoreUnsafe(ref col[c0 + p + 8]);
                            (Vector128.ConvertToSingle(i3) * sv).StoreUnsafe(ref col[c0 + p + 12]);
                        }
                    }
                    for (; p < group; p++)
                        col[c0 + p] = Unsafe.Add(ref code0, p) * scale;
                }
            }

            // Transpose width x K -> panel (K x panelStride, first 'width' columns).
            int r = 0;
            if (Avx.IsSupported && width >= 8)
            {
                for (; r <= width - 8; r += 8)
                {
                    int c = 0;
                    for (; c <= K - 8; c += 8)
                        Transpose8x8ToPanel(cols, panel, width, K, panelStride, r, c);
                    for (; c < K; c++)
                    {
                        for (int rr = 0; rr < 8; rr++)
                            panel[c * panelStride + (r + rr)] = cols[(r + rr) * K + c];
                    }
                }
            }
            for (; r < width; r++)
            {
                ReadOnlySpan<float> col = cols.AsSpan(r * K, K);
                for (int c = 0; c < K; c++)
                    panel[c * panelStride + r] = col[c];
            }

            if (width < panelStride)
            {
                for (int j = width; j < panelStride; j++)
                    for (int p = 0; p < K; p++)
                        panel[p * panelStride + j] = 0;
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(cols);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Transpose8x8ToPanel(float[] cols, float[] panel, int width, int k, int panelStride, int r0, int c0)
    {
        Vector256<float> r0v = Vector256.LoadUnsafe(ref cols[r0 * k + c0]);
        Vector256<float> r1v = Vector256.LoadUnsafe(ref cols[(r0 + 1) * k + c0]);
        Vector256<float> r2v = Vector256.LoadUnsafe(ref cols[(r0 + 2) * k + c0]);
        Vector256<float> r3v = Vector256.LoadUnsafe(ref cols[(r0 + 3) * k + c0]);
        Vector256<float> r4v = Vector256.LoadUnsafe(ref cols[(r0 + 4) * k + c0]);
        Vector256<float> r5v = Vector256.LoadUnsafe(ref cols[(r0 + 5) * k + c0]);
        Vector256<float> r6v = Vector256.LoadUnsafe(ref cols[(r0 + 6) * k + c0]);
        Vector256<float> r7v = Vector256.LoadUnsafe(ref cols[(r0 + 7) * k + c0]);

        Vector256<float> t0 = Avx.UnpackLow(r0v, r1v);
        Vector256<float> t1 = Avx.UnpackHigh(r0v, r1v);
        Vector256<float> t2 = Avx.UnpackLow(r2v, r3v);
        Vector256<float> t3 = Avx.UnpackHigh(r2v, r3v);
        Vector256<float> t4 = Avx.UnpackLow(r4v, r5v);
        Vector256<float> t5 = Avx.UnpackHigh(r4v, r5v);
        Vector256<float> t6 = Avx.UnpackLow(r6v, r7v);
        Vector256<float> t7 = Avx.UnpackHigh(r6v, r7v);

        Vector256<float> s0 = Avx.Shuffle(t0, t2, 0x44);
        Vector256<float> s1 = Avx.Shuffle(t0, t2, 0xEE);
        Vector256<float> s2 = Avx.Shuffle(t1, t3, 0x44);
        Vector256<float> s3 = Avx.Shuffle(t1, t3, 0xEE);
        Vector256<float> s4 = Avx.Shuffle(t4, t6, 0x44);
        Vector256<float> s5 = Avx.Shuffle(t4, t6, 0xEE);
        Vector256<float> s6 = Avx.Shuffle(t5, t7, 0x44);
        Vector256<float> s7 = Avx.Shuffle(t5, t7, 0xEE);

        Vector256<float> o0 = Avx.Permute2x128(s0, s4, 0x20);
        Vector256<float> o1 = Avx.Permute2x128(s1, s5, 0x20);
        Vector256<float> o2 = Avx.Permute2x128(s2, s6, 0x20);
        Vector256<float> o3 = Avx.Permute2x128(s3, s7, 0x20);
        Vector256<float> o4 = Avx.Permute2x128(s0, s4, 0x31);
        Vector256<float> o5 = Avx.Permute2x128(s1, s5, 0x31);
        Vector256<float> o6 = Avx.Permute2x128(s2, s6, 0x31);
        Vector256<float> o7 = Avx.Permute2x128(s3, s7, 0x31);

        ref float d = ref panel[0];
        o0.StoreUnsafe(ref d, (nuint)((c0 + 0) * panelStride + r0));
        o1.StoreUnsafe(ref d, (nuint)((c0 + 1) * panelStride + r0));
        o2.StoreUnsafe(ref d, (nuint)((c0 + 2) * panelStride + r0));
        o3.StoreUnsafe(ref d, (nuint)((c0 + 3) * panelStride + r0));
        o4.StoreUnsafe(ref d, (nuint)((c0 + 4) * panelStride + r0));
        o5.StoreUnsafe(ref d, (nuint)((c0 + 5) * panelStride + r0));
        o6.StoreUnsafe(ref d, (nuint)((c0 + 6) * panelStride + r0));
        o7.StoreUnsafe(ref d, (nuint)((c0 + 7) * panelStride + r0));
    }

public QuantMatrix PermuteColumns(Func<int, int> perm)
    {
        sbyte[] full = GetFullCodes();
        sbyte[] codes = new sbyte[N * K];
        for (int j = 0; j < N; j++)
            for (int p = 0; p < K; p++)
                codes[j * K + p] = full[j * K + perm(p)];
        return new QuantMatrix(N, K, Group, codes, (float[])_scales.Clone(), _isInt4);
    }

    public QuantMatrix SelectRows(ReadOnlySpan<int> rows)
    {
        int n = rows.Length;
        int ng = K / Group;
        sbyte[] full = GetFullCodes();
        sbyte[] codes = new sbyte[n * K];
        float[] scales = new float[n * ng];
        for (int j = 0; j < n; j++)
        {
            int src = rows[j];
            Array.Copy(full, src * K, codes, j * K, K);
            Array.Copy(_scales, src * ng, scales, j * ng, ng);
        }
        return new QuantMatrix(n, K, Group, codes, scales, _isInt4);
    }
}
