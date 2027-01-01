namespace TinyAsr.Audio;

public static class WavReader
{
    public static float[] ReadMono16k(string path) => ReadMono16k(File.ReadAllBytes(path));

    /// <summary>Reads a 16 kHz mono s16 WAV from memory (browser file picker).</summary>
    public static float[] ReadMono16k(ReadOnlySpan<byte> buf)
    {
        if (buf.Length < 44 || buf[0] != (byte)'R' || buf[8] != (byte)'W')
            throw new InvalidDataException("not a WAV file");
        int i = 12;
        int sr = 0, ch = 0, bps = 0, dataOff = 0, dataLen = 0;
        while (i + 8 <= buf.Length)
        {
            string id = System.Text.Encoding.ASCII.GetString(buf.Slice(i, 4));
            int sz = BitConverter.ToInt32(buf.Slice(i + 4, 4));
            int start = i + 8;
            if (id == "fmt ")
            {
                ch = BitConverter.ToInt16(buf.Slice(start + 2, 2));
                sr = BitConverter.ToInt32(buf.Slice(start + 4, 4));
                bps = BitConverter.ToInt16(buf.Slice(start + 14, 2));
            }
            else if (id == "data")
            {
                dataOff = start;
                dataLen = sz;
                break;
            }
            i = start + sz + (sz & 1);
        }
        if (sr != 16000 || ch != 1 || bps != 16)
            throw new InvalidDataException($"need 16 kHz mono s16, got sr={sr} ch={ch} bps={bps}");
        int n = dataLen / 2;
        if (dataOff + dataLen > buf.Length) throw new InvalidDataException("truncated WAV data chunk");
        float[] samples = new float[n];
        for (int s = 0; s < n; s++)
        {
            short v = BitConverter.ToInt16(buf.Slice(dataOff + s * 2, 2));
            samples[s] = v / 32768f;
        }
        return samples;
    }
}
