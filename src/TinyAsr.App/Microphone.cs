using System.Runtime.InteropServices;

namespace TinyAsr.App;

/// <summary>Microphone capture delivering 16 kHz mono float samples.</summary>
public interface IMicrophoneCapture : IDisposable
{
    string Backend { get; }
    void Start(Action<float[]> onSamples);
    void Stop();
}

public sealed class MicrophoneException : Exception
{
    public MicrophoneException(string message) : base(message) { }
    public MicrophoneException(string message, Exception inner) : base(message, inner) { }
}

public static class Microphone
{
    public const int SampleRate = 16000;

    public static IMicrophoneCapture Create()
    {
        if (OperatingSystem.IsWindows()) return new WinMmCapture();
        if (OperatingSystem.IsMacOS()) return new AudioQueueCapture();
        if (OperatingSystem.IsLinux()) return new LinuxCapture();
        throw new MicrophoneException("Microphone capture is not supported on this operating system.");
    }

    internal static float[] ToFloat(ReadOnlySpan<byte> pcm16)
    {
        int n = pcm16.Length / 2;
        var samples = new float[n];
        for (int i = 0; i < n; i++)
            samples[i] = (short)(pcm16[2 * i] | (pcm16[2 * i + 1] << 8)) / 32768f;
        return samples;
    }
}

/// <summary>Linux: PulseAudio/PipeWire via libpulse-simple, falling back to ALSA libasound.</summary>
internal sealed class LinuxCapture : IMicrophoneCapture
{
    IMicrophoneCapture? _inner;
    public string Backend => _inner?.Backend ?? "linux";

    public void Start(Action<float[]> onSamples)
    {
        var errors = new List<string>();
        try
        {
            var pulse = new PulseCapture();
            pulse.Start(onSamples);
            _inner = pulse;
            return;
        }
        catch (Exception ex) { errors.Add("PulseAudio: " + ex.Message); }

        try
        {
            var alsa = new AlsaCapture();
            alsa.Start(onSamples);
            _inner = alsa;
            return;
        }
        catch (Exception ex) { errors.Add("ALSA: " + ex.Message); }

        throw new MicrophoneException("Could not open a microphone. " + string.Join(" | ", errors));
    }

    public void Stop() => _inner?.Stop();
    public void Dispose() => _inner?.Dispose();
}

internal sealed class PulseCapture : IMicrophoneCapture
{
    const string Lib = "libpulse-simple.so.0";
    IntPtr _handle;
    Thread? _thread;
    volatile bool _running;

    public string Backend => "PulseAudio";

    [StructLayout(LayoutKind.Sequential)]
    struct PaSampleSpec { public int Format; public uint Rate; public byte Channels; }

    [StructLayout(LayoutKind.Sequential)]
    struct PaBufferAttr { public uint MaxLength, TLength, PreBuf, MinReq, FragSize; }

    [DllImport(Lib)] static extern IntPtr pa_simple_new(IntPtr server, string name, int dir, IntPtr dev, string streamName, ref PaSampleSpec ss, IntPtr map, ref PaBufferAttr attr, out int error);
    [DllImport(Lib)] static extern int pa_simple_read(IntPtr s, byte[] data, UIntPtr bytes, out int error);
    [DllImport(Lib)] static extern int pa_simple_free(IntPtr s);
    [DllImport("libpulse.so.0")] static extern IntPtr pa_strerror(int error);

    static string StrError(int e) => Marshal.PtrToStringUTF8(pa_strerror(e)) ?? ("error " + e);

    public void Start(Action<float[]> onSamples)
    {
        var ss = new PaSampleSpec { Format = 3 /* S16LE */, Rate = Microphone.SampleRate, Channels = 1 };
        // Ask for 100 ms fragments. With the default fragment size the null/monitor
        // sources and some devices deliver data only in large bursts, which delays live text.
        var attr = new PaBufferAttr { MaxLength = uint.MaxValue, TLength = uint.MaxValue, PreBuf = uint.MaxValue, MinReq = uint.MaxValue, FragSize = Microphone.SampleRate / 10 * 2 };
        _handle = pa_simple_new(IntPtr.Zero, "TinyASR", 2 /* RECORD */, IntPtr.Zero, "microphone", ref ss, IntPtr.Zero, ref attr, out int error);
        if (_handle == IntPtr.Zero)
            throw new MicrophoneException("pa_simple_new failed: " + StrError(error));
        _running = true;
        _thread = new Thread(() => Loop(onSamples)) { IsBackground = true, Name = "pulse-capture" };
        _thread.Start();
    }

    void Loop(Action<float[]> onSamples)
    {
        var buf = new byte[Microphone.SampleRate / 10 * 2];
        while (_running)
        {
            int rc = pa_simple_read(_handle, buf, (UIntPtr)buf.Length, out int rerr);
            if (rc < 0) break;
            if (_running) onSamples(Microphone.ToFloat(buf));
        }
    }

    public void Stop()
    {
        _running = false;
        // pa_simple_read blocks for at most one chunk, so the loop exits quickly.
        _thread?.Join(2000);
        if (_handle != IntPtr.Zero) { pa_simple_free(_handle); _handle = IntPtr.Zero; }
    }

    public void Dispose() => Stop();
}

internal sealed class AlsaCapture : IMicrophoneCapture
{
    const string Lib = "libasound.so.2";
    IntPtr _pcm;
    Thread? _thread;
    volatile bool _running;

    public string Backend => "ALSA";

    [DllImport(Lib)] static extern int snd_pcm_open(out IntPtr pcm, string name, int stream, int mode);
    [DllImport(Lib)] static extern int snd_pcm_set_params(IntPtr pcm, int format, int access, uint channels, uint rate, int softResample, uint latency);
    [DllImport(Lib)] static extern long snd_pcm_readi(IntPtr pcm, short[] buffer, ulong size);
    [DllImport(Lib)] static extern int snd_pcm_recover(IntPtr pcm, int err, int silent);
    [DllImport(Lib)] static extern int snd_pcm_drop(IntPtr pcm);
    [DllImport(Lib)] static extern int snd_pcm_close(IntPtr pcm);
    [DllImport(Lib)] static extern IntPtr snd_strerror(int errnum);

    static string Err(int e) => Marshal.PtrToStringUTF8(snd_strerror(e)) ?? ("error " + e);

    public void Start(Action<float[]> onSamples)
    {
        int rc = snd_pcm_open(out _pcm, "default", 1 /* STREAM_CAPTURE */, 0);
        if (rc < 0) throw new MicrophoneException("snd_pcm_open failed: " + Err(rc));
        rc = snd_pcm_set_params(_pcm, 2 /* S16_LE */, 3 /* RW_INTERLEAVED */, 1, Microphone.SampleRate, 1, 100000);
        if (rc < 0)
        {
            snd_pcm_close(_pcm);
            _pcm = IntPtr.Zero;
            throw new MicrophoneException("snd_pcm_set_params failed: " + Err(rc));
        }
        _running = true;
        _thread = new Thread(() => Loop(onSamples)) { IsBackground = true, Name = "alsa-capture" };
        _thread.Start();
    }

    void Loop(Action<float[]> onSamples)
    {
        var buf = new short[Microphone.SampleRate / 10];
        var bytes = new byte[buf.Length * 2];
        while (_running)
        {
            long n = snd_pcm_readi(_pcm, buf, (ulong)buf.Length);
            if (n < 0)
            {
                if (snd_pcm_recover(_pcm, (int)n, 1) < 0) break;
                continue;
            }
            for (int i = 0; i < n; i++)
            {
                bytes[2 * i] = (byte)(buf[i] & 0xff);
                bytes[2 * i + 1] = (byte)((buf[i] >> 8) & 0xff);
            }
            if (_running) onSamples(Microphone.ToFloat(bytes.AsSpan(0, (int)n * 2)));
        }
    }

    public void Stop()
    {
        _running = false;
        if (_pcm != IntPtr.Zero) snd_pcm_drop(_pcm);
        _thread?.Join(2000);
        if (_pcm != IntPtr.Zero) { snd_pcm_close(_pcm); _pcm = IntPtr.Zero; }
    }

    public void Dispose() => Stop();
}

/// <summary>Windows: winmm waveIn.</summary>
internal sealed class WinMmCapture : IMicrophoneCapture
{
    const string Lib = "winmm.dll";
    const int BufferCount = 4;
    const int BufferMs = 100;
    IntPtr _waveIn;
    readonly IntPtr[] _headers = new IntPtr[BufferCount];
    readonly IntPtr[] _buffers = new IntPtr[BufferCount];
    WaveInProc? _callback;
    Action<float[]>? _onSamples;
    volatile bool _running;
    // Set while waveInReset returns the buffers that still hold recorded audio, so the tail is not lost.
    volatile bool _draining;
    readonly int _headerSize = Marshal.SizeOf<WAVEHDR>();
    readonly int _bufferBytes = Microphone.SampleRate * 2 * BufferMs / 1000;

    public string Backend => "Windows waveIn";

    delegate void WaveInProc(IntPtr hwi, uint msg, IntPtr instance, IntPtr param1, IntPtr param2);

    [StructLayout(LayoutKind.Sequential)]
    struct WAVEFORMATEX
    {
        public ushort wFormatTag, nChannels;
        public uint nSamplesPerSec, nAvgBytesPerSec;
        public ushort nBlockAlign, wBitsPerSample, cbSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct WAVEHDR
    {
        public IntPtr lpData;
        public uint dwBufferLength, dwBytesRecorded;
        public IntPtr dwUser;
        public uint dwFlags, dwLoops;
        public IntPtr lpNext, reserved;
    }

    [DllImport(Lib)] static extern int waveInOpen(out IntPtr hwi, uint deviceId, ref WAVEFORMATEX format, WaveInProc callback, IntPtr instance, uint flags);
    [DllImport(Lib)] static extern int waveInPrepareHeader(IntPtr hwi, IntPtr header, int size);
    [DllImport(Lib)] static extern int waveInUnprepareHeader(IntPtr hwi, IntPtr header, int size);
    [DllImport(Lib)] static extern int waveInAddBuffer(IntPtr hwi, IntPtr header, int size);
    [DllImport(Lib)] static extern int waveInStart(IntPtr hwi);
    [DllImport(Lib)] static extern int waveInStop(IntPtr hwi);
    [DllImport(Lib)] static extern int waveInReset(IntPtr hwi);
    [DllImport(Lib)] static extern int waveInClose(IntPtr hwi);

    public void Start(Action<float[]> onSamples)
    {
        _onSamples = onSamples;
        _callback = OnWave;
        var fmt = new WAVEFORMATEX
        {
            wFormatTag = 1, nChannels = 1, nSamplesPerSec = Microphone.SampleRate,
            nAvgBytesPerSec = Microphone.SampleRate * 2, nBlockAlign = 2, wBitsPerSample = 16, cbSize = 0,
        };
        const uint WAVE_MAPPER = 0xFFFFFFFF;
        const uint CALLBACK_FUNCTION = 0x00030000;
        int rc = waveInOpen(out _waveIn, WAVE_MAPPER, ref fmt, _callback, IntPtr.Zero, CALLBACK_FUNCTION);
        if (rc != 0)
            throw new MicrophoneException($"Could not open the microphone (waveInOpen error {rc}). Check that a recording device exists and microphone access is allowed in Windows privacy settings.");
        _running = true;
        for (int i = 0; i < BufferCount; i++)
        {
            _buffers[i] = Marshal.AllocHGlobal(_bufferBytes);
            _headers[i] = Marshal.AllocHGlobal(_headerSize);
            var hdr = new WAVEHDR { lpData = _buffers[i], dwBufferLength = (uint)_bufferBytes };
            Marshal.StructureToPtr(hdr, _headers[i], false);
            waveInPrepareHeader(_waveIn, _headers[i], _headerSize);
            waveInAddBuffer(_waveIn, _headers[i], _headerSize);
        }
        rc = waveInStart(_waveIn);
        if (rc != 0)
        {
            Stop();
            throw new MicrophoneException($"Could not start recording (waveInStart error {rc}).");
        }
    }

    void OnWave(IntPtr hwi, uint msg, IntPtr instance, IntPtr param1, IntPtr param2)
    {
        const uint WIM_DATA = 0x3C0;
        if (msg != WIM_DATA || (!_running && !_draining)) return;
        try
        {
            var hdr = Marshal.PtrToStructure<WAVEHDR>(param1);
            if (hdr.dwBytesRecorded > 0 && _onSamples is not null)
            {
                var bytes = new byte[hdr.dwBytesRecorded];
                Marshal.Copy(hdr.lpData, bytes, 0, bytes.Length);
                _onSamples(Microphone.ToFloat(bytes));
            }
            if (_running) waveInAddBuffer(hwi, param1, _headerSize);
        }
        catch (Exception) { }
    }

    public void Stop()
    {
        if (_waveIn == IntPtr.Zero) return;
        _running = false;
        waveInStop(_waveIn);
        // waveInReset marks the queued buffers done and sends them back with the samples recorded so far.
        _draining = true;
        waveInReset(_waveIn);
        _draining = false;
        for (int i = 0; i < BufferCount; i++)
        {
            if (_headers[i] != IntPtr.Zero)
            {
                waveInUnprepareHeader(_waveIn, _headers[i], _headerSize);
                Marshal.FreeHGlobal(_headers[i]);
                _headers[i] = IntPtr.Zero;
            }
            if (_buffers[i] != IntPtr.Zero) { Marshal.FreeHGlobal(_buffers[i]); _buffers[i] = IntPtr.Zero; }
        }
        waveInClose(_waveIn);
        _waveIn = IntPtr.Zero;
    }

    public void Dispose() => Stop();
}

/// <summary>macOS: Audio Queue Services. Triggers the microphone permission prompt on first use.</summary>
internal sealed class AudioQueueCapture : IMicrophoneCapture
{
    const string Lib = "/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox";
    const int BufferCount = 3;
    IntPtr _queue;
    readonly IntPtr[] _buffers = new IntPtr[BufferCount];
    AudioQueueInputCallback? _callback;
    Action<float[]>? _onSamples;
    volatile bool _running;
    readonly int _bufferBytes = Microphone.SampleRate * 2 / 10;

    public string Backend => "macOS Audio Queue";

    delegate void AudioQueueInputCallback(IntPtr userData, IntPtr queue, IntPtr buffer, IntPtr startTime, uint numPackets, IntPtr packetDesc);

    [StructLayout(LayoutKind.Sequential)]
    struct AudioStreamBasicDescription
    {
        public double mSampleRate;
        public uint mFormatID, mFormatFlags, mBytesPerPacket, mFramesPerPacket, mBytesPerFrame, mChannelsPerFrame, mBitsPerChannel, mReserved;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct AudioQueueBuffer
    {
        public uint mAudioDataBytesCapacity;
        public IntPtr mAudioData;
        public uint mAudioDataByteSize;
        public IntPtr mUserData;
        public uint mPacketDescriptionCapacity;
        public IntPtr mPacketDescriptions;
        public uint mPacketDescriptionCount;
    }

    [DllImport(Lib)] static extern int AudioQueueNewInput(ref AudioStreamBasicDescription format, AudioQueueInputCallback callback, IntPtr userData, IntPtr runLoop, IntPtr runLoopMode, uint flags, out IntPtr queue);
    [DllImport(Lib)] static extern int AudioQueueAllocateBuffer(IntPtr queue, uint size, out IntPtr buffer);
    [DllImport(Lib)] static extern int AudioQueueEnqueueBuffer(IntPtr queue, IntPtr buffer, uint numPackets, IntPtr packetDesc);
    [DllImport(Lib)] static extern int AudioQueueStart(IntPtr queue, IntPtr startTime);
    [DllImport(Lib)] static extern int AudioQueueStop(IntPtr queue, byte immediate);
    [DllImport(Lib)] static extern int AudioQueueDispose(IntPtr queue, byte immediate);

    public void Start(Action<float[]> onSamples)
    {
        _onSamples = onSamples;
        _callback = OnInput;
        var fmt = new AudioStreamBasicDescription
        {
            mSampleRate = Microphone.SampleRate,
            mFormatID = 0x6C70636D, // 'lpcm'
            mFormatFlags = 0x4 | 0x8, // signed integer | packed
            mBytesPerPacket = 2, mFramesPerPacket = 1, mBytesPerFrame = 2,
            mChannelsPerFrame = 1, mBitsPerChannel = 16,
        };
        int rc = AudioQueueNewInput(ref fmt, _callback, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, 0, out _queue);
        if (rc != 0)
            throw new MicrophoneException($"Could not open the microphone (AudioQueueNewInput error {rc}). Allow microphone access in System Settings > Privacy & Security > Microphone.");
        for (int i = 0; i < BufferCount; i++)
        {
            AudioQueueAllocateBuffer(_queue, (uint)_bufferBytes, out _buffers[i]);
            AudioQueueEnqueueBuffer(_queue, _buffers[i], 0, IntPtr.Zero);
        }
        _running = true;
        rc = AudioQueueStart(_queue, IntPtr.Zero);
        if (rc != 0)
        {
            Stop();
            throw new MicrophoneException($"Could not start recording (AudioQueueStart error {rc}). Allow microphone access in System Settings > Privacy & Security > Microphone.");
        }
    }

    void OnInput(IntPtr userData, IntPtr queue, IntPtr buffer, IntPtr startTime, uint numPackets, IntPtr packetDesc)
    {
        if (!_running) return;
        try
        {
            var b = Marshal.PtrToStructure<AudioQueueBuffer>(buffer);
            if (b.mAudioDataByteSize > 0 && _onSamples is not null)
            {
                var bytes = new byte[b.mAudioDataByteSize];
                Marshal.Copy(b.mAudioData, bytes, 0, bytes.Length);
                _onSamples(Microphone.ToFloat(bytes));
            }
            AudioQueueEnqueueBuffer(queue, buffer, 0, IntPtr.Zero);
        }
        catch (Exception) { }
    }

    public void Stop()
    {
        if (_queue == IntPtr.Zero) return;
        _running = false;
        AudioQueueStop(_queue, 1);
        AudioQueueDispose(_queue, 1);
        _queue = IntPtr.Zero;
    }

    public void Dispose() => Stop();
}
