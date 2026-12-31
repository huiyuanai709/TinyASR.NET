using Avalonia;
using TinyAsr.Audio;

namespace TinyAsr.App;

internal static class Program
{
    [STAThread]
    public static int Main(string[] args)
    {
        // Headless check of the same streaming path the window uses:
        //   TinyAsr.App --transcribe-wav <audio.wav> [--chunk-ms N]
        // Feeds the wav in small chunks, as microphone capture would.
        if (args.Length >= 2 && args[0] == "--transcribe-wav")
            return HeadlessWav.Run(args);

        // Checks that the microphone opens and delivers samples:
        //   TinyAsr.App --mic-check [seconds]
        if (args.Length >= 1 && args[0] == "--mic-check")
            return MicCheck.Run(args);

        BuildAvaloniaApp().StartWithClassicDesktopLifetime(args);
        return 0;
    }

    public static AppBuilder BuildAvaloniaApp()
        => AppBuilder.Configure<App>()
            .UsePlatformDetect()
            .WithInterFont()
            .LogToTrace();
}

internal static class HeadlessWav
{
    public static int Run(string[] args)
    {
        int chunkMs = 100;
        for (int i = 2; i < args.Length - 1; i++)
            if (args[i] == "--chunk-ms" && int.TryParse(args[i + 1], out int c) && c > 0) chunkMs = c;

        float[] audio = WavReader.ReadMono16k(args[1]);
        var live = new LiveTranscriber();
        Console.WriteLine("models: " + live.Prepare());
        int chunk = Math.Max(1, Microphone.SampleRate * chunkMs / 1000);
        int partials = 0, commits = 0;
        void Show(List<LiveEvent> events)
        {
            foreach (LiveEvent e in events)
            {
                switch (e.Kind)
                {
                    case LiveEventKind.Detected: Console.WriteLine("detected: " + e.Text); break;
                    case LiveEventKind.Partial: partials++; Console.WriteLine("partial: " + e.Text); break;
                    case LiveEventKind.Commit: commits++; Console.WriteLine("commit: " + e.Text); break;
                    case LiveEventKind.DetectionFailed: Console.WriteLine("detection failed: " + e.Text); break;
                }
            }
        }
        for (int off = 0; off < audio.Length; off += chunk)
            Show(live.Push(audio.AsSpan(off, Math.Min(chunk, audio.Length - off))));
        Show(live.Finish());
        Console.WriteLine($"partials={partials} commits={commits}");
        return live.Choice is null ? 2 : 0;
    }
}

internal static class MicCheck
{
    public static int Run(string[] args)
    {
        int seconds = args.Length > 1 && int.TryParse(args[1], out int s) ? s : 2;
        try
        {
            using IMicrophoneCapture mic = Microphone.Create();
            long samples = 0;
            double peak = 0;
            mic.Start(buf =>
            {
                Interlocked.Add(ref samples, buf.Length);
                foreach (float v in buf) peak = Math.Max(peak, Math.Abs(v));
            });
            Thread.Sleep(TimeSpan.FromSeconds(seconds));
            mic.Stop();
            Console.WriteLine($"mic-check backend={mic.Backend} samples={samples} seconds={samples / (double)Microphone.SampleRate:F2} peak={peak:F3}");
            return samples > 0 ? 0 : 3;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine("mic-check failed: " + ex.Message);
            return 3;
        }
    }
}
