using Avalonia;
using TinyAsr.Audio;
using TinyAsr.Model;

namespace TinyAsr.App;

internal static class Program
{
    [STAThread]
    public static int Main(string[] args)
    {
        // Headless check of the same streaming path the window uses:
        //   TinyAsr.App --transcribe-wav <audio.wav> [--chunk-ms N]
        // Feeds the wav in small chunks, as microphone capture would. Add --realtime to pace them.
        if (args.Length >= 2 && args[0] == "--transcribe-wav")
            return HeadlessWav.Run(args);

        // Checks that the microphone opens and delivers samples:
        //   TinyAsr.App --mic-check [seconds]
        if (args.Length >= 1 && args[0] == "--mic-check")
            return MicCheck.Run(args);

        // Renders the window to a PNG without a microphone, for checking the layout:
        //   TinyAsr.App --screenshot <out.png> [--demo zh|en]
        if (args.Length >= 2 && args[0] == "--screenshot")
        {
            ScreenshotRequest.Path = args[1];
            int demo = Array.IndexOf(args, "--demo");
            if (demo >= 0 && demo + 1 < args.Length) ScreenshotRequest.Demo = args[demo + 1];
        }

        BuildAvaloniaApp().StartWithClassicDesktopLifetime(args);
        return 0;
    }

    public static AppBuilder BuildAvaloniaApp()
        => AppBuilder.Configure<App>()
            .UsePlatformDetect()
            .WithInterFont()
            .LogToTrace();
}

internal static class ScreenshotRequest
{
    public static string? Path;
    public static string? Demo;
}

internal static class HeadlessWav
{
    public static int Run(string[] args)
    {
        int chunkMs = 100;
        for (int i = 2; i < args.Length - 1; i++)
            if (args[i] == "--chunk-ms" && int.TryParse(args[i + 1], out int c) && c > 0) chunkMs = c;

        float[] audio = WavReader.ReadMono16k(args[1]);
        var live = new LiveTranscriber
        {
            DownloadProgress = p => Console.Error.WriteLine(ModelStore.Describe(p)),
        };
        Console.WriteLine("models: " + live.Prepare());
        // --realtime paces the chunks like a microphone, and event times are then wall time too.
        bool realtime = args.Contains("--realtime");
        int chunk = Math.Max(1, Microphone.SampleRate * chunkMs / 1000);
        int partials = 0, commits = 0;
        var doc = new TranscriptDocument();
        doc.StartRecording();
        var clock = System.Diagnostics.Stopwatch.StartNew();
        double audioSeconds = 0;
        void Show(List<LiveEvent> events)
        {
            foreach (LiveEvent e in events)
            {
                string at = $"audio {audioSeconds:F2}s wall {clock.Elapsed.TotalSeconds:F2}s";
                switch (e.Kind)
                {
                    case LiveEventKind.Detected: Console.WriteLine($"detected {at}: " + e.Text); break;
                    case LiveEventKind.Partial: partials++; doc.Partial(e.Text, e.CharUnits); Console.WriteLine($"partial {at}: " + e.Text); break;
                    case LiveEventKind.Commit: commits++; doc.Commit(e.Text, e.CharUnits); Console.WriteLine($"commit {at}: " + e.Text); break;
                    case LiveEventKind.Replace: doc.Replace(e.Text); Console.WriteLine($"replace {at}: " + e.Text.Replace("\n", " / ")); break;
                    case LiveEventKind.DetectionFailed: Console.WriteLine($"detection failed {at}: " + e.Text); break;
                    case LiveEventKind.Reset: doc.Reset(); Console.WriteLine($"reset {at}: default-model text discarded"); break;
                }
            }
        }
        for (int off = 0; off < audio.Length; off += chunk)
        {
            int n = Math.Min(chunk, audio.Length - off);
            if (realtime)
            {
                double due = (off + n) * 1000.0 / Microphone.SampleRate;
                int wait = (int)(due - clock.Elapsed.TotalMilliseconds);
                if (wait > 0) Thread.Sleep(wait);
            }
            audioSeconds = (off + n) / (double)Microphone.SampleRate;
            Show(live.Push(audio.AsSpan(off, n)));
        }
        Show(live.Finish());
        doc.KeepUncommittedPartial();
        Console.WriteLine($"partials={partials} commits={commits}");
        Console.WriteLine("display: " + doc.FullText.Replace("\n", " / "));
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
