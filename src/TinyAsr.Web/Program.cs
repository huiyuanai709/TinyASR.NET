using System.Runtime.InteropServices.JavaScript;
using System.Runtime.Versioning;
using System.Text.Json;
using TinyAsr.Audio;
using TinyAsr.Live;
using TinyAsr.Model;

[assembly: SupportedOSPlatform("browser")]

await Task.Delay(Timeout.InfiniteTimeSpan);

[SupportedOSPlatform("browser")]
partial class TinyAsrApi
{
    static LiveTranscriber? _live;
    static readonly TranscriptDocument Doc = new();
    static readonly object Gate = new();

    [JSExport]
    public static void SetCacheImports()
    {
        ModelStore.ByteCache = new BrowserModelCache();
        ModelStore.BrowserDownloader = BrowserFetch.Download;
        string? sameOrigin = BrowserFetch.SameOriginModelsBase();
        if (!string.IsNullOrWhiteSpace(sameOrigin))
            ModelStore.BrowserSameOriginModelsBase = sameOrigin;
    }

    [JSExport]
    public static string Prepare()
    {
        lock (Gate)
        {
            ModelStore.ByteCache ??= new BrowserModelCache();
            ModelStore.BrowserDownloader ??= BrowserFetch.Download;
            _live = new LiveTranscriber { DownloadProgress = ReportDownload };
            string dir = _live.Prepare();
            Doc.Clear();
            Doc.StartRecording();
            return dir;
        }
    }

    [JSExport]
    public static string PushAudio(double[] samples)
    {
        lock (Gate)
        {
            EnsureLive();
            float[] f = new float[samples.Length];
            for (int i = 0; i < samples.Length; i++) f[i] = (float)samples[i];
            return Apply(_live!.Push(f));
        }
    }

    [JSExport]
    public static string Finish()
    {
        lock (Gate)
        {
            EnsureLive();
            Doc.KeepUncommittedPartial();
            string json = Apply(_live!.Finish());
            _live = null;
            return json;
        }
    }

    [JSExport]
    public static string StartMicSession()
    {
        lock (Gate)
        {
            ModelStore.ByteCache ??= new BrowserModelCache();
            ModelStore.BrowserDownloader ??= BrowserFetch.Download;
            _live = new LiveTranscriber { DownloadProgress = ReportDownload };
            _live.Prepare();
            Doc.StartRecording();
            return Snapshot("listening");
        }
    }

    [JSExport]
    public static string TranscribeWav(byte[] wavBytes)
    {
        lock (Gate)
        {
            ModelStore.ByteCache ??= new BrowserModelCache();
            ModelStore.BrowserDownloader ??= BrowserFetch.Download;
            float[] audio = WavReader.ReadMono16k(wavBytes);
            var live = new LiveTranscriber { DownloadProgress = ReportDownload };
            live.Prepare();
            Doc.StartRecording();
            const int chunk = 1600;
            var events = new List<LiveEvent>();
            for (int i = 0; i < audio.Length; i += chunk)
            {
                int n = Math.Min(chunk, audio.Length - i);
                events.AddRange(live.Push(audio.AsSpan(i, n)));
            }
            events.AddRange(live.Finish());
            Doc.KeepUncommittedPartial();
            foreach (LiveEvent e in events) Handle(e);
            AutoModelChoice? choice = live.Choice;
            string? detectionError = live.DetectionError;
            _live = null;
            return Snapshot("done", events, choice, detectionError);
        }
    }

    [JSExport]
    public static string GetSnapshot()
    {
        lock (Gate) return Snapshot(_live is null ? "idle" : (_live.IsFinished ? "finished" : "listening"));
    }

    [JSExport]
    public static void ClearText()
    {
        lock (Gate) Doc.Clear();
    }

    static void EnsureLive()
    {
        if (_live is not null) return;
        ModelStore.ByteCache ??= new BrowserModelCache();
            ModelStore.BrowserDownloader ??= BrowserFetch.Download;
        _live = new LiveTranscriber { DownloadProgress = ReportDownload };
        _live.Prepare();
        Doc.StartRecording();
    }

    static string Apply(List<LiveEvent> events)
    {
        foreach (LiveEvent e in events) Handle(e);
        string state = _live is null ? "idle" : (_live.IsFinished ? "finished" : "listening");
        return Snapshot(state, events);
    }

    static void Handle(LiveEvent e)
    {
        switch (e.Kind)
        {
            case LiveEventKind.Partial: Doc.Partial(e.Text, e.CharUnits); break;
            case LiveEventKind.Commit: Doc.Commit(e.Text, e.CharUnits); break;
            case LiveEventKind.Replace: Doc.Replace(e.Text); break;
            case LiveEventKind.Reset: Doc.Reset(); break;
        }
    }

    static void ReportDownload(ModelDownloadProgress p)
    {
        try
        {
            NotifyDownload(p.FileName, p.Received, p.Total ?? -1d, p.Stage, p.Detail);
        }
        catch (Exception) { }
    }

    static string Snapshot(
        string state,
        List<LiveEvent>? events = null,
        AutoModelChoice? choice = null,
        string? detectionError = null)
    {
        choice ??= _live?.Choice;
        detectionError ??= _live?.DetectionError;
        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream))
        {
            writer.WriteStartObject();
            writer.WriteString("state", state);
            writer.WriteString("text", Doc.CommittedText);
            writer.WriteString("partial", Doc.PartialText);
            writer.WriteString("display", Doc.FullText);
            if (choice is { } c)
            {
                writer.WriteString("language", c.LanguageCode);
                writer.WriteString("model", c.ModelFile);
                writer.WriteNumber("confidence", c.Confidence);
            }
            if (detectionError is { } err)
                writer.WriteString("detectionError", err);
            writer.WritePropertyName("events");
            writer.WriteStartArray();
            if (events is not null)
            {
                foreach (LiveEvent e in events)
                {
                    writer.WriteStartObject();
                    writer.WriteString("kind", e.Kind.ToString());
                    writer.WriteString("text", e.Text);
                    writer.WriteBoolean("charUnits", e.CharUnits);
                    writer.WriteEndObject();
                }
            }
            writer.WriteEndArray();
            writer.WriteEndObject();
        }
        return System.Text.Encoding.UTF8.GetString(stream.ToArray());
    }

    [JSImport("tinyasr.notifyDownload", "main.js")]
    internal static partial void NotifyDownload(string fileName, double received, double total, string stage, string detail);
}

[SupportedOSPlatform("browser")]
sealed partial class BrowserModelCache : IModelByteCache
{
    public byte[]? TryGet(string fileName)
    {
        try
        {
            byte[] data = CacheGet(fileName);
            return data.Length > 0 ? data : null;
        }
        catch (Exception)
        {
            return null;
        }
    }

    public void Set(string fileName, byte[] data)
    {
        try { CacheSet(fileName, data); }
        catch (Exception) { }
    }

    // Empty array means cache miss (JS returns null/undefined mapped carefully in main.js).
    [JSImport("tinyasr.cacheGet", "main.js")]
    internal static partial byte[] CacheGet(string fileName);

    [JSImport("tinyasr.cacheSet", "main.js")]
    internal static partial void CacheSet(string fileName, byte[] data);
}


[SupportedOSPlatform("browser")]
static partial class BrowserFetch
{
    public static byte[] Download(string url) => Fetch(url);

    [JSImport("tinyasr.fetch", "main.js")]
    internal static partial byte[] Fetch(string url);

    [JSImport("tinyasr.sameOriginModelsBase", "main.js")]
    internal static partial string SameOriginModelsBase();
}
