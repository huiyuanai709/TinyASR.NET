using System.Diagnostics;
using TinyAsr.Audio;
using TinyAsr.Model;
using TinyAsr.Vad;

static int Usage()
{
    Console.Error.WriteLine("usage:");
    Console.Error.WriteLine("  TinyAsr.Cli <audio.wav> [lang] [--beam N]");
    Console.Error.WriteLine("      detects the language with tinylid and picks the matching model automatically");
    Console.Error.WriteLine("  TinyAsr.Cli <model.tzf[.gz]> <audio.wav> [lang] [--beam N]");
    Console.Error.WriteLine("  TinyAsr.Cli --session <audio.wav> [lang] [--beam N]");
    Console.Error.WriteLine("      streaming session with automatic model selection and the Silero VAD");
    Console.Error.WriteLine("  TinyAsr.Cli --session <model.tzf[.gz]> <vad.onnx[.gz]> <audio.wav> [lang] [--beam N]");
    return 1;
}

static bool IsModelPath(string p)
    => p.EndsWith(".tzf", StringComparison.OrdinalIgnoreCase)
    || p.EndsWith(".tzf.gz", StringComparison.OrdinalIgnoreCase);

static bool IsVadPath(string p)
    => p.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase)
    || p.EndsWith(".onnx.gz", StringComparison.OrdinalIgnoreCase);

// Detects the language and returns the model path and language code to use.
static void ReportDownload(ModelDownloadProgress p)
{
    // Progress goes to stderr so stdout stays the transcript.
    if (p.Stage == "progress")
    {
        if (Console.IsErrorRedirected) return;
        Console.Error.Write("\r" + ModelStore.Describe(p) + "   ");
        return;
    }
    if (!Console.IsErrorRedirected) Console.Error.Write("\r" + new string(' ', 100) + "\r");
    Console.Error.WriteLine(ModelStore.Describe(p));
}

static (string ModelPath, string Lang)? AutoSelect(string wavPath, string requestedLang)
{
    // An explicit, supported language selects the model directly and skips tinylid.
    if (ModelAutoSelect.TrySelectLanguage(requestedLang, ModelAutoSelect.FindModelsDirectory() ?? ModelStore.CacheDirectory, out AutoModelChoice? forced) && forced is not null)
    {
        string forcedPath = ModelStore.Ensure(forced.ModelFile, ReportDownload);
        Console.WriteLine($"selected language: {requestedLang} -> {forced.ModelFile}, lang={forced.LanguageCode}");
        return (forcedPath, forced.LanguageCode);
    }
    // tinylid comes from a local models/ folder, the cache, or a download.
    string lidPath = ModelStore.Ensure(ModelAutoSelect.LidFile, ReportDownload);
    string dir = Path.GetDirectoryName(lidPath)!;
    float[] audio = WavReader.ReadMono16k(wavPath);
    AutoModelChoice choice = ModelAutoSelect.Detect(TinyAsr.Lid.LidModel.Load(lidPath), audio, dir);
    string modelPath = ModelStore.Ensure(choice.ModelFile, ReportDownload);
    choice = choice with { ResolvedModelPath = modelPath };
    string lang = requestedLang.Length > 0 ? requestedLang : choice.LanguageCode;
    Console.WriteLine($"detected language: {choice.DetectedLanguage} (confidence {choice.Confidence:F3})");
    Console.WriteLine($"chosen model: {choice.ModelPath} (lang={lang})");
    return (choice.ModelPath, lang);
}

if (args.Length < 1) return Usage();

int beam = AsrModel.DefaultBeam;
var positional = new List<string>();
for (int i = 0; i < args.Length; i++)
{
    if (args[i] == "--beam" && i + 1 < args.Length && int.TryParse(args[++i], out int b))
        beam = b;
    else
        positional.Add(args[i]);
}

if (positional.Count == 0) return Usage();

try
{
if (positional[0] == "--session")
{
    string modelPath, vadPath, wavPath, lang;
    if (positional.Count >= 4 && (IsModelPath(positional[1]) || IsVadPath(positional[2])))
    {
        modelPath = positional[1];
        vadPath = positional[2];
        wavPath = positional[3];
        lang = positional.Count > 4 ? positional[4] : "";
    }
    else if (positional.Count >= 2 && positional.Count <= 3)
    {
        wavPath = positional[1];
        string requested = positional.Count > 2 ? positional[2] : "";
        var picked = AutoSelect(wavPath, requested);
        if (picked is null) return 2;
        modelPath = picked.Value.ModelPath;
        lang = picked.Value.Lang;
        vadPath = ModelStore.Ensure(ModelAutoSelect.VadFile, ReportDownload);
    }
    else return Usage();

    Console.WriteLine($"loading {modelPath} + {vadPath} ...");
    var sw = Stopwatch.StartNew();
    AsrModel model = AsrModel.Load(modelPath);
    SileroVad vad = SileroVad.Load(vadPath);
    Console.WriteLine($"loaded in {sw.Elapsed.TotalSeconds:F2}s langs=[{string.Join(", ", model.Languages.Select(l => l.Code))}]");

    float[] audio = WavReader.ReadMono16k(wavPath);
    var sess = new AsrSession(model, vad, lang, beam);
    sw.Restart();
    void Dump(IEnumerable<AsrEvent> events)
    {
        foreach (AsrEvent ev in events)
        {
            switch (ev)
            {
                case CommitEvent c:
                    Console.WriteLine("commit: " + TinyAsr.Live.TranscriptDocument.RenderWords(c.Words, model.Languages[model.ResolveLang(lang)].Units == "char"));
                    break;
                case PartialEvent p:
                    var words = p.Open.Concat(p.Tail).ToList();
                    if (words.Count == 0) { Console.WriteLine("partial:"); break; }
                    Console.WriteLine("partial: " + TinyAsr.Live.TranscriptDocument.RenderWords(words, model.Languages[model.ResolveLang(lang)].Units == "char"));
                    break;
            }
        }
    }
    Dump(sess.Push(audio));
    Dump(sess.Finish());
    Console.WriteLine($"session done in {sw.Elapsed.TotalSeconds:F2}s");
    return 0;
}

{
    string modelPath, wavPath, lang;
    if (positional.Count >= 2 && (IsModelPath(positional[0]) || (!File.Exists(positional[0]) && File.Exists(positional[1]) && !positional[0].EndsWith(".wav", StringComparison.OrdinalIgnoreCase))))
    {
        modelPath = positional[0];
        wavPath = positional[1];
        lang = positional.Count > 2 ? positional[2] : "";
    }
    else if (positional.Count <= 2)
    {
        wavPath = positional[0];
        string requested = positional.Count > 1 ? positional[1] : "";
        var picked = AutoSelect(wavPath, requested);
        if (picked is null) return 2;
        modelPath = picked.Value.ModelPath;
        lang = picked.Value.Lang;
    }
    else return Usage();

    Console.WriteLine($"loading {modelPath} ...");
    var sw = Stopwatch.StartNew();
    AsrModel model = AsrModel.Load(modelPath);
    Console.WriteLine($"loaded in {sw.Elapsed.TotalSeconds:F2}s langs=[{string.Join(", ", model.Languages.Select(l => l.Code))}]");

    sw.Restart();
    string text = model.Transcribe(wavPath, lang, beam);
    Console.WriteLine($"transcript beam={beam} ({sw.Elapsed.TotalSeconds:F2}s): {text}");
    return 0;
}
}
catch (AutoModelException ex)
{
    Console.Error.WriteLine("error: " + ex.Message);
    return 2;
}
