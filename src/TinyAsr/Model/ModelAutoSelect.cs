using TinyAsr.Lid;

namespace TinyAsr.Model;

/// <summary>Result of automatic language detection and model selection.</summary>
public sealed record AutoModelChoice(
    string DetectedLanguage,
    float Confidence,
    string ModelFile,
    string LanguageCode,
    string ModelsDirectory,
    string? ResolvedModelPath = null)
{
    /// <summary>Full path of the model file (local models/ or the download cache).</summary>
    public string ModelPath => ResolvedModelPath ?? Path.Combine(ModelsDirectory, ModelFile);
}

/// <summary>Thrown when the spoken language cannot be mapped to a bundled model.</summary>
public sealed class AutoModelException : Exception
{
    public AutoModelException(string message) : base(message) { }
}

/// <summary>
/// Finds the bundled models directory and picks an ASR model from the language
/// detected by tinylid, so callers do not have to name a model.
/// </summary>
public static class ModelAutoSelect
{
    public const string LidFile = "tinylid.bin.gz";
    public const string VadFile = "silero_vad.onnx.gz";

    /// <summary>Minimum tinylid probability accepted for automatic selection.</summary>
    public const float MinConfidence = 0.5f;

    public static readonly string[] BundledFiles =
    [
        "zh.tzf.gz", "en-es-it-pt.tzf.gz", "yue.tzf.gz", "ja.tzf.gz",
        "silero_vad.onnx.gz", "tinylid.bin.gz", "tinypar.tpar.gz",
    ];

    /// <summary>
    /// Maps a tinylid language label to a bundled model file and the language code
    /// passed to that model. Returns false for unsupported, "other", or "nospeech".
    /// </summary>
    public static bool TryMapLanguage(string detected, out string modelFile, out string languageCode)
    {
        modelFile = "";
        languageCode = "";
        if (string.IsNullOrWhiteSpace(detected)) return false;
        string d = detected.Trim().ToLowerInvariant();
        switch (d)
        {
            case "zh":
            case "zh-hans":
            case "cmn":
                modelFile = "zh.tzf.gz";
                languageCode = "zh-Hans";
                return true;
            case "zh-hant":
            case "zh-tw":
            case "zh-hk":
                modelFile = "zh.tzf.gz";
                languageCode = "zh-Hant";
                return true;
            case "en":
            case "es":
            case "it":
            case "pt":
                modelFile = "en-es-it-pt.tzf.gz";
                languageCode = d;
                return true;
            case "yue":
                modelFile = "yue.tzf.gz";
                languageCode = "yue";
                return true;
            case "ja":
                modelFile = "ja.tzf.gz";
                languageCode = "ja";
                return true;
            default:
                return false;
        }
    }

    /// <summary>
    /// Looks for a models directory next to the executable first (packaged layout,
    /// and parent folders for a build output under bin/), then under the current
    /// directory and its parents (source tree).
    /// </summary>
    public static string? FindModelsDirectory(string? baseDirectory = null, string? currentDirectory = null)
    {
        baseDirectory ??= AppContext.BaseDirectory;
        currentDirectory ??= Directory.GetCurrentDirectory();
        return Search(baseDirectory) ?? Search(currentDirectory);
    }

    static string? Search(string start)
    {
        string? dir;
        try { dir = Path.GetFullPath(start); }
        catch (Exception) { return null; }
        for (int depth = 0; dir is not null && depth < 8; depth++)
        {
            string candidate = Path.Combine(dir, "models");
            if (File.Exists(Path.Combine(candidate, LidFile)))
                return candidate;
            dir = Path.GetDirectoryName(dir);
        }
        return null;
    }

    public static string RequireModelsDirectory()
        => FindModelsDirectory()
           ?? throw new AutoModelException(
               "Could not find the models directory. Put the bundled models/ folder next to the program or run from a folder that contains it.");

    public static string RequireFile(string modelsDirectory, string file)
    {
        string path = Path.Combine(modelsDirectory, file);
        if (!File.Exists(path))
            throw new AutoModelException($"Required model file is missing: {path}");
        return path;
    }

    /// <summary>
    /// Builds the model choice for an explicitly selected language (zh, zh-Hans, en, es, it, pt, yue, ja, ...)
    /// without running tinylid. Returns false for "auto", empty, or unsupported values.
    /// </summary>
    public static bool TrySelectLanguage(string? language, string modelsDirectory, out AutoModelChoice? choice)
    {
        choice = null;
        if (string.IsNullOrWhiteSpace(language)) return false;
        string lang = language.Trim().ToLowerInvariant();
        if (lang == "auto") return false;
        if (!TryMapLanguage(lang, out string modelFile, out string languageCode)) return false;
        choice = new AutoModelChoice(lang, 1f, modelFile, languageCode, modelsDirectory);
        return true;
    }

    /// <summary>Detects the language of 16 kHz mono audio and selects the matching model.</summary>
    public static AutoModelChoice Detect(float[] audio, string? modelsDirectory = null)
    {
        string dir = modelsDirectory ?? RequireModelsDirectory();
        LidModel lid = LidModel.Load(RequireFile(dir, LidFile));
        return Detect(lid, audio, dir);
    }

    /// <summary>Length of the leading audio prefix tried first for automatic language detection.</summary>
    public const int PrefixDetectSamples = 16000 * 2;

    /// <summary>
    /// Minimum tinylid probability for accepting the language detected on the leading prefix.
    /// Below it, detection falls back to the full audio.
    /// </summary>
    public const float PrefixMinConfidence = 0.85f;

    public static AutoModelChoice Detect(LidModel lid, float[] audio, string modelsDirectory)
    {
        // Short prefix first: on the bundled zh/en/yue/ja samples the first 2 s is detected correctly
        // with high confidence (1.5 s misdetects yue as zh), and it is much cheaper on longer audio.
        if (audio.Length > PrefixDetectSamples + 1600)
        {
            try
            {
                AutoModelChoice prefix = DetectFull(lid, audio[..PrefixDetectSamples], modelsDirectory);
                if (prefix.Confidence >= PrefixMinConfidence)
                    return prefix;
            }
            catch (AutoModelException)
            {
                // Prefix inconclusive: use the full audio below.
            }
        }
        return DetectFull(lid, audio, modelsDirectory);
    }

    static AutoModelChoice DetectFull(LidModel lid, float[] audio, string modelsDirectory)
    {
        if (audio.Length < 1600)
            throw new AutoModelException("Audio is too short to detect the language. Pass a model explicitly.");

        List<(string Lang, float Prob)> top = lid.Top(lid.Predict(audio, LidMode.Fast), 3);
        if (top.Count == 0)
            throw new AutoModelException("Language detection returned no result. Pass a model explicitly.");

        string lang = top[0].Lang;
        float prob = top[0].Prob;
        string seen = string.Join(", ", top.Select(t => $"{t.Lang} {t.Prob:F2}"));

        if (lang is "other" or "nospeech")
            throw new AutoModelException(
                $"Could not identify a supported language (detected {lang}, confidence {prob:F2}; top: {seen}). Pass a model explicitly.");
        if (prob < MinConfidence)
            throw new AutoModelException(
                $"Language detection is too uncertain (detected {lang}, confidence {prob:F2}; top: {seen}). Pass a model explicitly.");
        if (!TryMapLanguage(lang, out string modelFile, out string languageCode))
            throw new AutoModelException(
                $"Detected language '{lang}' (confidence {prob:F2}) is not supported by the bundled models (zh, en, es, it, pt, yue, ja). Pass a model explicitly.");

        // The model file may not be present yet; callers obtain it with ModelStore.Ensure.
        return new AutoModelChoice(lang, prob, modelFile, languageCode, modelsDirectory);
    }
}
