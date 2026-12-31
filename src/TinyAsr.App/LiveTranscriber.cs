using TinyAsr.Lid;
using TinyAsr.Model;
using TinyAsr.Vad;

namespace TinyAsr.App;

public enum LiveEventKind { Detected, Partial, Commit, DetectionFailed }

public sealed record LiveEvent(LiveEventKind Kind, string Text, AutoModelChoice? Choice = null);

/// <summary>
/// Streaming transcription for live microphone audio. Audio is buffered until there is
/// enough speech for tinylid to pick the language and model; then the buffered audio and
/// all later audio go through <see cref="AsrSession"/>, which emits partial and commit events.
/// All calls must be made from one thread.
/// </summary>
public sealed class LiveTranscriber
{
    const int Sr = 16000;
    const int DetectAfterSamples = Sr * 2;       // try detection after 2 s
    const int ForceDetectSamples = Sr * 6;       // detect anyway after 6 s
    const float SpeechRms = 0.01f;

    readonly int _beam;
    readonly List<float> _pendingDetect = new();
    LidModel? _lid;
    string? _modelsDir;
    AsrModel? _model;
    AsrSession? _session;
    string _lang = "";
    bool _finished;
    int _sinceDetectAttempt;

    public AutoModelChoice? Choice { get; private set; }
    public string? DetectionError { get; private set; }
    public bool IsFinished => _finished;

    public LiveTranscriber(int beam = AsrModel.DefaultBeam) => _beam = beam;

    /// <summary>Loads tinylid and checks the bundled models directory.</summary>
    public string Prepare()
    {
        _modelsDir = ModelAutoSelect.RequireModelsDirectory();
        _lid = LidModel.Load(ModelAutoSelect.RequireFile(_modelsDir, ModelAutoSelect.LidFile));
        ModelAutoSelect.RequireFile(_modelsDir, ModelAutoSelect.VadFile);
        return _modelsDir;
    }

    public List<LiveEvent> Push(ReadOnlySpan<float> samples)
    {
        var output = new List<LiveEvent>();
        if (_finished || samples.IsEmpty) return output;
        if (_session is not null)
        {
            Collect(_session.Push(samples), output);
            return output;
        }

        foreach (float s in samples) _pendingDetect.Add(s);
        _sinceDetectAttempt += samples.Length;
        if (_pendingDetect.Count >= DetectAfterSamples && _sinceDetectAttempt >= Sr / 2)
        {
            _sinceDetectAttempt = 0;
            bool force = _pendingDetect.Count >= ForceDetectSamples;
            if (force || HasSpeech(_pendingDetect))
                TryStart(output, final: false);
        }
        return output;
    }

    public List<LiveEvent> Finish()
    {
        var output = new List<LiveEvent>();
        if (_finished) return output;
        if (_session is null && _pendingDetect.Count > 0)
            TryStart(output, final: true);
        _finished = true;
        if (_session is not null)
            Collect(_session.Finish(), output);
        return output;
    }

    void TryStart(List<LiveEvent> output, bool final)
    {
        if (_lid is null || _modelsDir is null) Prepare();
        AutoModelChoice choice;
        try
        {
            choice = ModelAutoSelect.Detect(_lid!, _pendingDetect.ToArray(), _modelsDir!);
        }
        catch (AutoModelException ex)
        {
            if (!final)
            {
                // Keep listening; more speech may make the detection confident.
                DetectionError = ex.Message;
                return;
            }
            DetectionError = ex.Message;
            output.Add(new LiveEvent(LiveEventKind.DetectionFailed, ex.Message));
            return;
        }

        DetectionError = null;
        Choice = choice;
        _lang = choice.LanguageCode;
        _model = AsrModel.Load(choice.ModelPath);
        SileroVad vad = SileroVad.Load(ModelAutoSelect.RequireFile(_modelsDir!, ModelAutoSelect.VadFile));
        _session = new AsrSession(_model, vad, _lang, _beam);
        output.Add(new LiveEvent(LiveEventKind.Detected,
            $"{choice.DetectedLanguage} ({choice.Confidence:F2}) -> {choice.ModelFile}, lang={_lang}", choice));
        Collect(_session.Push(_pendingDetect.ToArray()), output);
        _pendingDetect.Clear();
    }

    void Collect(List<AsrEvent> events, List<LiveEvent> output)
    {
        bool chars = _model!.Languages[_model.ResolveLang(_lang)].Units == "char";
        string sep = chars ? "" : " ";
        foreach (AsrEvent ev in events)
        {
            switch (ev)
            {
                case CommitEvent c:
                    output.Add(new LiveEvent(LiveEventKind.Commit, Join(c.Words, sep)));
                    break;
                case PartialEvent p:
                    output.Add(new LiveEvent(LiveEventKind.Partial, Join(p.Open.Concat(p.Tail), sep)));
                    break;
            }
        }
    }

    static string Join(IEnumerable<AsrWord> words, string sep)
    {
        var sb = new System.Text.StringBuilder();
        foreach (AsrWord w in words)
        {
            if (sb.Length > 0 && !w.Join) sb.Append(sep);
            sb.Append(w.Text);
        }
        return sb.ToString();
    }

    static bool HasSpeech(List<float> audio)
    {
        // Any 0.5 s window above the RMS threshold counts as speech.
        const int win = Sr / 2;
        for (int start = 0; start + win <= audio.Count; start += win)
        {
            double sum = 0;
            for (int i = start; i < start + win; i++) sum += audio[i] * audio[i];
            if (Math.Sqrt(sum / win) >= SpeechRms) return true;
        }
        return false;
    }
}
