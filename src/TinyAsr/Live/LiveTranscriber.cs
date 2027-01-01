using TinyAsr.Lid;
using TinyAsr.Model;
using TinyAsr.Vad;

namespace TinyAsr.Live;

public enum LiveEventKind { Detected, Partial, Commit, DetectionFailed, Reset, Replace }

/// <summary>One live event. <see cref="CharUnits"/> is true when the model writes characters without spaces (Chinese, Japanese).</summary>
public sealed record LiveEvent(LiveEventKind Kind, string Text, AutoModelChoice? Choice = null, bool CharUnits = true);

/// <summary>
/// Streaming transcription for live microphone audio.
/// Recognition starts at once with a default model (Chinese), so live text appears as soon as the
/// model writes it, as in tinyasr with the language already chosen. All audio is kept while tinylid
/// detects the language; if the detected model or language differs, the default session's output is
/// discarded (<see cref="LiveEventKind.Reset"/>), the detected model replays the kept audio and
/// continues with the audio that follows.
/// On browser WASM, language detection runs on the calling thread (no real thread pool).
/// All calls must be made from one thread.
/// </summary>
public sealed class LiveTranscriber
{
    const int Sr = 16000;
    const int DetectAfterSamples = Sr;           // first detection attempt after 1 s
    const int DetectRetrySamples = Sr * 4 / 10;  // retry every 0.4 s
    const int ForceDetectSamples = Sr * 6;       // accept the best guess after 6 s
    const float SpeechRms = 0.01f;
    const string DefaultModelFile = "zh.tzf.gz";
    const string DefaultLanguage = "zh-Hans";

    sealed record DetectionOutcome(AutoModelChoice? Choice, string? Error, AsrModel? Model, SileroVad? Vad);

    readonly int _beam;
    readonly List<float> _audio = new();
    LidModel? _lid;
    string? _modelsDir;
    SileroVad? _vad;
    AsrModel? _model;
    AsrSession? _session;
    string _lang = "";
    string _modelFile = "";
    bool _finished;
    bool _settled;              // language decided (or given up); kept audio can be dropped
    bool _defaultOutput;        // something from the default session was shown
    int _nextDetectAt = DetectAfterSamples;
    Task<DetectionOutcome>? _detection;
    static readonly object SharedCacheLock = new();
    static LidModel? SharedLid;
    static SileroVad? SharedVad;
    static readonly Dictionary<string, AsrModel> SharedModels = new(StringComparer.OrdinalIgnoreCase);
    readonly Dictionary<string, AsrModel> _loaded = new();
    // Committed pieces of the current model, for tinypar paragraph formatting at finish.
    readonly List<IReadOnlyList<AsrWord>> _pieces = new();
    TinyAsr.Par.TinyPar? _para;
    bool _prepared;

    public AutoModelChoice? Choice { get; private set; }
    public string? DetectionError { get; private set; }
    public bool IsFinished => _finished;
    /// <summary>True once the language has been detected (or detection was given up).</summary>
    public bool LanguageSettled => _settled;

    /// <summary>Receives download progress when a required model is fetched. May be called from a background thread.</summary>
    public Action<ModelDownloadProgress>? DownloadProgress { get; set; }

    public LiveTranscriber(int beam = AsrModel.DefaultBeam) => _beam = beam;

    /// <summary>
    /// Explicitly selected language (zh, en, yue, ja, ...). Null, empty or "auto" keeps automatic
    /// tinylid detection. When set to a supported language, tinylid is not loaded or run.
    /// </summary>
    public string? Language { get; set; }

    bool TryExplicitChoice(string dir, out AutoModelChoice? choice)
        => ModelAutoSelect.TrySelectLanguage(Language, dir, out choice);

    /// <summary>Loads tinylid, the VAD and the default model, downloading any that are missing.</summary>
    public string Prepare()
    {
        // Each file comes from a local models/ folder, the cache / ByteCache, or a download.
        _modelsDir = OperatingSystem.IsBrowser()
            ? ModelStore.CacheDirectory
            : (ModelStore.FindExisting(ModelAutoSelect.LidFile) is string lidPath
                ? Path.GetDirectoryName(lidPath)!
                : ModelStore.CacheDirectory);
        LidModel? cachedLid;
        SileroVad? cachedVad;
        AsrModel? cachedDefault;
        lock (SharedCacheLock)
        {
            cachedLid = SharedLid;
            cachedVad = SharedVad;
            SharedModels.TryGetValue(DefaultModelFile, out cachedDefault);
        }
        if (cachedVad is null)
        {
            byte[] vadBytes = ModelStore.EnsureBytes(ModelAutoSelect.VadFile, DownloadProgress);
            cachedVad = SileroVad.LoadGzip(vadBytes);
            lock (SharedCacheLock) SharedVad = cachedVad;
        }
        bool explicitLanguage = TryExplicitChoice(_modelsDir, out AutoModelChoice? forced);
        if (cachedLid is null && !explicitLanguage)
        {
            byte[] lidBytes = ModelStore.EnsureBytes(ModelAutoSelect.LidFile, DownloadProgress);
            cachedLid = LidModel.LoadGzip(lidBytes);
            lock (SharedCacheLock) SharedLid = cachedLid;
        }
        string startFile = explicitLanguage ? forced!.ModelFile : DefaultModelFile;
        if (startFile == DefaultModelFile)
        {
            if (cachedDefault is null)
            {
                byte[] defaultBytes = ModelStore.EnsureBytes(DefaultModelFile, DownloadProgress);
                cachedDefault = AsrModel.LoadGzip(defaultBytes);
                lock (SharedCacheLock) SharedModels[DefaultModelFile] = cachedDefault;
            }
        }
        else
        {
            lock (SharedCacheLock) SharedModels.TryGetValue(startFile, out cachedDefault);
            if (cachedDefault is null)
            {
                byte[] startBytes = ModelStore.EnsureBytes(startFile, DownloadProgress);
                cachedDefault = AsrModel.LoadGzip(startBytes);
                lock (SharedCacheLock) SharedModels[startFile] = cachedDefault;
            }
        }
        _lid = cachedLid;
        _prepared = true;
        _vad = cachedVad;
        _model = cachedDefault;
        _modelFile = startFile;
        _lang = explicitLanguage ? forced!.LanguageCode : DefaultLanguage;
        if (explicitLanguage)
        {
            // The language is known: no detection, no model switch.
            _settled = true;
            Choice = forced;
        }
        _session = new AsrSession(_model, _vad, _lang, _beam);
        _loaded[_modelFile] = _model;
        // Other language models are loaded on demand when that language is actually needed.
        // Desktop and browser both rely on the decompressed-model cache / IndexedDB so a
        // later switch does not pay for gzip decompression again.
        if (_settled)
            RetainOnlyCurrentModel();
        return _modelsDir;
    }


    /// <summary>
    /// Full-context file transcription for a finished recording (16 kHz mono):
    /// detects the language once with tinylid, loads or reuses the matching ASR model,
    /// and decodes directly without streaming overhead or redundant re-decodes.
    /// Recordings longer than 20 s are segmented at VAD silence/pause boundaries.
    /// </summary>
    public List<LiveEvent> TranscribeFile(float[] audio)
    {
        var output = new List<LiveEvent>();
        _finished = true;
        _settled = true;
        if (audio.Length == 0) return output;

        string dir = OperatingSystem.IsBrowser()
            ? ModelStore.CacheDirectory
            : (ModelStore.FindExisting(ModelAutoSelect.LidFile) is string lidPath
                ? Path.GetDirectoryName(lidPath)!
                : ModelStore.CacheDirectory);
        _modelsDir = dir;

        AutoModelChoice? choice = null;
        string? err = null;
        if (TryExplicitChoice(dir, out AutoModelChoice? forced))
        {
            // Explicit language: skip tinylid entirely.
            choice = forced;
        }
        else
        {
            LidModel? lid;
            lock (SharedCacheLock) lid = SharedLid;
            if (lid is null)
            {
                byte[] lidBytes = ModelStore.EnsureBytes(ModelAutoSelect.LidFile, DownloadProgress);
                lid = LidModel.LoadGzip(lidBytes);
                lock (SharedCacheLock) SharedLid = lid;
            }
            _lid = lid;

            try
            {
                choice = ModelAutoSelect.Detect(lid, audio, dir);
            }
            catch (AutoModelException ex)
            {
                choice = BestEffort(lid, audio, dir);
                if (choice is null) err = ex.Message;
            }
        }

        string modelFile;
        string langCode;
        if (choice is not null)
        {
            Choice = choice;
            DetectionError = null;
            modelFile = choice.ModelFile;
            langCode = choice.LanguageCode;
            output.Add(new LiveEvent(LiveEventKind.Detected,
                $"{choice.DetectedLanguage} ({choice.Confidence:F2}) -> {choice.ModelFile}, lang={langCode}", choice));
        }
        else
        {
            DetectionError = err;
            modelFile = DefaultModelFile;
            langCode = DefaultLanguage;
            if (err is not null)
                output.Add(new LiveEvent(LiveEventKind.DetectionFailed, err));
        }

        AsrModel? model;
        lock (SharedCacheLock) SharedModels.TryGetValue(modelFile, out model);
        if (model is null)
        {
            byte[] modelBytes = ModelStore.EnsureBytes(modelFile, DownloadProgress);
            model = AsrModel.LoadGzip(modelBytes);
            lock (SharedCacheLock) SharedModels[modelFile] = model;
        }
        _model = model;
        _modelFile = modelFile;
        _lang = langCode;
        RetainOnlyCurrentModel();
        bool chars = model.Languages[model.ResolveLang(langCode)].Units == "char";

        const int maxSeg = 20 * Sr;
        if (audio.Length <= maxSeg)
        {
            string text = model.Transcribe(audio, langCode, _beam);
            if (text.Length > 0)
                output.Add(new LiveEvent(LiveEventKind.Commit, text, CharUnits: chars));
            return output;
        }

        // Long recording (> 20 s): segment at VAD silence/pause boundaries (<= 20 s per chunk).
        SileroVad? vad;
        lock (SharedCacheLock) vad = SharedVad;
        if (vad is null)
        {
            byte[] vadBytes = ModelStore.EnsureBytes(ModelAutoSelect.VadFile, DownloadProgress);
            vad = SileroVad.LoadGzip(vadBytes);
            lock (SharedCacheLock) SharedVad = vad;
        }
        var vst = new VadState();
        int nChunks = audio.Length / SileroVad.Chunk;
        bool[] voiced = new bool[nChunks];
        bool vOn = false;
        for (int c = 0; c < nChunks; c++)
        {
            float p = vad.Forward(vst, audio.AsSpan(c * SileroVad.Chunk, SileroVad.Chunk));
            vOn = p > 0.5f || (vOn && p > 0.35f);
            voiced[c] = vOn;
        }

        int pos = 0;
        const int minSeg = 12 * Sr;
        while (pos < audio.Length)
        {
            int end = Math.Min(audio.Length, pos + maxSeg);
            if (end < audio.Length)
            {
                // Find the longest silence run within [pos + minSeg, end] and cut at its midpoint.
                int cLo = (pos + minSeg) / SileroVad.Chunk;
                int cHi = Math.Min(nChunks, end / SileroVad.Chunk);
                int bestMid = -1, bestLen = 0, runStart = -1;
                for (int c = cLo; c < cHi; c++)
                {
                    if (!voiced[c])
                    {
                        if (runStart < 0) runStart = c;
                        int len = c - runStart + 1;
                        if (len > bestLen)
                        {
                            bestLen = len;
                            bestMid = (runStart + c + 1) / 2;
                        }
                    }
                    else
                    {
                        runStart = -1;
                    }
                }
                if (bestMid > 0)
                    end = bestMid * SileroVad.Chunk;
            }
            float[] seg = new float[end - pos];
            Array.Copy(audio, pos, seg, 0, seg.Length);
            string text = model.Transcribe(seg, langCode, _beam);
            if (text.Length > 0)
                output.Add(new LiveEvent(LiveEventKind.Commit, text, CharUnits: chars));
            pos = end;
        }
        return output;
    }

    public List<LiveEvent> Push(ReadOnlySpan<float> samples)
    {
        var output = new List<LiveEvent>();
        if (_finished || samples.IsEmpty) return output;
        if (!_prepared) Prepare();

        if (!_settled)
            foreach (float s in samples) _audio.Add(s);

        Collect(_session!.Push(samples), output);

        if (!_settled)
        {
            ApplyDetection(output, final: false);
            MaybeStartDetection();
        }
        return output;
    }

    public List<LiveEvent> Finish()
    {
        var output = new List<LiveEvent>();
        if (_finished) return output;
        if (!_prepared) Prepare();
        if (!_settled)
        {
            if (_detection is null && _audio.Count > 0)
                StartDetection(force: true);
            if (_detection is not null)
            {
                try { _detection.Wait(); } catch (Exception) { }
                ApplyDetection(output, final: false);
            }
            if (!_settled && _audio.Count > 0)
            {
                // Stopping: decide now on everything recorded, accepting the best supported guess.
                StartDetection(force: true);
                try { _detection!.Wait(); } catch (Exception) { }
                ApplyDetection(output, final: true);
            }
            if (!_settled)
            {
                // Detection never picked a supported language: keep the default model's text.
                _settled = true;
                if (Choice is null && DetectionError is not null && !_defaultOutput)
                    output.Add(new LiveEvent(LiveEventKind.DetectionFailed, DetectionError));
            }
            _audio.Clear();
        }
        _finished = true;
        Collect(_session!.Finish(), output);
        FormatParagraphs(output);
        return output;
    }

    void MaybeStartDetection()
    {
        if (_detection is not null || _audio.Count < _nextDetectAt) return;
        bool force = _audio.Count >= ForceDetectSamples;
        if (!force && !HasSpeech(_audio))
        {
            _nextDetectAt = _audio.Count + DetectRetrySamples;
            return;
        }
        StartDetection(force);
    }

    void StartDetection(bool force)
    {
        float[] snapshot = _audio.ToArray();
        LidModel lid = _lid!;
        string dir = _modelsDir!;
        string currentFile = _modelFile;
        _nextDetectAt = snapshot.Length + DetectRetrySamples;

        DetectionOutcome Run()
        {
            AutoModelChoice? choice;
            try
            {
                choice = ModelAutoSelect.Detect(lid, snapshot, dir);
            }
            catch (AutoModelException ex)
            {
                if (!force) return new DetectionOutcome(null, ex.Message, null, null);
                // Forced: take the top supported language if there is one, else stay on the default model.
                choice = BestEffort(lid, snapshot, dir);
                if (choice is null) return new DetectionOutcome(null, ex.Message, null, null);
            }
            if (choice.ModelFile == currentFile)
                return new DetectionOutcome(choice, null, null, null);
            AsrModel? model;
            lock (_loaded) _loaded.TryGetValue(choice.ModelFile, out model);
            if (model is null)
                lock (SharedCacheLock) SharedModels.TryGetValue(choice.ModelFile, out model);
            if (model is null)
            {
                byte[] modelBytes = ModelStore.EnsureBytes(choice.ModelFile, DownloadProgress);
                choice = choice with { ResolvedModelPath = choice.ModelFile };
                model = AsrModel.LoadGzip(modelBytes);
                lock (SharedCacheLock) SharedModels[choice.ModelFile] = model;
            }
            lock (_loaded) _loaded[choice.ModelFile] = model;
            // Keep using the already-loaded VAD when possible; reload from bytes if needed.
            SileroVad vad = _vad ?? SileroVad.LoadGzip(ModelStore.EnsureBytes(ModelAutoSelect.VadFile, DownloadProgress));
            return new DetectionOutcome(choice, null, model, vad);
        }

        // Browser WASM is single-threaded unless threads are enabled; run detection inline.
        _detection = OperatingSystem.IsBrowser() ? Task.FromResult(Run()) : Task.Run(Run);
        if (force) _nextDetectAt = int.MaxValue;
    }

    static AutoModelChoice? BestEffort(LidModel lid, float[] audio, string dir)
    {
        try
        {
            foreach (var (lang, prob) in lid.Top(lid.Predict(audio, LidMode.Fast), 5))
                if (ModelAutoSelect.TryMapLanguage(lang, out string file, out string code))
                    return new AutoModelChoice(lang, prob, file, code, dir);
        }
        catch (Exception) { }
        return null;
    }

    void ApplyDetection(List<LiveEvent> output, bool final)
    {
        if (_detection is null || !_detection.IsCompleted) return;
        DetectionOutcome outcome;
        try { outcome = _detection.Result; }
        catch (Exception ex) { outcome = new DetectionOutcome(null, ex.Message, null, null); }
        _detection = null;

        if (outcome.Choice is null)
        {
            DetectionError = outcome.Error;
            if (final || _nextDetectAt == int.MaxValue)
            {
                _settled = true;
                if (!_defaultOutput && outcome.Error is not null)
                    output.Add(new LiveEvent(LiveEventKind.DetectionFailed, outcome.Error));
            }
            return;
        }

        AutoModelChoice choice = outcome.Choice;
        DetectionError = null;
        Choice = choice;
        _settled = true;
        bool switchModel = outcome.Model is not null || choice.LanguageCode != _lang;
        if (switchModel)
        {
            _pieces.Clear();
            if (_defaultOutput)
                output.Add(new LiveEvent(LiveEventKind.Reset, ""));
            _model = outcome.Model ?? _model;
            _vad = outcome.Vad ?? _vad;
            _modelFile = choice.ModelFile;
            _lang = choice.LanguageCode;
            _session = new AsrSession(_model!, _vad!, _lang, _beam);
        }
        output.Add(new LiveEvent(LiveEventKind.Detected,
            $"{choice.DetectedLanguage} ({choice.Confidence:F2}) -> {choice.ModelFile}, lang={_lang}", choice));
        if (switchModel)
            Collect(_session!.Push(_audio.ToArray()), output);
        _audio.Clear();
        _defaultOutput = false;
        RetainOnlyCurrentModel();
    }

    void Collect(List<AsrEvent> events, List<LiveEvent> output)
    {
        bool chars = _model!.Languages[_model.ResolveLang(_lang)].Units == "char";
        foreach (AsrEvent ev in events)
        {
            switch (ev)
            {
                case CommitEvent c:
                    string ct = TranscriptDocument.RenderWords(c.Words, chars);
                    if (!_settled && ct.Length > 0) _defaultOutput = true;
                    if (ct.Any(char.IsLetterOrDigit)) _pieces.Add(c.Words);
                    output.Add(new LiveEvent(LiveEventKind.Commit, ct, CharUnits: chars));
                    break;
                case PartialEvent p:
                    string pt = TranscriptDocument.RenderWords(p.Open.Concat(p.Tail), chars);
                    if (!_settled && pt.Length > 0) _defaultOutput = true;
                    output.Add(new LiveEvent(LiveEventKind.Partial, pt, CharUnits: chars));
                    break;
            }
        }
    }

    void FormatParagraphs(List<LiveEvent> output)
    {
        if (_pieces.Count < 2 || _model is null) return;
        int totalChars = 0;
        foreach (var piece in _pieces)
            foreach (string s in TinyAsr.Par.ParaState.SplitTexts(piece.ToList()))
                totalChars += s.EnumerateRunes().Count();
        if (totalChars < TinyAsr.Par.TinyPar.MinParaChars) return;
        try
        {
            if (_para is null)
            {
                byte[] paraBytes = ModelStore.EnsureBytes("tinypar.tpar.gz", DownloadProgress);
                _para = AsrModel.TryLoadParagraphModelBytes(paraBytes);
            }
            if (_para is null) return;
            bool chars = _model.Languages[_model.ResolveLang(_lang)].Units == "char";
            string code = _model.Languages[_model.ResolveLang(_lang)].Code;
            List<AsrWord> formatted = _para.FormatAll(_pieces, code);
            string text = TranscriptDocument.RenderWords(formatted, chars);
            if (text.Length > 0)
                output.Add(new LiveEvent(LiveEventKind.Replace, text, CharUnits: chars));
        }
        catch (Exception)
        {
            // Paragraph formatting is optional; keep the joined text if tinypar cannot be loaded.
        }
    }


    /// <summary>
    /// Drops ASR models that are not the one currently in use from both the instance
    /// cache and the process-wide <see cref="SharedModels"/> table. The active model,
    /// VAD, tinylid and tinypar are kept. Reloading a previously used language reads
    /// decompressed bytes from the desktop cache or the browser IndexedDB path.
    /// </summary>
    public void RetainOnlyCurrentModel()
    {
        string current = _modelFile;
        if (string.IsNullOrEmpty(current)) return;

        lock (_loaded)
        {
            if (_loaded.Count > 1 || (_loaded.Count == 1 && !_loaded.ContainsKey(current)))
            {
                List<string>? drop = null;
                foreach (string key in _loaded.Keys)
                {
                    if (string.Equals(key, current, StringComparison.OrdinalIgnoreCase)) continue;
                    drop ??= new List<string>();
                    drop.Add(key);
                }
                if (drop is not null)
                    foreach (string key in drop) _loaded.Remove(key);
            }
            _loaded[current] = _model!;
        }

        lock (SharedCacheLock)
        {
            List<string>? drop = null;
            foreach (string key in SharedModels.Keys)
            {
                if (string.Equals(key, current, StringComparison.OrdinalIgnoreCase)) continue;
                drop ??= new List<string>();
                drop.Add(key);
            }
            if (drop is not null)
                foreach (string key in drop) SharedModels.Remove(key);
            if (_model is not null)
                SharedModels[current] = _model;
        }
    }

    /// <summary>Test helper: number of ASR models retained on this instance.</summary>
    public int LoadedModelCount
    {
        get { lock (_loaded) return _loaded.Count; }
    }

    /// <summary>Test helper: number of ASR models in the process-wide shared cache.</summary>
    public static int SharedModelCount
    {
        get { lock (SharedCacheLock) return SharedModels.Count; }
    }

    /// <summary>Test helper: clears the process-wide ASR model cache.</summary>
    public static void ClearSharedModelsForTests()
    {
        lock (SharedCacheLock) SharedModels.Clear();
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
