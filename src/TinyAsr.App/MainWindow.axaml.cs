using System.Collections.Concurrent;
using TinyAsr.Model;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Threading;

namespace TinyAsr.App;

public partial class MainWindow : Window
{
    readonly ConcurrentQueue<float[]> _queue = new();
    readonly List<string> _committed = new();
    IMicrophoneCapture? _mic;
    LiveTranscriber? _live;
    Thread? _worker;
    volatile bool _recording;
    volatile bool _stopRequested;
    // Last live text shown, and whether a commit came after it. Touched on the UI thread only.
    string _lastPartial = "";
    bool _partialCommitted = true;
    bool _modelsReady;
    // Commits before this recording started; a model switch (Reset) drops only this recording's commits.
    int _recordingStart;

    public MainWindow()
    {
        InitializeComponent();
        Opened += (_, _) => PrepareModels();
        Closing += (_, _) => StopRecording(wait: true);
    }

    void PrepareModels()
    {
        // Runs off the UI thread: missing models are downloaded here, which can take a while.
        RecordButton.IsEnabled = false;
        StatusText.Text = "Loading models...";
        ModelsText.Text = "Models: checking local models and cache " + ModelStore.CacheDirectory;
        Task.Run(() =>
        {
            try
            {
                var probe = new LiveTranscriber { DownloadProgress = ShowDownload };
                string dir = probe.Prepare();
                Ui(() =>
                {
                    ModelsText.Text = "Models: " + dir + " (language and model are chosen automatically; cache " + ModelStore.CacheDirectory + ")";
                    StatusText.Text = "Ready";
                    _modelsReady = true;
                    RecordButton.IsEnabled = true;
                });
            }
            catch (Exception ex)
            {
                Ui(() =>
                {
                    ModelsText.Text = "Models: not available";
                    StatusText.Text = ex.Message;
                    RecordButton.IsEnabled = false;
                });
            }
        });
    }

    void ShowDownload(ModelDownloadProgress p)
    {
        string text = ModelStore.Describe(p);
        Ui(() => StatusText.Text = text);
    }

    void OnRecordClick(object? sender, RoutedEventArgs e)
    {
        if (_recording) StopRecording(wait: false);
        else StartRecording();
    }

    void OnClearClick(object? sender, RoutedEventArgs e)
    {
        _committed.Clear();
        _recordingStart = 0;
        CommittedText.Text = "";
        PartialText.Text = "";
    }

    void StartRecording()
    {
        if (!_modelsReady) return;
        while (_queue.TryDequeue(out _)) { }
        _live = new LiveTranscriber { DownloadProgress = ShowDownload };
        try
        {
            _mic = Microphone.Create();
            _mic.Start(samples => _queue.Enqueue(samples));
        }
        catch (Exception ex)
        {
            _mic?.Dispose();
            _mic = null;
            StatusText.Text = "Microphone error: " + ex.Message;
            return;
        }

        _recording = true;
        _stopRequested = false;
        _lastPartial = "";
        _partialCommitted = true;
        _recordingStart = _committed.Count;
        RecordButton.Content = "Stop recording";
        StatusText.Text = $"Recording ({_mic.Backend}). Detecting language...";
        LanguageText.Text = "Detected language: listening... (starting with the Chinese model)";
        PartialText.Text = "";

        LiveTranscriber live = _live;
        _worker = new Thread(() => Work(live)) { IsBackground = true, Name = "transcribe" };
        _worker.Start();
    }

    void StopRecording(bool wait)
    {
        if (!_recording) return;
        _recording = false;
        try { _mic?.Stop(); } catch (Exception) { }
        _mic?.Dispose();
        _mic = null;
        _stopRequested = true;
        RecordButton.Content = "Start recording";
        RecordButton.IsEnabled = false;
        StatusText.Text = "Finishing...";
        if (wait) _worker?.Join(10000);
    }

    void Work(LiveTranscriber live)
    {
        try
        {
            // Normally already loaded at startup; if a model is missing it is downloaded here, off the UI thread.
            // Audio captured meanwhile waits in the queue.
            live.Prepare();
            while (true)
            {
                bool any = false;
                while (_queue.TryDequeue(out float[]? chunk))
                {
                    any = true;
                    Handle(live.Push(chunk));
                }
                if (_stopRequested && !any && _queue.IsEmpty) break;
                if (!any) Thread.Sleep(20);
            }
            Handle(live.Finish());
            string done = live.Choice is null && live.DetectionError is not null
                ? "Stopped. " + live.DetectionError
                : "Stopped";
            Ui(() => StatusText.Text = done);
        }
        catch (Exception ex)
        {
            Ui(() => StatusText.Text = "Error: " + ex.Message);
        }
        finally
        {
            Ui(() =>
            {
                RecordButton.IsEnabled = _modelsReady;
                // The session commits the open text at finish; if anything was still live and not committed, keep it.
                if (!_partialCommitted && _lastPartial.Any(char.IsLetterOrDigit))
                {
                    _committed.Add(_lastPartial);
                    CommittedText.Text = string.Join(Environment.NewLine, _committed);
                    _partialCommitted = true;
                }
                PartialText.Text = "";
            });
        }
    }

    void Handle(List<LiveEvent> events)
    {
        foreach (LiveEvent ev in events)
        {
            switch (ev.Kind)
            {
                case LiveEventKind.Detected:
                    Ui(() =>
                    {
                        LanguageText.Text = "Detected language: " + ev.Text;
                        StatusText.Text = "Recording";
                    });
                    break;
                case LiveEventKind.Partial:
                    Ui(() =>
                    {
                        PartialText.Text = ev.Text;
                        if (ev.Text.Length > 0)
                        {
                            _lastPartial = ev.Text;
                            _partialCommitted = false;
                        }
                    });
                    break;
                case LiveEventKind.Commit:
                    // Never add a line that is only punctuation (for example a lone "。").
                    if (!ev.Text.Any(char.IsLetterOrDigit)) break;
                    Ui(() =>
                    {
                        _partialCommitted = true;
                        _committed.Add(ev.Text);
                        CommittedText.Text = string.Join(Environment.NewLine, _committed);
                        PartialText.Text = "";
                        CommittedScroll.ScrollToEnd();
                    });
                    break;
                case LiveEventKind.Reset:
                    // The default model was wrong: drop what it showed in this recording.
                    Ui(() =>
                    {
                        if (_committed.Count > _recordingStart)
                            _committed.RemoveRange(_recordingStart, _committed.Count - _recordingStart);
                        CommittedText.Text = string.Join(Environment.NewLine, _committed);
                        PartialText.Text = "";
                        _lastPartial = "";
                        _partialCommitted = true;
                    });
                    break;
                case LiveEventKind.DetectionFailed:
                    Ui(() =>
                    {
                        LanguageText.Text = "Detected language: none";
                        StatusText.Text = ev.Text;
                    });
                    break;
            }
        }
    }

    static void Ui(Action action) => Dispatcher.UIThread.Post(action);
}
