using System.Collections.Concurrent;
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
    bool _modelsReady;

    public MainWindow()
    {
        InitializeComponent();
        Opened += (_, _) => PrepareModels();
        Closing += (_, _) => StopRecording(wait: true);
    }

    void PrepareModels()
    {
        try
        {
            var probe = new LiveTranscriber();
            string dir = probe.Prepare();
            ModelsText.Text = "Models: " + dir + " (language and model are chosen automatically)";
            StatusText.Text = "Ready";
            _modelsReady = true;
        }
        catch (Exception ex)
        {
            ModelsText.Text = "Models: not found";
            StatusText.Text = ex.Message;
            RecordButton.IsEnabled = false;
        }
    }

    void OnRecordClick(object? sender, RoutedEventArgs e)
    {
        if (_recording) StopRecording(wait: false);
        else StartRecording();
    }

    void OnClearClick(object? sender, RoutedEventArgs e)
    {
        _committed.Clear();
        CommittedText.Text = "";
        PartialText.Text = "";
    }

    void StartRecording()
    {
        if (!_modelsReady) return;
        while (_queue.TryDequeue(out _)) { }
        _live = new LiveTranscriber();
        try
        {
            _live.Prepare();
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
        RecordButton.Content = "Stop recording";
        StatusText.Text = $"Recording ({_mic.Backend}). Detecting language...";
        LanguageText.Text = "Detected language: listening...";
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
            string done = live.Choice is null
                ? "Stopped. " + (live.DetectionError ?? "No speech was recognized.")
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
                    Ui(() => PartialText.Text = ev.Text);
                    break;
                case LiveEventKind.Commit:
                    if (ev.Text.Length == 0) break;
                    Ui(() =>
                    {
                        _committed.Add(ev.Text);
                        CommittedText.Text = string.Join(Environment.NewLine, _committed);
                        PartialText.Text = "";
                        CommittedScroll.ScrollToEnd();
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
