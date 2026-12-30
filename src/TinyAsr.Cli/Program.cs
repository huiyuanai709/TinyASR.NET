using System.Diagnostics;
using TinyAsr.Audio;
using TinyAsr.Model;
using TinyAsr.Vad;

static int Usage()
{
    Console.Error.WriteLine("usage:");
    Console.Error.WriteLine("  TinyAsr.Cli <model.tzf[.gz]> <audio.wav> [lang] [--beam N]");
    Console.Error.WriteLine("  TinyAsr.Cli --session <model.tzf[.gz]> <vad.onnx[.gz]> <audio.wav> [lang] [--beam N]");
    return 1;
}

if (args.Length < 2) return Usage();

int beam = AsrModel.DefaultBeam;
var positional = new List<string>();
for (int i = 0; i < args.Length; i++)
{
    if (args[i] == "--beam" && i + 1 < args.Length && int.TryParse(args[++i], out int b))
        beam = b;
    else
        positional.Add(args[i]);
}

if (positional.Count >= 1 && positional[0] == "--session")
{
    if (positional.Count < 4) return Usage();
    string modelPath = positional[1];
    string vadPath = positional[2];
    string wavPath = positional[3];
    string lang = positional.Count > 4 ? positional[4] : "";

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
                    Console.WriteLine("commit: " + string.Join(model.Languages[model.ResolveLang(lang)].Units == "char" ? "" : " ", c.Words.Select(w => w.Text)));
                    break;
                case PartialEvent p:
                    var words = p.Open.Concat(p.Tail).ToList();
                    if (words.Count == 0) { Console.WriteLine("partial:"); break; }
                    Console.WriteLine("partial: " + string.Join(model.Languages[model.ResolveLang(lang)].Units == "char" ? "" : " ", words.Select(w => w.Text)));
                    break;
            }
        }
    }
    Dump(sess.Push(audio));
    Dump(sess.Finish());
    Console.WriteLine($"session done in {sw.Elapsed.TotalSeconds:F2}s");
    return 0;
}

if (positional.Count < 2) return Usage();
{
    string modelPath = positional[0];
    string wavPath = positional[1];
    string lang = positional.Count > 2 ? positional[2] : "";

    Console.WriteLine($"loading {modelPath} ...");
    var sw = Stopwatch.StartNew();
    AsrModel model = AsrModel.Load(modelPath);
    Console.WriteLine($"loaded in {sw.Elapsed.TotalSeconds:F2}s langs=[{string.Join(", ", model.Languages.Select(l => l.Code))}]");

    sw.Restart();
    string text = model.Transcribe(wavPath, lang, beam);
    Console.WriteLine($"transcript beam={beam} ({sw.Elapsed.TotalSeconds:F2}s): {text}");
    return 0;
}
