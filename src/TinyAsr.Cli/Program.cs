using System.Diagnostics;
using TinyAsr.Model;

if (args.Length < 2)
{
    Console.Error.WriteLine("usage: TinyAsr.Cli <model.tzf[.gz]> <audio.wav> [lang]");
    return 1;
}

string modelPath = args[0];
string wavPath = args[1];
string lang = args.Length > 2 ? args[2] : "";

Console.WriteLine($"loading {modelPath} ...");
var sw = Stopwatch.StartNew();
AsrModel model = AsrModel.Load(modelPath);
Console.WriteLine($"loaded in {sw.Elapsed.TotalSeconds:F2}s langs=[{string.Join(", ", model.Languages.Select(l => l.Code))}]");

sw.Restart();
string text = model.Transcribe(wavPath, lang);
Console.WriteLine($"transcript ({sw.Elapsed.TotalSeconds:F2}s): {text}");
return 0;
