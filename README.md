# TinyAsr.NET

Pure managed .NET 11 port of [Telegram tinyasr](https://github.com/dkaraush/tinyasr): Zipformer2 / Zapformer INT4/INT8 ASR with no ONNX Runtime and no native inference library.

Inference follows the same style as [Magika.NET](https://github.com/huiyuanai709/Magika.NET) / [SimdPaddleOCR](https://github.com/huiyuanai709/SimdPaddleOCR): TZF weights stay packed; Linear layers use SIMD panel GEMM over int8 codes × group scales (or float32 when a tensor is already f32). The Zipformer and Zapformer encoders, decoder (including optional `dec_conv2`), joiner, Silero VAD, greedy and modified beam search (RNN-T / TDT) are hand-written managed code with `System.Numerics.Vector`.

## Status

Implemented for **Zipformer** and **Zapformer** (`arch=zapformer` / `arch=1`) TZF3–TZF7 packs:

- TZF loader (`*.tzf` / `*.tzf.gz`) keeping integer tensors packed
- Packed INT4/INT8 GEMM (`QuantMatrix` + `Linear`) — weights are **not** fully dequantized to f32 at load
- Kaldi log-mel filterbank (80 bins, matching tinyasr)
- Zipformer2 encoder (ConvNeXt embed, attention / nonlin / conv modules)
- Zapformer encoder (`zapformer_v10` causal stacks, angular relative attention, optional conv modules)
- Stateless decoder + optional LSTM hybrid decoder + optional `dec_conv2` (TZF7 Zapformer)
- Joiner + per-language output rows
- Greedy and modified beam search (default beam=4) for RNN-T and TDT
- Silero VAD (v5/v6 16 kHz) via a minimal ONNX weight reader
- `AsrSession`: stream first-pass partials + full-context commit on pause/finish
- Context biasing: `FromPhrases`, `FromSources` / `ExtractPhrases`, RNN-T and **TDT token deltas**
- Optional **end-of-turn head** (`eou_head.*`; present on `en-es-it-pt`, absent on `zh`)
- Managed **tinylid** (TLID v1) and **tinypar** (TPAR4)
- CLI: one-shot transcription and `--session` live mode

Remaining gaps:

- Direct INT4 matmul without expanding codes to int8 panels (still dequant-to-float per panel)
- Bit-exact Zapformer encoder parity on every frame (small FP drift vs Rust; transcripts match)

## Models

Do not commit the large packs. Download from the upstream repo or Hugging Face:

```bash
# example: Chinese (TZF6) and Romance (TZF3)
mkdir -p models
curl -L -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github.raw" \
  -o models/zh.tzf.gz \
  https://api.github.com/repos/dkaraush/tinyasr/contents/models/zh.tzf.gz
curl -L -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github.raw" \
  -o models/en-es-it-pt.tzf.gz \
  https://api.github.com/repos/dkaraush/tinyasr/contents/models/en-es-it-pt.tzf.gz
curl -L -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github.raw" \
  -o models/silero_vad.onnx.gz \
  https://api.github.com/repos/dkaraush/tinyasr/contents/models/silero_vad.onnx.gz
```

Or from [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) when the `.tzf.gz` files are published there.

## Library

```csharp
using TinyAsr.Model;
using TinyAsr.Vad;

AsrModel model = AsrModel.Load("models/zh.tzf.gz");
string text = model.Transcribe("audio.wav", "zh-Hans"); // default beam=4

var ctx = model.BuildContextPhrases("en", new[] { "Durov", "Telegram" });
string biased = model.Transcribe("audio.wav", "en", ctx: ctx);

SileroVad vad = SileroVad.Load("models/silero_vad.onnx.gz");
var session = new AsrSession(model, vad, "zh-Hans");
foreach (AsrEvent ev in session.Push(samples)) { /* Partial / Commit */ }
foreach (AsrEvent ev in session.Finish()) { /* final Commit */ }
```

Audio must be **16 kHz mono PCM WAV (s16)**.

## CLI

```bash
# one-shot (beam defaults to 4)
dotnet run --project src/TinyAsr.Cli -c Release -- models/en-es-it-pt.tzf.gz audio.wav en
dotnet run --project src/TinyAsr.Cli -c Release -- models/en-es-it-pt.tzf.gz audio.wav en --beam 1

# streaming session (Silero VAD + partials)
dotnet run --project src/TinyAsr.Cli -c Release -- --session models/en-es-it-pt.tzf.gz models/silero_vad.onnx.gz audio.wav en
```

## Native AOT packages

The [Native AOT packages](.github/workflows/native-aot.yml) workflow builds self-contained `TinyAsr.Cli` binaries. Run it from the Actions tab (**Run workflow**), or push a `v*` tag to also attach the zips and `SHA256SUMS.txt` to a GitHub Release.

| Package | Platform | CPU requirement |
| --- | --- | --- |
| `tinyasr-linux-x64-avx2` | Linux x64 | AVX2 |
| `tinyasr-linux-x64-avx512` | Linux x64 | AVX-512 |
| `tinyasr-win-x64-avx2` | Windows x64 | AVX2 |
| `tinyasr-win-x64-avx512` | Windows x64 | AVX-512 |
| `tinyasr-osx-arm64` | macOS, Apple Silicon | Apple Silicon |
| `tinyasr-osx-x64-avx2` | macOS, Intel | AVX2 |

Native AOT decides at compile time whether AVX2 or AVX-512 is available, so the x64 builds are separate binaries. Use the AVX-512 package only on a CPU that supports AVX-512; otherwise use AVX2. Models are not included (see [Models](#models)).

```bash
unzip tinyasr-linux-x64-avx2.zip
cd tinyasr-linux-x64-avx2
./TinyAsr.Cli models/zh.tzf.gz audio.wav zh-Hans --beam 4
```

On Windows run `TinyAsr.Cli.exe`. On macOS, if Gatekeeper blocks the downloaded binary, clear the quarantine flag with `xattr -d com.apple.quarantine TinyAsr.Cli`.

## Verification

Against the upstream Rust `tinyasr` on the same clips (Asia/Shanghai box):

| Clip | Lang | .NET (beam 1 & 4) | Rust reference session final |
| --- | --- | --- | --- |
| Kennedy EN (~3.8 s) | en | Ask not what your country can do for you. Ask what you can do for your country. | same |
| Kennedy ZH (~4.8 s) | zh-Hans | 不要问你的国家能为你做什么，而要问你能为你的国家做什么。 | same (char-spaced in Rust UI) |

Load (EN pack) ~0.6 s; one-shot decode ~3.5 s on this Linux box (Release, packed INT GEMM). Session ~7–9 s (stream live partials; one full-context pass at pause/finish).

## Layout

```
src/TinyAsr/          library (net11.0)
src/TinyAsr.Cli/      console
tests/TinyAsr.Tests/  xunit
```

## License

MIT — see [LICENSE](LICENSE). Third-party notices for model / Silero weights: [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
