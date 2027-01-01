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


## Web demo (GitHub Pages)

A browser build of the same managed TinyAsr library runs in a Web Worker via .NET WebAssembly (microphone capture uses an AudioWorklet, matching the upstream tinyasr web demo):

- Live site: https://huiyuanai709.github.io/TinyASR.NET/
- Source: [`src/TinyAsr.Web`](src/TinyAsr.Web)
- Audio stays on the device. Missing models are downloaded on first use and cached in IndexedDB (same files as the desktop apps).
- Microphone recording and local audio file transcription are supported.
- CI workflow: [`.github/workflows/github-pages.yml`](.github/workflows/github-pages.yml)

```bash
dotnet workload install wasm-tools
dotnet publish src/TinyAsr.Web/TinyAsr.Web.csproj -c Release -o artifacts/web
# serve artifacts/web/wwwroot with any static file server
```

## Models

The compressed models are committed in [`models/`](models/). Native AOT packages do **not** include them; the programs download the models they need on first use and cache them.

| File | Purpose |
| --- | --- |
| `models/zh.tzf.gz` | Chinese (`zh-Hans`, `zh-Hant`) |
| `models/en-es-it-pt.tzf.gz` | English, Spanish, Italian, Portuguese |
| `models/yue.tzf.gz` | Cantonese |
| `models/ja.tzf.gz` | Japanese |
| `models/silero_vad.onnx.gz` | Silero VAD for streaming sessions |
| `models/tinylid.bin.gz` | tinylid spoken-language identification |
| `models/tinypar.tpar.gz` | tinypar paragraph model |

They come from [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr/tree/main/models).

### Where models are found

For each required file, the CLI and the desktop client look in this order:

1. A local `models/` directory next to the executable or one of its parent directories, then under the current directory or one of its parents. An existing installation that already has `models/` keeps working offline.
2. The per-user cache directory.
3. A download into the cache. The download is written to a temporary `.partial` file and is moved into place only after its SHA-256 matches [`packaging/models.sha256`](packaging/models.sha256). A failed or mismatched download is deleted, and the next source is tried.

Only the files needed for the current run are downloaded:

- Automatic language selection downloads `tinylid.bin.gz` first. The desktop client also downloads `silero_vad.onnx.gz` and the default Chinese model `zh.tzf.gz` at startup, so recognition can start immediately.
- After the language is detected, the matching language model is downloaded if it is not already present (about 30-38 MiB).
- `silero_vad.onnx.gz` is also downloaded for `--session` with automatic model selection.
- `tinypar.tpar.gz` is not downloaded automatically, because the CLI and the desktop client do not use it.
- Passing an explicit model path does not download anything.

Download sources, tried in order:

1. `https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/<file>`
2. `https://raw.githubusercontent.com/huiyuanai709/TinyASR.NET/main/models/<file>`
3. `https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/<file>`

The Hugging Face copies of `zh.tzf.gz`, `tinylid.bin.gz` and `tinypar.tpar.gz` currently differ from the pinned hashes, so those files are rejected from that source and are taken from GitHub instead.

Cache directory:

| OS | Cache directory |
| --- | --- |
| Windows | `%LOCALAPPDATA%\TinyASR\models` |
| macOS | `~/Library/Caches/TinyASR/models` |
| Linux | `$XDG_CACHE_HOME/tinyasr/models`, or `~/.cache/tinyasr/models` |

Environment variables:

- `TINYASR_CACHE`: use this directory instead of the default cache.
- `TINYASR_MODEL_URL`: download from this base URL only (the file name is appended), for example a mirror.

The CLI prints download progress to stderr. The desktop client shows it in the status line, and loads models off the UI thread so the window stays responsive. If a model is missing locally and cannot be downloaded, the program reports which file failed, the sources tried, and the cache directory.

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

Without a model argument, the CLI detects the spoken language with tinylid and picks the matching model. It prints the detected language, the confidence, and the chosen model. If the language is `other`/`nospeech`, unsupported (anything other than zh, en, es, it, pt, yue, ja), or below confidence 0.5, it exits with code 2 and an error instead of guessing.

```bash
# automatic model selection (beam defaults to 4)
TinyAsr.Cli audio.wav
TinyAsr.Cli audio.wav --beam 1

# streaming session, automatic model selection and Silero VAD
TinyAsr.Cli --session audio.wav

# explicit model (unchanged)
TinyAsr.Cli models/en-es-it-pt.tzf.gz audio.wav en
TinyAsr.Cli --session models/en-es-it-pt.tzf.gz models/silero_vad.onnx.gz audio.wav en
```

From source: `dotnet run --project src/TinyAsr.Cli -c Release -- testdata/zh16.wav`.

## Desktop client

`TinyAsr.App` is an Avalonia desktop client. Press **Start recording** to record from the microphone. It starts recognizing immediately with the Chinese model, so live partial text appears while you speak, and detects the language in the background (from about one second of speech). If the detected language needs another model, the text from the Chinese model is replaced by replaying the recorded audio through the detected model and appends committed text when an utterance ends (Silero VAD streaming session). **Stop recording** finishes the last utterance. The detected language, confidence, and chosen model are shown above the transcript.

```bash
dotnet run --project src/TinyAsr.App -c Release
```

Microphone capture uses PulseAudio/PipeWire (`libpulse-simple`, falling back to ALSA) on Linux, winmm on Windows, and Audio Queue on macOS. On macOS the packaged client is `TinyASRLive.app`, which declares `NSMicrophoneUsageDescription`; allow microphone access when asked. If the microphone cannot be opened, the status line shows the error.

Headless checks:

```bash
TinyAsr.App --transcribe-wav audio.wav   # feeds the wav in 100 ms chunks through the live path
TinyAsr.App --mic-check 2               # opens the microphone for 2 seconds and reports captured samples
```

## Native AOT packages

The [Native AOT packages](.github/workflows/native-aot.yml) workflow builds self-contained Native AOT binaries. Run it from the Actions tab (**Run workflow**), or push a `v*` tag to also attach the zips and `SHA256SUMS.txt` to a GitHub Release.

| Package | Platform | CPU requirement |
| --- | --- | --- |
| `tinyasr-linux-x64-avx2` | Linux x64 | AVX2 |
| `tinyasr-win-x64-avx2` | Windows x64 | AVX2 |
| `tinyasr-osx-arm64` | macOS, Apple Silicon | Apple Silicon |
| `tinyasr-osx-x64-avx2` | macOS, Intel | AVX2 |

The x64 packages are Native AOT builds for AVX2, which runs on any x64 CPU with AVX2. Each package contains the `TinyAsr.Cli` command-line tool, the `TinyAsr.App` desktop client (`TinyASRLive.app` on macOS) with its SkiaSharp/HarfBuzz native libraries, and no models. Neither program needs a model argument: missing models are downloaded on first use (see [Models](#models)).

```bash
unzip tinyasr-linux-x64-avx2.zip
cd tinyasr-linux-x64-avx2
./TinyAsr.Cli audio.wav --beam 4          # language and model detected automatically
./TinyAsr.Cli models/zh.tzf.gz audio.wav zh-Hans --beam 4
./TinyAsr.App                            # desktop client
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
src/TinyAsr.App/      Avalonia desktop client (microphone, live text)
tests/TinyAsr.Tests/  xunit
```

## License

MIT — see [LICENSE](LICENSE). Third-party notices for model / Silero weights: [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
