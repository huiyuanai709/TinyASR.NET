# TinyAsr.NET

Pure managed .NET 11 port of [Telegram tinyasr](https://github.com/dkaraush/tinyasr): Zipformer2 INT4/INT8 ASR with no ONNX Runtime and no native inference library.

Inference follows the same style as [Magika.NET](https://github.com/huiyuanai709/Magika.NET) / [SimdPaddleOCR](https://github.com/huiyuanai709/SimdPaddleOCR): TZF weights are loaded in C#, integer weights are dequantized to float32 at load, and the Zipformer encoder, decoder, joiner, and greedy (RNN-T / TDT) search are hand-written managed code with `System.Numerics.Vector` GEMM.

## Status

Implemented for **Zipformer** TZF3–TZF7 packs (the common multilingual / Chinese packs):

- TZF loader (`*.tzf` / `*.tzf.gz`)
- Kaldi log-mel filterbank (80 bins, matching tinyasr)
- Zipformer2 encoder (6 stacks, ConvNeXt embed, attention / nonlin / conv modules)
- Stateless decoder + optional LSTM hybrid decoder
- Joiner + per-language output rows
- Greedy RNN-T and TDT decoding
- CLI transcription of 16 kHz mono WAV

Not in this build yet:

- Zapformer (`arch=zapformer` / `arch=1`) packs
- Silero VAD streaming session / live partials
- Beam search and context biasing
- tinylid / tinypar
- Packed INT4 GEMM (weights are dequantized to f32 at load)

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
```

Or from [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) when the `.tzf.gz` files are published there.

## Library

```csharp
using TinyAsr.Model;

AsrModel model = AsrModel.Load("models/zh.tzf.gz");
string text = model.Transcribe("audio.wav", "zh-Hans");
```

Audio must be **16 kHz mono PCM WAV (s16)**.

## CLI

```bash
dotnet run --project src/TinyAsr.Cli -c Release -- models/en-es-it-pt.tzf.gz audio.wav en
```

## Verification

Against the upstream Rust `tinyasr` (built with nightly) on the same clips:

| Clip | Lang | .NET transcript | Rust reference |
| --- | --- | --- | --- |
| Kennedy EN (~3.8 s) | en | Ask not what your country can do for you. Ask what you can do for your country. | same |
| Kennedy ZH (~4.8 s) | zh-Hans | 不要问你的国家能为你做什么，而要问你能为你的国家做什么。 | same (char-spaced in Rust UI) |

Load (EN pack) ~3.7 s; decode ~1.0 s on this Linux box (Release, dequantized f32 weights).

## Layout

```
src/TinyAsr/          library (net11.0)
src/TinyAsr.Cli/      console
tests/TinyAsr.Tests/  xunit
```

## License

Apache-2.0. Upstream tinyasr is Apache-2.0 (Telegram Messenger). See `LICENSE` and `THIRD-PARTY-NOTICES.md`.
