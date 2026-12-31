# glimmer-ane

**Muse Glimmer 1.5 30B, whole, on the Neural Engine of a Mac: a quiet local coding agent.**

Every matrix of the model's 52 layers runs on the Neural Engine (ANE), for prompts and
replies alike. The GPU keeps the attention over the full context, the output head and a
small draft model. Compared with the same model on the GPU, the Mac draws about 40% less
power and its fan stays low, for replies 5 to 21% slower.

This is a modified copy of [Splash](https://github.com/incoai/splash) 1.9.3, the
inference engine by incoai, and is not affiliated with it. See
[what changed](#what-changed-from-splash).

## What to expect

Measured on a MacBook Pro with an M6 (12 GPU cores) and 32 GB, against unmodified
Splash 1.9.3 on the GPU with the 3-bit GGUF of the same model:

| | glimmer-ane | Splash, GPU |
| --- | --- | --- |
| Short prompts, replies of 128 tokens | 42 tokens/s | 44 to 45 |
| Medium prompts, replies of 128 tokens | 37.5 tokens/s | 47.6 |
| Power, whole Mac | 28 W | 47 to 49 W |
| Energy a token | 0.66 to 0.75 J | 1.02 to 1.07 J |
| Right answers of 1,130 questions | 994 (88.0%) | 1,006 (89.0%) |

- Each engine used its own draft model. The questions on the GPU ran the same GGUF.
- The accuracy gap, 1.1 points, is within the noise of the test (95% interval:
  -2.4 to +0.3 points).
- Speed depends on the text: the draft guesses code and tool calls better than prose.
  Requests of a coding agent decode at 85 to 107 tokens/s, open questions at about 42.
- The engine takes about 16 GB. The rest stays free for your work.

## Requirements

- An Apple silicon Mac with 32 GB, on macOS 26.4 or later. Only an M6 was tested.
- Xcode with the Metal toolchain, and Python 3.12 to 3.14.
- 23 GB of disk.

## Quick start

```bash
git clone https://github.com/eborges78/glimmer-ane.git
cd glimmer-ane
./glimmer-ane
```

The first run builds the engine and downloads the model: the
[3-bit GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) by
ISTA-DASLab, then the
[Neural Engine programs and the draft](https://huggingface.co/eborges78/glimmer-ane).
macOS then compiles the programs, once, in two to three minutes.

The server speaks the OpenAI and the Anthropic APIs on `http://127.0.0.1:8000`, and
opening that address gives a chat page. The model is `local/glimmer-ane`.

| Option | |
| --- | --- |
| `--images` | Read images too. Off by default. The vision tower downloads 2 GB more and holds 1.6 GB of memory only while it reads an image. |
| `--models DIRECTORY` | Where the files go, `~/Models/glimmer-ane` by default. |
| `--max-context 400K` | A longer context than the default 128K. |
| `--port PORT` | Another port than 8000. |

Any other option goes to the server: see [its documentation](docs/server.md).

Leave the reasoning on. With a thinking budget of 0 the model tends to skip its tool
calls and make up their results.

## How it works

- **Weights the Neural Engine likes.** Each matrix is a table of 64 pairs of 8-bit
  values: 3 bits a weight, with 8-bit inputs. The values were fitted layer by layer to a
  high-precision copy of the model.
- **Few hand-overs.** A decode step runs in 14 programs. Each starts after a layer that
  attends over the full context, which the GPU computes, and runs the next three or four
  layers alone.
- **Up to 32 tokens checked at once.** The draft proposes, the Neural Engine checks.
  Its time is mostly that of reading 9 GB of weights, so checking 32 tokens takes about
  10% longer than checking 16.
- **The token table stays on the SSD**, which saves 2.7 GB of memory.

[The design in detail](docs/internals.md#a-target-on-the-neural-engine) covers the
formats and the measurements.

## Limits

- The Neural Engine is driven through a private macOS framework, as Splash itself does.
  An update of macOS may break it.
- Only Muse Glimmer 1.5 30B has its layers on the Neural Engine. Splash's other models
  still run on the GPU, but use Splash itself for those.
- `dev/tools/neural_layers.py` writes the programs from fitted weights. The code that
  fits them is not here yet.

## What changed from Splash

[Every change since Splash 1.9.3](https://github.com/eborges78/glimmer-ane/compare/0f6074d4...main),
in short:

- the layers of a Muse Glimmer GGUF on the Neural Engine (`runtime/ops/NeuralLayers.*`,
  `runtime/ane/`, `dev/tools/neural_layers.py`);
- up to 32 tokens checked a cycle (`make VERIFY_ROWS=32`);
- DFlash2 drafts stored as GGUF blocks (`dev/tools/gguf_draft.py`), and drafts that go on
  with text copied from the conversation;
- images loaded on demand, model versions switched while serving, and a page of usage
  figures;
- this README, the `glimmer-ane` command and `install/glimmer_ane.py`.

The rest of `docs/` is Splash's own and describes Splash.

## License and credits

[Apache 2.0](LICENSE), as Splash. Third-party notices are in
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

- [Splash](https://github.com/incoai/splash), by incoai: the engine, its kernels and its
  server.
- [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), by
  Meta.
- [GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF),
  by ISTA-DASLab.
- [The draft](https://huggingface.co/zcomputerwiz/dflash-Muse-Glimmer-1.5-30B-Q2_K-tuned),
  by zcomputerwiz.
