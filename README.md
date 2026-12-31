# glimmer-ane

**Muse Glimmer 1.5 30B on the Neural Engine of a Mac: a local coding agent you cannot hear.**

All 52 layers of the model run on the Neural Engine (ANE), for prompts and for replies.
The GPU keeps the attention over the full context, the output head and a small draft model.
At 3 bits a weight, it replies as fast as the 4-bit model on the GPU, for a quarter less
energy, with the fan near its lowest speed.

This is a modified copy of [Splash](https://github.com/incoai/splash) 1.9.3, incoai's
inference engine for Apple silicon. It is not affiliated with incoai.
[What changed](#what-changed-from-splash) is listed below.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bits-dark.svg">
  <img alt="Speed, power, energy and fan speed of the 3-bit model on the Neural Engine, and of the 4-bit and 3-bit models on the GPU" src="docs/assets/bits-light.svg">
</picture>

<sub>MacBook Pro, M6 with 12 GPU cores, 32 GB. Prompts of about 800 tokens, replies of 128,
one at a time. [Method](#how-it-was-measured).</sub>

## Why the Neural Engine

A coding agent works for minutes at a time, on a laptop you are using for something else.
The speed of one reply matters less than what the Mac is like to work on meanwhile.

- **Quiet.** Ten minutes of coding prompts without a break: the fan stays around 3,000 rpm,
  against 6,600 with the same model on the GPU. The GPU was 9% faster there, 61 tokens/s
  against 56.
- **Less energy.** The engine adds 27 W to an idle Mac, against 35 W for the 4-bit model on
  the GPU and 45 W for the 3-bit one. That is 23 to 25% less energy a token than the 4-bit
  model, and 31 to 36% less than the 3-bit model on the GPU: as much less for a battery to give.
- **A GPU left mostly free.** It draws 4 W while the model replies, instead of 16 to 23 W.

If you only want the fastest reply, use [Splash](https://github.com/incoai/splash) on the
GPU: with the 3-bit model it is 3 to 25% faster.

## Why 3 bits

To produce text, the chip reads every weight of the model again and again. On an M6 the
memory sets the pace, not the arithmetic: alone, the Neural Engine reads weights at 119 to
130 GB/s, whatever their format. Fewer bits mean less to read.

| | 8-bit | 4-bit | 3-bit, GPU | **3-bit, Neural Engine** |
| --- | --- | --- | --- | --- |
| Source | [Q8_0](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) | [Meta's INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | [ISTA's IQ3_XXS](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) | [this project](https://huggingface.co/eborges78/glimmer-ane) |
| Size | 29.6 GB | 15.7 GB | 12.6 GB | 9.5 GB of layers, and the 0.7 GB output head of ISTA's file |
| Fits a 32 GB Mac | No room left for macOS and your tools | Yes | Yes | Yes |
| Right answers of 380 | not run | 334 (87.9%) | 339 to 341 | 331 to 335 |
| Right answers of 1,130 | not run | not run | 1,006 (89.0%) | 994 (88.0%) |
| Short prompts | not run | 41 tokens/s | 43 tokens/s | 42 tokens/s |
| Medium prompts | not run | 37 tokens/s | 48 tokens/s | 38 tokens/s |
| Power the engine adds | not run | 35 W | 44 to 46 W | **26 to 27 W** |
| Energy a token | not run | 0.91 to 1.11 J | 1.09 to 1.20 J | **0.70 to 0.83 J** |

**Does it cost accuracy?** Not measurably on these questions. The 3-bit model on the Neural
Engine gives 1.1 points fewer right answers than the 3-bit model on the GPU, within the noise
of the test (95% interval: -2.4 to +0.3 points), and as many as the 4-bit one. These tests are
too small to see a difference of less than about two points.

For the original 16-bit model, which does not fit this Mac, ISTA-DASLab
[publishes](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF#results) an
average of 93.66 for its 3-bit file against 93.93, over AIME25, GPQA-Diamond and
LiveCodeBench v6. That is their measurement, of their file, not of the weights used here.

## Quick start

You need an Apple silicon Mac with 32 GB, macOS 26.4 or later, Xcode with the Metal
toolchain, Python 3.12 to 3.14 and 35 GB of disk: 23 to download, and about 9 that macOS keeps
of the compiled programs.

```bash
git clone https://github.com/eborges78/glimmer-ane.git
cd glimmer-ane
./glimmer-ane
```

The first run builds the engine and downloads the model. macOS then compiles the programs of
the Neural Engine, once, in two to three minutes. Later starts take a few seconds.

The server speaks the OpenAI and Anthropic APIs on `http://127.0.0.1:8000`, where a browser
finds a chat page. The model is `local/glimmer-ane`.

| Option | |
| --- | --- |
| `--images` | Read images too, off by default. 2 GB more to download, and 1.6 GB of memory only while an image is read. |
| `--models DIRECTORY` | Where the files go: `~/Models/glimmer-ane` by default. |
| `--max-context 400K` | A longer context than the default 128K. |
| `--port PORT` | Another port than 8000. |

Other options go to the server: see [its documentation](docs/server.md).

**Leave the reasoning on**, at `low` or above. With a reasoning budget of 0 the model skipped
its tool in 3 calls of 3 and twice made up the content of the file it was asked to read. At
`low` it called the tool 6 times of 6.

### Which Macs?

| | |
| --- | --- |
| M6, 32 GB | Measured. |
| 24 GB | Should fit, not tested: the engine took 13 to 14.3 GB, the latter with 251,000 tokens of context. Lower `--max-memory` and `--max-context`. |
| 16 GB | Does not fit. |
| M3 to M5 | Not tested. Splash itself needs an M3 or newer. |

## What made it work

Gains are measured on the same M6, each on its own. They do not add up.

| | Effect |
| --- | --- |
| Checking up to 32 proposed tokens at once instead of 16 | The time goes to reading the weights, so a check of 32 takes about 10% longer than one of 16. Without it, a cycle yields about 10% fewer tokens |
| Continuing the draft with text copied from the conversation | 5.5% more tokens a cycle |
| Running a reply in 14 programs instead of layer by layer | About 10 ms less a cycle, of some 110 |
| Splitting the window attention's 32 heads in two | 122 to 118 ms for a check of 32 tokens, with results equal to the bit |
| Waking the GPU just before each program ends | 2.7 ms less a cycle |
| Fitting the weights on long agent sessions, not only on short texts | Tool calls closed wrongly: from 1 in 20 to 1 in 194 |
| Leaving the token table on the SSD | 2.7 GB of memory |
| Loading the vision tower only for an image | 1.6 GB of memory |

### What did not

- **Splitting the attention further.** Four parts gain almost nothing and eight nothing. At 16
  tokens, any split is slower.
- **Sharing the weights between the Neural Engine and the GPU.** Together they read faster,
  164 GB/s against 122, but handing over at each of the 52 layers costs 1.5 to 2 ms, more than
  it gains.
- **4 bits on the Neural Engine.** It reads them no faster than 3 bits, so a third more weights
  would take about a third longer to read. This one is computed, not run.
- **8-bit attention**, and a program for 24 tokens: no gain.
- **Retraining the draft** on a small scale: three tries, all worse than the original.

[The design](docs/internals.md#a-target-on-the-neural-engine) explains the format of the
weights, the programs and how they share the work with the GPU.

## How it was measured

- **Machine:** MacBook Pro, M6 with 12 GPU cores, 32 GB, macOS 27.3.1, plugged in, otherwise
  idle. December 31, 2026.
- **Speed and energy:** 16 short prompts (170 tokens on average) and 6 medium ones (800), twice
  each, in two rounds that agreed within 5%. Replies of 128 tokens, greedy, reasoning at `low`.
  This engine and the same draft model ran all three versions.
- **Power** is the engine's own share: the whole Mac's while it works, less the idle Mac's with
  the model loaded and the screen on (5.6 W). **Energy a token** includes reading the prompt.
- **Accuracy:** questions of GSM8K, CMMLU, HumanEval and IFEval, greedy, reasoning at `low`. The
  ranges are repeated runs.
- **Ten minutes without a break:** an earlier version, based on Splash 1.9.2.
- **Unmodified Splash 1.9.3** with the 3-bit GGUF and Meta's draft model gave 44 to 45 tokens/s
  on the short prompts and 48 on the medium ones: the GPU column is not slowed by the changes
  made here.

Speed depends on the text, as the draft guesses code better than prose. Short tool calls of a
coding agent decode at 85 to 107 tokens/s, open questions at about 42.

## Limits

- The Neural Engine is driven through a private macOS framework, as Splash already does. An
  update of macOS may break it.
- Only Muse Glimmer 1.5 30B runs on the Neural Engine here.
- The code that fits the weights is not published yet. `dev/tools/neural_layers.py` turns fitted
  weights into programs.
- One Mac, one chip. Results from others are welcome in the issues.

## What changed from Splash

[Every change since Splash 1.9.3](https://github.com/eborges78/glimmer-ane/compare/0f6074d4...main):

- the layers of a Muse Glimmer GGUF on the Neural Engine (`runtime/ops/NeuralLayers.*`,
  `runtime/ane/`, `dev/tools/neural_layers.py`);
- up to 32 tokens checked a cycle (`make VERIFY_ROWS=32`);
- DFlash2 drafts stored as GGUF blocks (`dev/tools/gguf_draft.py`), and drafts continued with
  copied text;
- images loaded on demand, versions of a model switched while serving, a page of usage figures;
- this README, the `glimmer-ane` command and `install/glimmer_ane.py`.

The rest of `docs/` is Splash's own and describes Splash.

## License and credits

[Apache 2.0](LICENSE), as Splash. [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) lists the rest.

- [Splash](https://github.com/incoai/splash), by incoai: the engine, its kernels and its server.
- [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), by Meta.
- [GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF), by
  ISTA-DASLab: the output head, the norms and the token table.
- [The draft model](https://huggingface.co/zcomputerwiz/dflash-Muse-Glimmer-1.5-30B-Q2_K-tuned),
  by zcomputerwiz.
