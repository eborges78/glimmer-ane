# glimmer-ane

**A 30B coding agent that runs quietly on a 32 GB Mac: its fan at 3,000 rpm instead of 6,600,
about a third less energy than the 3-bit GGUF on the GPU, and 13 to 14 GB of memory.**

glimmer-ane runs Muse Glimmer 1.5 30B, at 3 bits a weight, on the Neural Engine (ANE). Every
weight matrix of the model's 52 layers runs there, for prompts and for replies. The GPU keeps the
attention over the context, the output head and a small draft model.

**Weights:** [eborges78/glimmer-ane](https://huggingface.co/eborges78/glimmer-ane) on Hugging Face.
The [quick start](#quick-start) downloads them.

How it was built: [A 30-billion-parameter AI on a Mac, with the fan near its minimum](https://www.eborges.fr/30b-model-quiet-mac/)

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
  its lowest speed being 2,500, against 6,600 with the 3-bit GGUF on the GPU. The GPU was 9%
  faster there, 61 tokens/s against 56.
- **Less energy.** The engine adds 27 W to an idle Mac, against 44 to 46 W for the 3-bit GGUF on
  the GPU and 35 to 36 W for the 4-bit one. That is 31 to 36% less energy a token than the first,
  and 23 to 25% less than the second. A battery also feeds the screen and the rest: for the whole
  Mac, the saving is 25 to 31%, and 19 to 22%. [With a long context](#with-a-long-context), the
  saving holds against the 3-bit GGUF, and is gone against the 4-bit one around 50,000 tokens.
- **Memory left for your tools.** The engine takes 13 to 14.3 GB. The 4-bit GGUF on the GPU asks
  for 17.4 GB at least, for a 128K context.
- **A GPU left mostly free.** It draws 4 W while the model replies, instead of 16 to 23 W.

**When the GPU is the better choice.** Speed is not the point here: the Neural Engine writes as
fast as the 4-bit GGUF on the GPU, and often slower than the 3-bit one. If you only want speed, use
[Splash](https://github.com/incoai/splash) on the GPU. With the 3-bit model it writes 6 to 25%
faster on short conversations. With four requests at a time, the 4-bit model on the GPU writes
138 tokens/s in all, and the Neural Engine 109 to 117.

## Why 3 bits

To produce text, the chip reads every weight of the model again and again. On an M6 the
memory sets the pace, not the arithmetic: in a test that does nothing else, the Neural Engine
reads weights at 119 to 124 GB/s in 3 bits and 128 to 130 in 8 bits. Fewer bits mean less to
read. It also leaves room for the tools the agent runs.

| | 8-bit | 4-bit | 3-bit, GPU | **3-bit, Neural Engine** |
| --- | --- | --- | --- | --- |
| Source | [Q8_0](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) | [Meta's INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | [ISTA's IQ3_XXS](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) | [this project](https://huggingface.co/eborges78/glimmer-ane) |
| Size | 29.6 GB | 15.7 GB | 12.6 GB | 9.6 GB of layers, and the 0.7 GB output head of ISTA's file |
| Fits a 32 GB Mac | No room left for macOS and your tools | Yes, but not in the 16 GiB we leave the engine: it asks for 17.4 GB at least, for a 128K context | Yes | Yes, in 13 to 14.3 GB |
| Right answers of 380 | not run | 334 (87.9%) | 339 to 341 | 331 to 335 |
| Right answers of 1,130 | not run | not run | 1,006 (89.0%) | 994 (88.0%) |
| Short prompts | not run | 41 tokens/s | 43 tokens/s | 42 tokens/s |
| Medium prompts | not run | 37 tokens/s | 48 tokens/s | 38 tokens/s |
| Power the engine adds | not run | 35 to 36 W | 44 to 46 W | **26 to 27 W** |
| Energy a token | not run | 0.91 to 1.11 J | 1.09 to 1.20 J | **0.70 to 0.83 J** |

**Does it cost accuracy?** Perhaps a little. In each comparison the Neural Engine came out
slightly below the 3-bit model on the GPU: by 1.1 points on the 1,130 questions, which is within
the noise of the test (95% interval: -2.4 to +0.3 points). Against the 4-bit model we found no
difference, but 380 questions cannot show one of less than about 4 points.

For the original 16-bit model, which does not fit this Mac, ISTA-DASLab
[publishes](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF#results) an
average of 93.66 for its 3-bit file against 93.93, over AIME25, GPQA-Diamond and
LiveCodeBench v6, at the `xhigh` reasoning effort. That is their measurement, of their file, not
of the weights used here.

## With a long context

An agent's conversation soon holds tens of thousands of tokens. Energy is the engine's own, above
the idle Mac's.

| | 4-bit, GPU | 3-bit, GPU | **3-bit, Neural Engine** |
| --- | --- | --- | --- |
| Reading 1,600 new tokens | 471 tokens/s, 0.065 J each | 650 tokens/s, 0.060 J | 585 tokens/s, 0.053 J |
| Reading 12,600 | 599 tokens/s, 0.070 J | 750 tokens/s, 0.065 J | 643 tokens/s, 0.044 J |
| Reading 51,000 | 516 tokens/s, 0.081 J | 446 tokens/s, 0.094 J | 603 tokens/s, 0.051 J |
| Writing after 13,700 tokens | 34 tokens/s, 0.95 J each | 38 tokens/s, 1.17 J | 42 tokens/s, 0.71 J |
| Writing after 50,000 | 30 tokens/s, 0.87 J | 36 tokens/s, 1.33 J | 34 tokens/s, 0.83 J |

Against the 3-bit model on the GPU, the Neural Engine saves nearly 40% of the energy of writing at
both lengths. Against the 4-bit model it saves 26% after 13,700 tokens, and still reads for 37%
less after 50,000, but writing there takes about the same: one series of replies put the Neural
Engine 6% above, another 17% below.

The 4-bit model does less work there, for the same time. Its cycle lasts as long as reading its
weights, while the GPU's power follows the tokens it checks: 25 a cycle on the medium prompts, for
18 W, and 15 after 50,000 tokens, for 11 W. The engine picks that number from how sure the draft
is.

An earlier version of the Neural Engine's wrote 23 tokens/s after 251,000 tokens.

<sub>Reading: one prompt of each length, none of it in the cache. Writing: six replies of 400
tokens after 13,700; after 50,000, six of 400, then three of 300, twice. They vary by up to 80% from
one question to the next, so take differences of a few percent as none.</sub>

## Quick start

You need an Apple silicon Mac with 32 GB, macOS 26.4 or later (only 27.3.1 was tested), Xcode
26 or later with a Metal toolchain newer than 26.2, Python 3.12 to 3.14 and 35 GB of disk: 23 to
download, and about 9 that macOS keeps of the compiled programs.

```bash
git clone https://github.com/eborges78/glimmer-ane.git
cd glimmer-ane
./glimmer-ane
```

The first run builds the engine and downloads the model. macOS then compiles the programs of
the Neural Engine in two to three minutes, once, and again after an update of macOS. Other
starts take a few seconds.

The server speaks the OpenAI and Anthropic APIs on `http://127.0.0.1:8000`, where a browser
finds a chat page. The model is `local/glimmer-ane`.

| Option | |
| --- | --- |
| `--images` | Read images too, off by default. 1.7 GB more to download, and 1.6 GB of memory only while an image is read. |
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

Gains are measured on the same M6, each on its own and at different stages of the work. They do
not add up. A cycle is one pass over the weights: it checks the tokens the draft proposes.

| | Effect |
| --- | --- |
| Checking up to 32 proposed tokens at once instead of 16 | The time goes to reading the weights, so a check of 32 takes about 10% longer than one of 16. Without it, a cycle yields about 10% fewer tokens |
| Continuing the draft with text copied from the conversation | 4 to 7% more tokens a cycle |
| Running a reply in 14 programs instead of layer by layer | About 10 ms less a cycle, of some 110 |
| Splitting the window attention's 32 heads in two | 122 to 118 ms for a check of 32 tokens, with results equal to the bit |
| Waking the GPU just before each program ends | 2.7 ms less a cycle |
| Fitting the weights on long agent sessions, not only on short texts | Tool calls closed wrongly: from 9 in 190 to 1 in 194, against none in 571 with the 3-bit GGUF on the GPU. Measured on an earlier fit made the same way |
| Leaving the token table on the SSD | 2.7 GB of memory |
| Loading the vision tower only for an image | 1.6 GB of memory |

### What did not

- **Splitting the attention further.** Four parts gain almost nothing and eight nothing. At 16
  tokens, any split is slower.
- **Sharing each matrix between the Neural Engine and the GPU.** They read from the same memory,
  and handing over at each of the 52 layers costs more than it gains.
- **4 bits on the Neural Engine.** The memory gives them no faster than 3 bits, so a third more
  weights would take about a third longer to read. We did not build that version: this is
  computed.
- **8-bit attention**, and a program for 24 tokens: no gain.
- **Retraining the draft** on a small scale: three tries, all worse than the original.

[The design](docs/internals.md#a-target-on-the-neural-engine) explains the format of the
weights, the programs and how they share the work with the GPU.

## How it was measured

- **Machine:** MacBook Pro, M6 with 12 GPU cores, 32 GB, macOS 27.3.1, plugged in, otherwise
  idle. December 31, 2026.
- **Speed and energy:** 16 short prompts (170 tokens on average) and 6 medium ones (800), twice
  each, in two rounds that agreed within 5%. Replies of 128 tokens, greedy, reasoning at `low`.
  This engine and the same draft model ran all three versions. The draft was tuned by its author
  for the 3-bit GGUF.
- **The start of most prompts came from the engine's cache**, for all three versions alike: 15%
  of the tokens of the short prompts were read, and 29% of the medium ones. An agent works that
  way too, as each turn repeats the conversation. [The long-context table](#with-a-long-context)
  has the speed on new text.
- **Power** is the engine's own share: the whole Mac's while it works, less the idle Mac's with
  the model loaded and the screen on (5.6 W). **Energy a token** includes reading the prompt.
- **Accuracy:** questions of GSM8K, CMMLU, HumanEval and IFEval, greedy, reasoning at `low`. The
  ranges are repeated runs, whose prompts differ by the date they give. The prompts, the 380
  questions and the grader are those of
  [glimmer1.5-30b-ane](#another-way-to-run-it-on-the-neural-engine): we did not choose them.
- **Ten minutes without a break:** an earlier version, based on Splash 1.9.2.
- **Unmodified Splash 1.9.3** with the 3-bit GGUF and Meta's draft model gave 44 to 45 tokens/s
  on the short prompts and 48 on the medium ones: the GPU column is within 3% of it.

Speed depends on the text, as the draft guesses code better than prose: requests that end in a
tool call decoded at 85 to 107 tokens/s, open questions at about 42.

### Another way to run it on the Neural Engine

[glimmer1.5-30b-ane](https://github.com/luokelabs/glimmer1.5-30b-ane), by Luoke Labs, came first. It
runs the same model whole on the Neural Engine, at 4 bits, through Core AI. We ran its version of
December 24, 2026 on this Mac, on its own prompts and questions:

| | Luoke Labs, 4-bit | glimmer-ane, 3-bit |
| --- | --- | --- |
| Short prompts | 29 tokens/s | 42 tokens/s |
| Medium prompts | 29 tokens/s | 38 tokens/s |
| Right answers of 380 | 336 (they publish 339) | 331 to 335 |
| Longest context | 32K | 128K by default, 400K at most |

Its accuracy is as good or slightly better: the difference is within the noise.

## Limits

- The Neural Engine is driven through a private macOS framework, as Splash already does. An
  update of macOS may break it.
- Only Muse Glimmer 1.5 30B runs on the Neural Engine here.
- The weights are fitted by a separate tool, [ane-3bit-calibration](https://github.com/eborges78/ane-3bit-calibration).
  `dev/tools/neural_layers.py` turns them into programs.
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

[CHANGES](CHANGES) lists the files. `docs/` is Splash's, with additions in `internals.md` and
`server.md`, and describes Splash.

## License and credits

[Apache 2.0](LICENSE), as Splash. [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) lists the rest.

- [Splash](https://github.com/incoai/splash), by incoai: the engine, its kernels and its server.
- [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), by Meta.
- [The Neural Engine programs](https://huggingface.co/eborges78/glimmer-ane), made for this project
  from Muse Glimmer.
- [GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF), by
  ISTA-DASLab: the output head, the norms and the token table.
- [The draft model](https://huggingface.co/zcomputerwiz/dflash-Muse-Glimmer-1.5-30B-Q2_K-tuned),
  by zcomputerwiz, from Meta's.
