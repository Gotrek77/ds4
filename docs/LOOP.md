# Recurrent-depth loop adapters (DeepSeek V4.1 Flash)

A loop adapter runs a block of middle layers more than once per token,
without changing the model's weights. The published "Looped DeepSeek V4.1
Flash" adapter (`R5-A`, 35.4M parameters) repeats layers 24–35 once more
before the final layers 36–39. It adds three things to the stock model:

- **An entry mix before the repeated pass.** It combines the streams that
  entered the block with the first pass's output.
- **Low-rank (LoRA) corrections on eight projections of every adapted
  layer.** The projections are the four attention projections, the grouped
  output projection and the three shared-expert matrices. Core layers use
  them on the repeated pass only; the final layers use them whenever the
  block is looped.
- **Optional LoopCD before the final layers.** LoopCD pushes the last pass's
  output a little further away from the previous pass's.

With one pass the model is the stock model. The author's write-up and
benchmarks are in [jasontitus/dsv41-loop-eval](https://github.com/jasontitus/dsv41-loop-eval).
That kit and the vLLM `dsv41_loop` plugin in it are the reference this
implementation follows.

## Getting and converting an adapter

The adapter is published as a sushi export directory. Convert it once:

```sh
mkdir -p loop-adapter
curl -fL https://github.com/jasontitus/dsv41-loop-eval/releases/latest/download/dsv41-loop-adapter-r5a-000300.tar.gz \
  | tar xz -C loop-adapter
python3 gguf-tools/loop_adapter.py loop-adapter/adapters/r5a-000300 gguf/r5a-000300.ds4loop
```

The archive also holds the vLLM plugin, which ds4 does not use.

The converter needs only the Python standard library. It also reads trainer
checkpoints (`loop_config.json` + `loop.safetensors`).
`python3 gguf-tools/loop_adapter.py --self-test` checks it against both layouts.

## Running

```sh
./ds4 -m gguf/DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf --ssd-streaming \
  --loop gguf/r5a-000300.ds4loop -p "..."
```

| Option | Meaning |
| --- | --- |
| `--loop FILE` | Converted adapter |
| `--loop-passes N` | Passes of the block. Default 2. The author measured 3 passes as worse than 2. |
| `--loop-cd F` | LoopCD strength, 0 to disable (default). The author uses 0.3 for the 1.75-bit Mac pack and leaves it off at full precision, where it scored lower. |

The same options work with `ds4-server`, `ds4-agent`, `ds4-bench` and `ds4-eval`.

## How it runs, and its limits

- **Where the adapter's arithmetic runs.** The LoRA corrections run on the
  GPU, queued with the layer's own kernels, from a transposed copy of the
  adapter. Unified-memory devices such as DGX Spark read that copy in place.
  The entry mix and LoopCD act on the four HC streams once per pass and run
  on the host. That costs one GPU sync per token with LoopCD off, and two
  with it on.
- **Each extra pass costs about 30% more layer work per token.** It adds 12
  layer passes to the stock 40. With SSD streaming it can also add expert
  reads, because the repeated pass may route to other experts.
- **The block prefills a few rows at a time.** A repeated pass attends to
  the rows that the same pass wrote for every earlier token. Layer-major
  prefill does not write them, so the decoder layers (the block's passes
  included) run eight rows per step on backends with row batches (CUDA with
  SSD streaming, as on DGX Spark) and one token per step elsewhere. On CUDA
  with one GPU, a prompt of 256 rows or more first runs the encoder layers
  before the block (0..19 with V4.1) layer-major, as the stock model does,
  in chunks of up to 2048 rows. As in the stock decoder suffix, the decoder
  layers then run only on the prompt's last 128 + 127 × (decoder layer
  evaluations) rows: 4573 with two passes of a 12-layer block.
  `DS4_LOOP_ROW_PREFILL=1` runs every layer in row batches,
  `DS4_LOOP_NO_DECODER_SUFFIX=1` runs the decoder on every row, and
  `DS4_LOOP_TOKEN_PREFILL=1` forces one token per step.
- **Saved sessions are tagged with the loop configuration.** A saved
  session or disk KV entry also holds the repeated passes' raw windows, and
  its header carries a tag computed from the adapter file, the pass count
  and the LoopCD strength. A session loads directly only under the same tag.
  Otherwise, whether it was saved stock and loaded looped or the reverse, or
  with another adapter, pass count or LoopCD, it is rebuilt from its tokens
  by prefill. `ds4-server` keeps looped disk entries in a
  `loop-<tag>` subdirectory of `--kv-disk-dir`, so they never replace stock
  entries for the same text. Each subdirectory has its own
  `--kv-disk-space-mb` budget.
- **One GPU only, DSpark allowed.** The adapter does not combine with tensor
  or pipeline parallelism or with legacy MTP. V4.1 DSpark works with it:
  draft blocks are verified through the looped rows, and a rejected block
  restores the repeated pass's windows as well. The drafter reads target
  features captured from the looped model, so its acceptance can differ from
  the stock model's. Server sessions with a loop are decoded one after another
  instead of in a native batch.
- **Layout checks.** When it loads the file, the engine checks four things:
  - the block and the layers after it only read earlier caches (with V4.1,
    everything from layer 21 on);
  - the block starts at a layer that selects its own compressed rows;
  - final layers follow the block;
  - every LoRA shape matches the projection it modifies.

  Control adapters, which also adapt the first pass, are refused by the
  converter.

The adapter was trained against the full-precision model. Whether it helps
ds4's Q2 quantization as it helped the 1.75-bit sushi pack has to be
measured.

## Measured on DGX Spark

V4.1 Flash IQ2_XXS, CUDA, `--ssd-streaming`, greedy, R5-A step 300, two
passes.

- **Same output across row paths.** Eight-row prefill and one token per step
  give the same logits. The decoder suffix gives the same logits and text as
  the decoder on every row. The layer-major encoder sums in another order:
  against row prefill, its logits differ by at most 2.2 (KL ≤ 0.21 on four
  prompts of 0.5k to 6.4k tokens), the same order as the stock model's own
  layer-major against one-token prefill (up to 2.5, KL up to 0.045 on two
  prompts). DSpark on and off
  give the same text. `--decode-consistency`
  reports `max_abs=0`. In `ds4-server` with two batched sessions,
  concurrent answers equal the sequential ones.
- **Speed** (`ds4-bench`, context 2k to 8k, 128 generated tokens):

  | | prefill t/s | generation t/s |
  |---|---|---|
  | stock | 62–75 | 8.96–9.72 |
  | loop, all rows in row batches | 12.8–14.2 | 8.12–8.63 |
  | stock + DSpark | | 8.17–8.57 |
  | loop + DSpark | | 7.67–8.08 |

  With the layer-major encoder, `ds4-bench --loop` prefills 18.0 t/s at
  context 2k and 19.2 t/s at 4k. The first 16 generated tokens run at 5.7
  instead of 8.6 t/s: a layer sweep does not leave the encoder experts of
  the last tokens in the SSD cache. The cache warms as decoding goes on, and
  the loss is about 1–2 s per request in all. Wall time of one
  `ds4 --loop --dump-logits` run:

  | prompt tokens | all rows in row batches | layer-major encoder, decoder suffix |
  |---|---|---|
  | 6.4k | 471 s | 247 s |
  | 12.8k | — | 267 s (decoder on every row: 681 s) |

  Generation is 7–11% slower than stock.
- **Quality** (`ds4-eval --suite hard-smoke`, 12 cases):

  | | passed | tokens generated | time |
  |---|---|---|---|
  | stock | 9 | 59.4k | 5231 s |
  | loop | 10 | 46.4k | 5660 s |
  | loop, `--loop-cd 0.3` | 10 | 47.6k | 5818 s |

  No answer was wrong. Every miss ran out of its token budget while still
  thinking. With the loop the model often concluded sooner, and in total it
  generated 22% fewer tokens. A one-case difference on 12 cases is within
  noise.
