# Training-free context extension: position remapping and sparse/retrieval attention over stored KV (as of 2026-12-14)

> Access note for the report writer: in this session `arxiv.org` (and `opentrain.ai`) did not resolve (outside the allowed network domains). Everything below was verified from GitHub READMEs / source files (primary) or from web-search snippets of the arXiv pages (secondary, marked "snippet"). Formulas marked "from code" were read from the official repository source. Anything marked UNVERIFIED was not confirmed from a primary source in this session.

## 1. Exact mechanisms per method (position mapping, which KV is attended, where KV lives, accuracy, repo/license)

### Takeaway
Every training-free method reduces to the same two moves: (1) keep every relative distance the model sees inside the trained RoPE range by remapping positions (constant far distance in InfLLM, chunk-modular indices in DCA, floor-division in Self-Extend, per-chunk or packed indices in InfiniteHiP/ReAttention/Oskin/PickPack), and (2) attend only to a bounded set of past KV chosen by a cheap query-key score. None of the published methods has constant total memory: the full KV (or at least one layer's keys, for ILRe) is kept exactly somewhere (GPU, host RAM), growing linearly with context; only the *attended* set and the GPU-resident set are bounded.

### Cited Findings

**InfLLM (Xiao et al., arXiv 2402.04617, Feb 2024; NeurIPS 2024)**
- Mechanism: sliding-window attention plus a context memory; distant context is stored in memory units and token-relevant units are looked up for attention; units are offloaded to CPU memory with frequently used units retained on GPU — [arXiv abstract (snippet)](https://arxiv.org/abs/2402.04617v2), [NeurIPS poster](https://neurips.cc/virtual/2024/poster/94480)
- Config parameters and example values: `n_init` 128 (initial tokens kept as attention sinks), `n_local` 4096 (local window), `topk` 16 memory units retrieved, `repr_topk` 4 representative tokens per unit, `max_cached_block` 32 units kept on GPU, `exc_block_size` 512 (query tokens per execution block; each block retrieves top-k once), `cache_strategy` lru / fifo / LRU-S, `base` 1000000 and `distance_scale` 1.0 for RoPE, `chunk_size` 8192, optional `faiss` top-k ("increases inference time but keeps GPU memory constant"), `perhead` top-k flagged as very slow / research only — [thunlp/InfLLM README](https://github.com/thunlp/InfLLM)
- Position handling (from code, `context_manager.py`): local queries and keys get normal RoPE (`local_h_q, local_h_k = self.position_embedding(local_q, local_k)`); the query used against memory is rotated by ONE constant angle `n_local` (`apply_rotary_pos_emb_one_angle(global_q, self.n_local)`); memory/global keys are stored and used with NO rotation. So every retrieved memory token is seen at the same fixed relative distance `n_local` from the query — [context_manager.py](https://raw.githubusercontent.com/thunlp/InfLLM/main/inf_llm/attention/context_manager.py)
- RoPE helper (from code): positions are `arange(seq_len) * distance_scale`; keys get `0..Lk-1`, queries get the last `Lq` positions of the key-length table; `apply_rotary_pos_emb_one_angle` rotates by a single index; no clamping logic — [rope.py](https://raw.githubusercontent.com/thunlp/InfLLM/main/inf_llm/attention/rope.py)
- Block representatives (from code): per completed block, the `repr_topk` keys with the highest accumulated local attention score are averaged into one representative vector; block relevance is a dot product between the mean query of the execution block (flattened/averaged over heads) and the representative; top-k blocks are loaded — [context_manager.py](https://raw.githubusercontent.com/thunlp/InfLLM/main/inf_llm/attention/context_manager.py)
- Storage (from code): each `MemoryUnit` holds a CPU copy of K/V (optionally pinned); a preallocated CUDA cache holds `max_cached_block` units; eviction by LRU or decayed score (`lru-s`); the representative index is a growable CUDA tensor by default or a CPU `faiss.IndexFlatIP` — [context_manager.py](https://raw.githubusercontent.com/thunlp/InfLLM/main/inf_llm/attention/context_manager.py)
- Claimed range: "effectively capture long-distance dependencies" at sequence lengths up to 1,024K; evaluation on InfiniteBench and LongBench; models: Mistral-7B-Instruct-v0.2, LLaMA-3 (added 2024-04-20), templates for Vicuna/Qwen/MiniCPM — [thunlp/InfLLM README](https://github.com/thunlp/InfLLM)
- License: MIT — [thunlp/InfLLM](https://github.com/thunlp/InfLLM)
- Third-party measurement (PickPack paper, via reading note): on Llama-3-8B-Instruct, RULER-4 average is 29.00 at 32K and 24.17 at 64K for InfLLM, versus 64.83 / 65.80 for PickPack — [reading note of arXiv 2612.01902](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)

**ReAttention (Liu et al., arXiv 2407.15176, Jul 2024; ICLR 2025)**
- Mechanism: a position-agnostic top-k attention pass before ordinary position-aware self-attention; the full-context cache selection is based on the dot product between query and key vectors WITHOUT position embedding; "the position embedding is separated from the KV cache and performed after the KV cache selection", so position information stays inside the pre-training context length — [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ee1f0da706829d7f198eac0edaacc338-Abstract-Conference.html), [arXiv 2407.15176 (snippet)](https://arxiv.org/abs/2407.15176)
- Selection is over chunks/segments, combined with global (start) and local (recent) parts of the cache; selection is done in each layer, so different layers can pick different KV — [arXiv 2407.15176 (snippet)](https://arxiv.org/pdf/2407.15176)
- Three stated conditions for infinite context: position embeddings not out-of-distribution, stable attention entropy, effective awareness of critical context; the third is met with attention scores computed without positional embedding — [arXiv 2407.15176 (snippet)](https://arxiv.org/abs/2407.15176v3)
- Results: on par with traditional methods on LongBench, L-Eval, InfiniteBench; at least 1M context for LLaMA3.1-8B and Mistral-v0.3-7B on Needle-in-a-Haystack; Qwen2-1.5B extended 128x to 4M — [OpenMOSS/ReAttention README](https://github.com/OpenMOSS/ReAttention). NOTE conflict: a search summary of the arXiv abstract said "LLaMA3.2-3B-chat to 4M" while the README says Qwen2-1.5B (128x to 4M) — [arXiv abstract (snippet)](https://arxiv.org/abs/2407.15176v3); the versions of the abstract may differ.
- Implementation: Triton code released 2025-03-20 (triton 3.2.0, flash-attn 2.7.4, torch 2.6.0); open TODOs are a precise Triton kernel for top-k attention and the release of the approximate top-k kernel used in the paper — [OpenMOSS/ReAttention README](https://github.com/OpenMOSS/ReAttention)
- License: MIT — [OpenMOSS/ReAttention](https://github.com/OpenMOSS/ReAttention)
- Reported weakness: relies on semantic coherence for selecting KV segments, may struggle on chaotic text — [Liner review (secondary)](https://liner.com/review/reattention-trainingfree-infinite-context-with-finite-attention-scope)
- Third-party measurement: RULER-4 average on Llama-3-8B-Instruct 40.17 at 32K and 36.17 at 64K (PickPack paper) — [reading note of arXiv 2612.01902](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)

**Dual Chunk Attention / ChunkLlama (An et al., arXiv 2402.17463, Feb 2024; ICML 2024)**
- Training-free, extends context to more than 8x the pre-training length; composable with Positional Interpolation, NTK-aware RoPE, YaRN, FlashAttention and vLLM — [HKUNLP/ChunkLlama README](https://github.com/HKUNLP/ChunkLlama)
- Position map (from code). With `chunk_size s = pretraining_length*3/4`, `local_window w = pretraining_length/8`, `chunk_len = s - w` (4096 -> s=3072, w=512, chunk_len=2560):
  - key position: `P_k[i] = i mod chunk_len`
  - intra-chunk query: `P_q_intra[i] = i mod chunk_len`
  - successive-chunk query (previous chunk only): `P_q_succ[i] = min((i mod chunk_len) + chunk_len, s)`
  - inter-chunk query (all older chunks): constant, the successive table at index `chunk_len-1`, i.e. `min(2*chunk_len-1, s)` = `s` in the default config
  - at decode the three score blocks [inter, successive, intra] are concatenated and softmaxed jointly; at prefill three flash-attention calls are merged with their log-sum-exp weights
  — [chunkllama_attn_replace.py](https://raw.githubusercontent.com/HKUNLP/ChunkLlama/main/chunkllama_attn_replace.py)
- Keys are rotated once with `i mod chunk_len` and can be cached rotated; only the query is rotated three ways — [chunkllama_attn_replace.py](https://raw.githubusercontent.com/HKUNLP/ChunkLlama/main/chunkllama_attn_replace.py)
- Which KV: all of it (dense attention); memory on a single 80G A100 allows about 90k input tokens for Llama2-7B and 160k for Llama3-8B — [HKUNLP/ChunkLlama README](https://github.com/HKUNLP/ChunkLlama)
- Accuracy: PG19 perplexity for ChunkLlama3-8b 9.04 at 4k, 8.61 at 16k, 10.66 at 160k; plain Llama3 exceeds 100 PPL beyond 16k — [HKUNLP/ChunkLlama README](https://github.com/HKUNLP/ChunkLlama)
- Accuracy far beyond training (independent, Qwen3-4B trained at 32K, RULER 13 tasks): Dense + DCA 94.6 @32K, 78.5 @131K, 68.4 @262K, 58.0 @524K, 40.0 @1M, 27.6 @2M — [skywong14/RecSA README](https://github.com/skywong14/RecSA)
- Qwen2.5-7B-Instruct-1M (trained window 256K) ships DCA as its release recipe: Needles 86.7 @512K, 75.7 @1M — [reading note of arXiv 2612.01902](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)
- License: code Apache-2.0; data and weights CC-BY-NC 4.0 — [HKUNLP/ChunkLlama README](https://github.com/HKUNLP/ChunkLlama)

**Self-Extend / grouped attention (Jin et al., arXiv 2401.01325; llama.cpp `--grp-attn-n` / `--grp-attn-w`)**
- llama.cpp PR #4815 "main : add Self-Extend support" by ggerganov, merged 2024-01-08; `--grp-attn-n` is the group factor (1 = disabled), `--grp-attn-w` the group width ("the larger the better" but "should be smaller than the train context"); "no double dot product is needed" and no sliding window attention is used — [llama.cpp PR #4815](https://github.com/ggml-org/llama.cpp/pull/4815)
- Tests in the PR: LLaMA-2 7B (4096 train ctx) at ~8k with `-gan 4 -gaw 2048`; Mistral-7B-Instruct-v0.2 at 64k with G=2 (4/4 needle questions right, 2 fail without); Mixtral 8x7B at 128k with G=4; a user reported Phi-2 failing above ~2000 tokens — [llama.cpp PR #4815](https://github.com/ggml-org/llama.cpp/pull/4815)
- Implementation is a KV-cache position rewrite: `llama_kv_cache_seq_div(ctx, 0, ga_i + ib*bd, ga_i + ib*bd + ga_w, ga_n)` (integer-divide the positions of a window by `ga_n`, then shift the rest) — [third-party blog quoting the code](https://zgh551.github.io/2025/02/22/llama-cpp-kv-cache-manage/)
- Memory is NOT reduced: the cache keeps all entries as if Self-Extend were off, so `-c` must be raised to about factor x training context — [llama.cpp issue #9171](https://github.com/ggml-org/llama.cpp/issues/9171)
- Self-Extend arguments were removed from the llama.cpp server in October 2024 — [llama.cpp PR #9860](https://github.com/ggml-org/llama.cpp/pull/9860)
- Accuracy on Qwen3-8B base (W=32K), RULER: 76.64 at 64K (vs 66.06 with no extension, 84.17 for Pack(Jet-Long)); no RULER value at 128K — [reading note of arXiv 2612.01902](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)

**InfiniteHiP (Lee, Park, Suh, Hwang, arXiv 2502.08910, 2025-02-13)**
- Modular hierarchical token pruning: each stage narrows the candidate key indices for the current query block; selected keys feed a paged block sparse attention; infrequently used K/V are moved to host memory and fetched on demand; 3M tokens on a single 48GB L40S "without permanent loss of context information"; 18.95x attention-decoding speedup at 1M; 7.24x estimated end-to-end at 3M — [arXiv 2502.08910 (snippet)](https://arxiv.org/abs/2502.08910), [DeepAuto-AI/hip-attention README](https://github.com/DeepAuto-AI/hip-attention)
- RoPE adjustment: two strategies. Chunk-indexed RoPE gives each key chunk a single position ID, offset from the current query; relative-style RoPE is the other. Default: chunk-indexed in the first three layers, relative-style in the rest, picked by ablation. InfiniteBench ablation: mixed 74.23 vs 68.55 for relative-style in every layer; chunk-indexed in every layer degrades significantly (model for this table not identified in the snippet) — [arXiv 2502.08910 (snippet)](https://arxiv.org/pdf/2502.08910), [pith.science summary (secondary)](https://pith.science/paper/2502.08910)
- Versus InfLLM: 9.99%p better relative score with Llama 3 and 4.32%p with Mistral 0.2 — [arXiv 2502.08910 (snippet)](https://arxiv.org/pdf/2502.08910)
- Independent RULER (13 tasks, Qwen3-4B, in the RecSA paper): 79.6 @32K, 63.7 @131K, 57.7 @262K, 49.4 @524K, 36.6 @1M, 34.0 @2M — [skywong14/RecSA README](https://github.com/skywong14/RecSA)
- Implementation: Triton kernels, SGLang fork (`deepauto/release`), `pip install hip-attn`; KV offloading was alpha on 2024-10-05 and "proper" in v1.2 (2025-01-03) — [DeepAuto-AI/hip-attention README](https://github.com/DeepAuto-AI/hip-attention)
- License: FSL-1.1-MIT; README: "NOT yet free for commercial use"; converts to MIT two years after each release — [DeepAuto-AI/hip-attention README](https://github.com/DeepAuto-AI/hip-attention)

**Oskin, "Retrofitting Unbounded Context onto Stock Language Models" (arXiv 2611.10141, Nov 2026)**
- Author Mark Oskin (University of Washington); unmodified weights, changes only the rotary attention geometry; tested Mistral-7B-v0.3 and Llama-3.1-8B from 32K to 1M on one GPU — [arXiv 2611.10141 (snippet)](https://arxiv.org/abs/2611.10141)
- Near window: last 8,192 tokens in GPU cache at true positions, dense attention. Host store: every key and value leaving the near window is kept exactly in host RAM, 131 KB per token (f16, 32-layer model), about 17 GiB at 128K and about 130 GiB at 1M; nothing evicted by default — [mark-oskin/unbounded-attention README](https://github.com/mark-oskin/unbounded-attention)
- Far window: a 16,384-cell band just past the near window, inside the trained rotary range, refilled per request before encoding. Fill order: sentences containing the request's rare words (plus rare recent-window words with far occurrences), then what the band already held, then the most recent far tokens. "Fetched keys are re-rotated from their true position to their slot" — [README](https://github.com/mark-oskin/unbounded-attention)
- Selection is lexical, not attention-based: a word is indexed when its summed surprisal under a running unigram model of the document exceeds 15 nats (`trigsurp`); the index keeps the last 16 occurrences of each word with its sentence; during generation a word above `evtsurp` (11) triggers a fetch of its sentences, above `evrsurp` (15) also a single re-encode of the request and generated tail — [README](https://github.com/mark-oskin/unbounded-attention)
- Anchors: attention sink and first 128 document tokens (`pin`) sit at slots inside the trained range at every length; the document is prefilled through the near window only, retrieval starts at the request — [README](https://github.com/mark-oskin/unbounded-attention)
- Memory: GPU cache about 25K cells per layer regardless of document length; a 7–8B Q8_0 model used under 11 GiB of GPU at 1M tokens — [README](https://github.com/mark-oskin/unbounded-attention)
- Accuracy (H200, Q8_0): single needle 99–100/100 and three-key discrimination 88–100/100 from 32K to 1M; RULER Llama-3.1-8B at 128K 70.8 vs 69.9 dense; Mistral-7B at 32K 67.8 vs 75.5 dense; no RULER above 128K reported — [README](https://github.com/mark-oskin/unbounded-attention)
- Speed: at 128K prefill 1.85x and decode 1.65–1.68x stock llama.cpp; at 1M prefill 8,222 tok/s and decode 149 tok/s — [README](https://github.com/mark-oskin/unbounded-attention)
- Bounded store option `store_budget` (tokens, 0 = unbounded) evicts whole units by usage, "which the paper says loses needles on long documents" — [README](https://github.com/mark-oskin/unbounded-attention)
- Limits: rotary models only; multi-head latent attention and linear-bias schemes unsupported; CUDA measured only (Metal not measured); two models tested; sentence units are less suited to code (`win256`/`win512` fixed windows exist) — [README](https://github.com/mark-oskin/unbounded-attention)
- License: MIT — [README](https://github.com/mark-oskin/unbounded-attention)

**PickPack (Agrawal, Thaker, Ranjan, Dixit, Desai, arXiv 2612.01902, Dec 2026)**
- Training-free; repositioning and sparse attention in one FlashAttention pass. PACK places every key inside the trained window with a training-free position map; PICK computes only the remote blocks whose scores under that map come close to the running maximum — [arXiv 2612.01902 (snippet)](https://arxiv.org/abs/2612.01902)
- PACK recipes: Jet-Long (main; nearby pairs keep original positions, distant pairs are grouped in blocks of `G = ceil(L/W)`), DCA, and a 3-region variant — [reading note](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)
- PICK uses the BLASST rule inside the FlashAttention tile loop: a tile is kept if, for some row, the tile max is within `log(1/lambda)` of that row's running max; reuses the row max online softmax already tracks; dense local windows are exact, Pick applies to distant blocks only; thresholds tuned per task and length for about 50% sparsity — [reading note](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)
- Qwen3-8B base (W=32K) RULER: no extension 66.06 @64K and 0.06 @128K; Pack(DCA) 69.42 / 64.47; Pack(3-region) 77.82 / 65.71; Pack(Jet-Long) 84.17 / 70.00; PickPack(Jet-Long)+LogN 85.77 / 78.88 — [reading note](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)
- Against release recipes: Qwen2.5-7B-Instruct (W=32K, YaRN x4) Needles 81.7 -> 89.7 @128K, 61.3 -> 72.3 @256K; Qwen2.5-7B-Instruct-1M (DCA) 75.7 -> 83.3 @1M; Qwen3.5-9B (W=256K, YaRN) Needles 70.8 -> 72.9 @1M, 58.3 -> 75.0 @2M, QAMPARI 22.4 -> 34.0 @4M; speed 1.03–1.22x dense — [reading note](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)
- Where KV lives is not stated; no code repository linked; sparsity is about 50%, i.e. it is a dense-memory method — [reading note](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)

**RecSA (Wang, Yang, Zhang, Zhang, arXiv 2611.07232, Nov 2026) — TRAINED, for contrast**
- Tree over the KV cache; each node summarizes its subtree with one key and one mean-pooled value; keys from one pooler per layer, shared by all levels, distilled from dense attention; each level selects at most k candidates, so cost per query is O(log L) — [skywong14/RecSA README](https://github.com/skywong14/RecSA)
- Position: "every candidate of level l, summaries included, takes its index in A(l)t as its position, and the query takes the last index"; "Because one node can have different indices in the candidate lists of different queries, the tree stores keys before RoPE, and the pooler pools these keys without position input" — [arXiv 2611.07232 (snippet)](https://arxiv.org/pdf/2611.07232)
- Initialized from Qwen3-4B, trained on 0.62B tokens at 32K; RULER (13 tasks): 94.7 @32K, 83.3 @131K, 75.9 @262K, 69.7 @524K, 60.5 @1M, 49.3 @2M; 3.2x faster prefill and 3.8x faster decoding than dense at 524K on one H200; leaves offloaded to host memory at decode — [skywong14/RecSA README](https://github.com/skywong14/RecSA)
- License MIT; code and CUDA/Triton kernels released (target sm_90), no trained checkpoint mentioned — [skywong14/RecSA README](https://github.com/skywong14/RecSA)

### Inferences
- Position map in a single notation (d = relative distance fed to RoPE, W = trained range): InfLLM `d = n_local` for every memory token (constant); DCA `d = P_q - (j mod c)` with three P_q regimes, far tokens `d = s - (j mod c)`; Self-Extend floor-division of far positions by G; InfiniteHiP chunk-indexed `d = f(chunk rank)`; ReAttention and Oskin pack the selected tokens into contiguous slots `0..S-1` of a bounded frame; RecSA uses the rank in the per-level candidate list. All are "bounded-frame position remapping".
- For a constant-memory design the relevant split is: methods that need all KV exact somewhere (InfLLM, InfiniteHiP, ReAttention, Oskin, RecSA leaves, DCA, PickPack) versus methods that keep less (ILRe keeps one layer's keys; Oskin's `store_budget` evicts). No published training-free method verified here has O(1) total memory with multi-million-token recall; Oskin's own README states the bounded store loses needles.
- Oskin's design shows selection does not have to be attention-based: a lexical rare-word index costs O(1) per token and no GPU, and still reaches RULER parity at 128K on Llama-3.1-8B (single-source claim, author's own measurements).
- InfLLM stores raw (un-rotated) keys and rotates only the query by a constant, which is the cheapest scheme for a C engine: no per-key rotation at read time at all.

### Gaps
- InfLLM, ReAttention and InfiniteHiP per-task InfiniteBench/LongBench tables could not be read (arxiv.org blocked). No verified absolute scores for these three at 128K–1M other than the third-party RULER numbers quoted above.
- Self-Extend's exact formula from the paper (from memory, UNVERIFIED in this session): far positions use `floor(pos/G)`, and the relative position outside the neighbor window `w_n` is `floor(m/G) - floor(n/G) + (w_n - floor(w_n/G))`. The llama.cpp diff itself was not read.
- ReAttention's source file could not be fetched (guessed paths returned 404), so chunk sizes, top-k and the exact post-selection position assignment are not confirmed from code. The abstract-level claim (keys selected without position, position applied after selection) is confirmed.
- InfiniteHiP's exact RoPE formulas, pruning stage sizes, and GPU/host memory figures at 1M/3M were not obtained.
- PickPack details come from a third-party reading note of the paper, not the paper itself; the exact Jet-Long map was not obtained.
- Oskin's per-length RULER table and the llama.cpp base commit hash were not obtained; the repository had 3 commits, 0 stars at fetch time, so results are unreplicated.

## 2. RoPE math: is storing keys pre-rotation and rotating at read time exact? Who published it, and when?

### Takeaway
Yes, it is exact: RoPE is a per-pair orthogonal rotation applied to q and k after projection, so storing the un-rotated key and rotating at read time gives bit-identical logits up to float rounding, and a rotated key can also be re-rotated from position p to slot s with one extra rotation. Position-free key storage with position applied after selection is disclosed by InfLLM (Feb 2024, in code), ReAttention (Jul 2024, explicitly), Oskin (Nov 2026, re-rotation) and RecSA (Nov 2026, explicitly).

### Cited Findings
- InfLLM (arXiv Feb 2024; public code): global/memory keys are stored with no rotation; the query is rotated by a single constant angle `n_local` when attending to memory; local keys are also stored raw and rotated on slices at use time — [context_manager.py](https://raw.githubusercontent.com/thunlp/InfLLM/main/inf_llm/attention/context_manager.py)
- ReAttention (arXiv 2407.15176, Jul 2024; ICLR 2025): "the position embedding is separated from the KV cache and performed after the KV cache selection"; selection uses the q·k dot product without position embedding — [arXiv 2407.15176 (snippet)](https://arxiv.org/pdf/2407.15176), [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ee1f0da706829d7f198eac0edaacc338-Abstract-Conference.html)
- DCA (arXiv 2402.17463, Feb 2024): bounded-frame remapping with keys at `i mod chunk_len` and a constant inter-chunk query position — [chunkllama_attn_replace.py](https://raw.githubusercontent.com/HKUNLP/ChunkLlama/main/chunkllama_attn_replace.py)
- InfiniteHiP (arXiv 2502.08910, Feb 2025): chunk-indexed RoPE, one position ID per key chunk offset from the current query — [arXiv 2502.08910 (snippet)](https://arxiv.org/pdf/2502.08910)
- Oskin (arXiv 2611.10141, Nov 2026): keys stored exactly on host, "re-rotated from their true position to their slot" on fetch; the llama.cpp patch adds "cell-indexed KV read/write/move with key re-rotation" and a rotary-base accessor — [mark-oskin/unbounded-attention README](https://github.com/mark-oskin/unbounded-attention)
- RecSA (arXiv 2611.07232, Nov 2026): "the tree stores keys before RoPE"; candidate-local positions (index in the candidate list) — [arXiv 2611.07232 (snippet)](https://arxiv.org/pdf/2611.07232)
- Scaling without fine-tuning: YaRN x4 is the release recipe for Qwen2.5-7B-Instruct and Qwen3.5 models, and it is beaten by training-free remapping (e.g. Needles 81.7 vs 89.7 at 128K; QAMPARI 22.4 vs 34.0 at 4M) — [reading note of arXiv 2612.01902](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)
- DCA is stated to be combinable with Positional Interpolation, NTK-aware RoPE and YaRN — [HKUNLP/ChunkLlama README](https://github.com/HKUNLP/ChunkLlama)
- InfLLM exposes `distance_scale` (multiplies positions before the frequency outer product) and `base` as RoPE knobs — [rope.py](https://raw.githubusercontent.com/thunlp/InfLLM/main/inf_llm/attention/rope.py), [README](https://github.com/thunlp/InfLLM)
- A further dated title on the topic exists but was not read: "Native Position Reindexing for Sparse Attention" (arXiv 2611.37952) — [search listing](https://arxiv.org/pdf/2611.37952)

### Inferences
- Derivation. For each 2-D pair i with frequency `theta_i`, RoPE defines `q'_m = R(m*theta_i) q`, `k'_n = R(n*theta_i) k`, and the logit is `sum_i <R(m*theta_i) q_i, R(n*theta_i) k_i> = sum_i <q_i, R((n-m)*theta_i) k_i>`. R is orthogonal and `R(a)R(b) = R(a+b)`, so: (a) storing raw `k` and computing `R(s*theta) k` at read time for any slot s is exact; (b) a stored rotated key can be moved with `R((s-n)*theta) k'_n`; (c) the logit depends only on the slot difference, so remapping is equivalent to choosing an arbitrary relative distance per (query, key) pair. Values carry no position in RoPE models, so V is stored once and never touched.
- Cost in a C engine: one rotation is 2 multiplies + 1 add per element pair per head, only on the selected keys (S slots x layers x heads), so "rotate after selection" costs O(S) per layer per step, independent of context length L. With InfLLM's trick (constant distance) the cost is zero for keys: rotate the query once.
- Rounding: rotation in fp16 on a stored fp16 key adds one rounding step relative to stock; store raw keys in fp16/fp32 and rotate in fp32 to keep the error at the stock level. Storing quantized raw keys is safe for rotation because rotation is linear.
- Selection without position is a different function from the model's own attention (the position term is dropped), so it is an approximation of which keys matter, even though the final attention over the selected keys is exact for the assigned slots. This is the source of the "semantic coherence" weakness reported for ReAttention.
- Interpolation / NTK / YaRN change the frequencies so that L fits in the trained angle range; they keep all keys and dense attention, need no selection, but compress resolution for near tokens and degrade beyond about 4x–8x (consistent with the YaRN numbers above). Clamping distances (InfLLM's constant, DCA's inter-chunk constant) keeps exact near resolution and sacrifices far-order information. A hybrid (exact near window + clamped or packed far) is what all the strongest 2026 results use.
- Prior-art dating for the two ideas named in the brief (stated independently of arXiv 2612.17084): position-free key storage — InfLLM code (Feb 2024), ReAttention (Jul 2024), RecSA (Nov 2026); bounded-frame position remapping — Self-Extend (Jan 2024), DCA (Feb 2024), InfLLM (Feb 2024), ReAttention (Jul 2024), InfiniteHiP (Feb 2025), Oskin (Nov 2026), RecSA (Nov 2026), PickPack (Dec 2026). All predate December 2026 and all but InfiniteHiP (FSL) have MIT or Apache-2.0 code.

### Gaps
- Exact arXiv v1 submission days for InfLLM, DCA, ReAttention, Oskin, RecSA were not read from arXiv (blocked); months are taken from the arXiv identifiers (YYMM) and search snippets.
- Whether the Oskin patch stores keys un-rotated or rotated-at-true-position on host is not stated explicitly; the README wording ("re-rotated from their true position to their slot") implies stored rotated at the true position.
- No primary source was read for NTK-aware scaling or position-interpolation accuracy at fixed multiples.

## 3. Behaviour on non-standard attention (sliding-window layers, MLA, compressed/shared KV, hybrid linear attention)

### Takeaway
Published evidence is thin: the methods are validated almost only on plain RoPE softmax-attention decoders (Llama, Mistral, Qwen). Oskin's patch explicitly refuses MLA and linear-bias models; PickPack applies sparsity only to the softmax layers of hybrid models.

### Cited Findings
- Oskin: "Rotary-position models only. Multi-head latent attention and linear-bias schemes are unsupported"; the GGUF must include the rotary frequency table — [mark-oskin/unbounded-attention README](https://github.com/mark-oskin/unbounded-attention)
- PickPack: "In hybrid models, sparsity applies only to the softmax attention layers"; evaluated on Qwen3.5 / Qwen3.8 (W = 256K) — [reading note of arXiv 2612.01902](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)
- InfLLM: per-head top-k exists but is "very time-consuming"; default selection is shared across heads (scores averaged over heads) — [thunlp/InfLLM README](https://github.com/thunlp/InfLLM), [context_manager.py](https://raw.githubusercontent.com/thunlp/InfLLM/main/inf_llm/attention/context_manager.py)
- ReAttention selects in each layer independently — [arXiv 2407.15176 (snippet)](https://arxiv.org/pdf/2407.15176)
- llama.cpp has a separate KV cache type for interleaved sliding-window attention ("attention rotation for iSWA KV cache", PR #21513), i.e. SWA layers already have their own bounded cache — [search listing of llama.cpp PRs](https://app.semanticdiff.com/gh/ggml-org/llama.cpp/pull/21513/overview)
- Tested models across the methods: Mistral-7B v0.2/v0.3, Llama-3/3.1-8B, Qwen2-1.5B, Qwen2.5-7B, Qwen3 1.7B–14B, Qwen3.5-4B/9B/27B, Qwen3.8-27B — [InfLLM README](https://github.com/thunlp/InfLLM), [ReAttention README](https://github.com/OpenMOSS/ReAttention), [Oskin README](https://github.com/mark-oskin/unbounded-attention), [reading note](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)

### Inferences
- Sliding-window layers need no far store: only the global-attention layers need the retrieval path, which cuts host KV in proportion to the share of global layers.
- MLA / low-rank latent attention: when the cached object is a shared latent from which K and V are reconstructed, and the positional part is a separate rotary key component, pre-rotation storage applies only to that rotary component; the content part is position-free already. A position-agnostic selection score is natural there, but no published training-free result was found. Treat as an open experiment.
- Shared/compressed KV (cross-layer sharing, quantized KV): rotation is linear and commutes with any per-pair-preserving storage, but not with a compression that mixes the two elements of a RoPE pair across pairs; a compressor must act on raw keys and be decoded before rotation.
- Hybrid linear-attention / recurrent-state layers hold a fixed-size state with no per-token KV; they cannot retrieve, so content evicted from the softmax layers' attended set is represented only through that state. Extension methods then act on a subset of layers, and the gain measured on pure-softmax models may not transfer.
- For ds4 (target engine) the practical rule is: implement the remap/selection per layer type, and gate it off for layer types without rotary per-token keys.

### Gaps
- No primary source was found that evaluates InfLLM, ReAttention, InfiniteHiP or DCA on MLA, shared-KV or linear-attention hybrids.
- The architecture of Qwen3.5/3.8 "hybrid" layers was not verified here.
- The attention layout of the models ds4 targets was not researched in this note.

## 4. Failure modes beyond trained length and theoretical explanations

### Takeaway
Three separate failures appear: out-of-distribution positions (catastrophic, fixed by any remap), attention dilution as the number of attended keys grows (softmax with bounded logits tends to uniform; fixed by bounding the attended set or log-N logit scaling), and retrieval misses / distractors / lost ordering in the far region (the dominant residual error from 128K to 2M).

### Cited Findings
- OOD position collapse: Qwen3-8B base (W=32K) with no extension scores RULER 66.06 at 64K and 0.06 at 128K, PPL 79.43 at 128K; plain Llama3 exceeds 100 PPL beyond 16k — [reading note of arXiv 2612.01902](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259), [ChunkLlama README](https://github.com/HKUNLP/ChunkLlama)
- Degradation with length even with correct remapping: Dense + DCA on Qwen3-4B drops 94.6 (32K) -> 78.5 (131K) -> 40.0 (1M) -> 27.6 (2M); InfiniteHiP 79.6 -> 63.7 -> 36.6 -> 34.0; trained RecSA 94.7 -> 83.3 -> 60.5 -> 49.3 — [skywong14/RecSA README](https://github.com/skywong14/RecSA)
- Sparse selection can beat dense in the extrapolated regime: Qwen3-8B-Instruct at 128K is more accurate than dense up to about 60% sparsity (up to +3.96); Pick + LogN adds +8.88 RULER over Pack(Jet-Long) alone at 128K, but Pick lowers DCA at 128K by 1.49 — [reading note of arXiv 2612.01902](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)
- "LogN scaling does nothing inside the window" (PickPack limitation list) — [reading note](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)
- Dilution theory: the softmax denominator grows with context length and flattens attention; Scalable-Softmax scales logits by `s * log n` with a learnable per-head `s`, lower loss up to about 10x training length, some benefit even when swapped into pretrained models — [Scalable-Softmax, arXiv 2501.19399](https://arxiv.org/abs/2501.19399)
- Softmax with bounded logits approaches maximum entropy as n grows, while alpha-entmax keeps entropy bounded (ASEntmax) — [Long-Context Generalization with Sparse Attention, arXiv 2506.16640](https://arxiv.org/pdf/2506.16640)
- Velickovic et al. (2025) give conditions under which softmax attention disperses with more attended tokens and propose inference-time temperature adjustment from attention entropy (as summarized in search results, not read directly) — [search summary via arXiv 2506.16640](https://arxiv.org/pdf/2506.16640)
- ReAttention's own conditions: non-OOD position embedding, stable attention entropy, awareness of critical context — [arXiv 2407.15176 (snippet)](https://arxiv.org/abs/2407.15176v3)
- Position-choice sensitivity: chunk-indexed RoPE in all layers degrades significantly; mixed (first 3 layers chunk-indexed, rest relative-style) 74.23 vs 68.55 on InfiniteBench — [arXiv 2502.08910 (snippet)](https://arxiv.org/pdf/2502.08910)
- Small models fail earlier: Phi-2 (2048 ctx) failed with Self-Extend above ~2000 tokens; ChunkLlama README recommends 13B/70B because 7B models "often err on practical tasks" — [llama.cpp PR #4815](https://github.com/ggml-org/llama.cpp/pull/4815), [ChunkLlama README](https://github.com/HKUNLP/ChunkLlama)
- Eviction failure: Oskin's bounded store evicts by usage and loses needles on long documents — [mark-oskin/unbounded-attention README](https://github.com/mark-oskin/unbounded-attention)
- Semantic-selection failure: ReAttention may struggle on chaotic / incoherent text — [Liner review (secondary)](https://liner.com/review/reattention-trainingfree-infinite-context-with-finite-attention-scope)
- Distractor sensitivity in needle tasks: Oskin reports single needle 99–100/100 but three-key discrimination 88–100/100 — [README](https://github.com/mark-oskin/unbounded-attention)

### Inferences
- Dilution arithmetic: with n keys, one relevant key at logit margin `delta` over the rest gets weight `e^delta / (e^delta + n - 1)`; keeping this constant as n grows needs `delta` to grow by `log n`. A model trained at W has margins calibrated for n <= W, so dense attention at 32x W loses about `log 32 = 3.5` nats of margin. Bounding the attended set to <= W keys (near + far window) restores the trained regime without changing logits, which explains why sparse selection beats dense remapped attention at 128K+.
- Constant-distance remaps (InfLLM, DCA inter-chunk) erase order among far tokens: tasks needing far ordering (variable tracking, multi-hop, aggregation) fail first, while single-needle retrieval survives. RULER task mix therefore penalizes these methods more than NIAH does.
- Block-level selection with head-averaged scores (InfLLM default) loses head-specific retrieval; later work on retrieval heads and ILRe's single-layer scoring suggests few heads/layers carry most retrieval signal.
- For a constant-memory cache, the Oskin eviction result is the key warning: usage-based eviction loses items that were never queried yet. An index that survives eviction (lexical, or one layer's keys as in ILRe) is needed to know what was dropped, or the dropped KV must be recomputable from stored tokens.

### Gaps
- No primary read of Velickovic et al. 2025 or the "log n is necessary" analysis (Chen et al. 2025); cited only through secondary summaries.
- No published per-task RULER breakdown was obtained to confirm which task types fail first under each remap.
- No source quantifies "position confusion" separately from retrieval misses.

## 5. ILRe (Liang et al., arXiv 2508.17892, 2025-08-25): mechanism and cost

### Takeaway
ILRe is context compression, not sparse attention: it prefills the long context in streaming chunks only up to one early layer (layer 3 for Llama-3.1-8B per a third-party port), scores all context tokens by the attention between the query and that layer's full key cache, keeps a few thousand tokens, and runs the normal model on the compressed prompt. Cost is O(L) prefill and one layer's keys of memory; it scores 79.8 on RULER at 1M (84.0 with DCA) on an 8B model trained for 1M.

### Cited Findings
- Mechanism: "determines one intermediate decoder layer offline, encodes context by streaming chunked prefill only up to that layer, and recalls tokens by the attention scores between the input query and full key cache in that layer"; prefill complexity reduced from O(L^2) to O(L) — [arXiv 2508.17892 (snippet)](https://arxiv.org/abs/2508.17892v1)
- Multi-pooling kernels: token recall combines max- and avg-pooling kernels, with the token budget split evenly across the combinations; described elsewhere as max-pooling over heads and question tokens — [arXiv 2508.17892 (snippet)](https://arxiv.org/pdf/2508.17892), [OpenReview](https://openreview.net/forum?id=GiI6tPrPAG)
- RULER at 1M with Llama-3.1-UltraLong-8B-1M-Instruct on a Huawei Ascend 910B NPU: about 79.8; a 1M-token request in under half a minute (speedup about 180x); full context and SnapKV are OOM at 1M, RAG 48.4; ILRe with DCA 84.0 (v2 table) — [arXiv 2508.17892v2 (snippet)](https://arxiv.org/html/2508.17892v2)
- Budgets: competitive at a 2K token budget; retrieval experiments use a 1024 budget; a later paper describes ILRe under a 4K budget — [arXiv 2508.17892 (snippet)](https://arxiv.org/pdf/2508.17892); the 4K figure comes from a third-party description and does not match the snippets of the paper itself.
- Memory: a third-party port stores bf16 keys for all eight KV heads of layer 3 at 2,048 bytes per token, and describes ILRe as prefilling up to layer 3 on Llama-3.1-8B — [HeadMem, arXiv 2611.41395 (snippet)](https://arxiv.org/pdf/2611.41395)

### Inferences
- Memory at 2,048 bytes/token: about 2.0 GiB at 1M tokens and 8 GiB at 4M — roughly 64x less than Oskin's 131 KB/token full store, but still linear. It grows without bound unless the keys are themselves evicted or quantized.
- Compute: 3 of 32 layers over L tokens in chunks is about 9% of a full linear prefill and avoids the quadratic term because each chunk attends only within a bounded window; the final pass is a normal <= 4K-token prompt.
- ILRe drops everything not selected for the current query, so a follow-up question needs a new selection pass over the stored keys (cheap) plus re-encoding of the newly selected tokens (a few thousand tokens). This pairs naturally with a token store on disk: keep tokens (4 bytes each) plus one layer's keys, recompute KV for selected spans on demand.
- The base model was trained for 1M context, so the 79.8 figure does not test position extrapolation; the compressed prompt is within trained range in any case. The "with DCA" variant suggests the early-layer chunked prefill itself benefits from position remapping.
- ILRe's selection signal (one early layer's attention) is a ready-made replacement for InfLLM's head-averaged block scores in a KV-retrieval design.

### Gaps
- Chunk size, overlap, the offline layer-selection procedure, and how selected tokens are positioned/ordered in the compressed prompt were not obtained.
- No code repository or license for ILRe was found in this session.
- RULER values at 128K–512K and LongBench values were not obtained.
- The "4K budget" framing in the brief could not be confirmed against the paper (snippets show 1024 and 2K).

## 6. C/C++ and llama.cpp implementations

### Takeaway
Only two of these methods exist in C/C++ for llama.cpp: Self-Extend (upstream in the `main` example since January 2024, removed from the server in October 2024) and Oskin's out-of-tree MIT patch (about 600 lines plus policy files). Everything else is Python with Triton/CUDA kernels.

### Cited Findings
- Self-Extend: upstream llama.cpp PR #4815 merged 2024-01-08 (flags `--grp-attn-n`, `--grp-attn-w`), implemented with KV-cache position operations (`llama_kv_cache_seq_div` and shift); incompatible with `--prompt-cache` at merge time — [llama.cpp PR #4815](https://github.com/ggml-org/llama.cpp/pull/4815)
- Self-Extend server arguments removed in PR #9860 (October 2024) — [llama.cpp PR #9860](https://github.com/ggml-org/llama.cpp/pull/9860)
- Oskin patch: `llama.cpp.patch` (~600 lines) adds cell-indexed KV read/write/move with key re-rotation, a rotary-base accessor and build hooks; touches `include/llama.h`, `src/llama-kv-cache.*`, `src/llama-context.*`, `src/llama-graph.*`, `src/llama-model.cpp`, `src/models/llama.cpp`, `common/CMakeLists.txt`, `tools/CMakeLists.txt`; new files `common/infinite.{cpp,h}` (policy), `common/infinite-freq.{cpp,h}` (unigram model), `tools/inf-bench/`; applied with `apply.sh` at the commit in `UPSTREAM_COMMIT`; binary `llama-inf-bench`; with the policy off no existing code path changes; MIT — [mark-oskin/unbounded-attention](https://github.com/mark-oskin/unbounded-attention)
- DCA: implemented in vLLM (`dual_chunk_flash_attn` backend, Python) and in the ChunkLlama Python repo; no llama.cpp PR was found by search — [vLLM docs](https://docs.vllm.ai/en/latest/api/vllm/attention/backends/dual_chunk_flash_attn.html), [ChunkLlama](https://github.com/HKUNLP/ChunkLlama)
- InfLLM: Python + Triton multi-stage kernel (MIT) — [thunlp/InfLLM](https://github.com/thunlp/InfLLM)
- ReAttention: Python + Triton (MIT) — [OpenMOSS/ReAttention](https://github.com/OpenMOSS/ReAttention)
- InfiniteHiP: Python + Triton, SGLang fork (FSL-1.1-MIT, not free for commercial use for two years per release) — [DeepAuto-AI/hip-attention](https://github.com/DeepAuto-AI/hip-attention)
- RecSA: Python with hand-written CUDA kernels and Triton, sm_90 target (MIT) — [skywong14/RecSA](https://github.com/skywong14/RecSA)
- PickPack: no code repository linked — [reading note of arXiv 2612.01902](https://github.com/AtsunoriFujita/paper-reading-notes/issues/259)

### Inferences
- The Oskin patch is the closest existing template for a native engine: it shows the minimal KV-cache API (read cell, write cell, move cell with re-rotation, expose rotary base) needed to implement near/far windows, and it is MIT like llama.cpp. Its selection policy (unigram surprisal index) is independent of that API and can be swapped for attention-based scoring.
- Self-Extend is trivially portable to any C engine (integer position rewrite on cache metadata) but keeps all KV on the device and is weaker than Jet-Long/DCA-style maps at 64K+ (76.64 vs 84.17 RULER on Qwen3-8B at 64K).
- DCA needs three query rotations and a joint softmax over three score blocks; in a C engine this is a per-row choice of query rotation by key region, with keys cached once at `i mod chunk_len`.
- License screen for "free prior art": MIT — InfLLM, ReAttention, Oskin patch, RecSA, llama.cpp; Apache-2.0 — ChunkLlama code; restricted — InfiniteHiP (FSL-1.1-MIT, read the paper for ideas but do not copy code for commercial use until conversion).

### Gaps
- Whether Self-Extend still exists in the current llama.cpp CLI (after the 2025 KV-cache refactor, PR #11213) was not checked.
- No search hit for llama.cpp ports of InfLLM, ReAttention, InfiniteHiP or DCA; absence from one search is not proof of absence (forks, issues and discussions were not exhaustively searched).
- antirez/ds4 was not inspected in this note (engine internals, supported models, attention types).
- Session access gap: `arxiv.org` must be added to the session's allowed network domains to verify the paper-level numbers and formulas marked as snippet/UNVERIFIED above.
