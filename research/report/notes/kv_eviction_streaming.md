# Bounded / fixed-budget KV cache via eviction, streaming and iterative compaction (training-free, unmodified LLMs) — notes as of 2026-12-14

**Verification legend (read this first).** In this session `arxiv.org`, `aclanthology.org`, `openreview.net`, `research.nvidia.com` and `epub.uni-bayreuth.de` were all unreachable (DNS blocked). Only `github.com` / `raw.githubusercontent.com` could be fetched directly.
- **[P]** = read directly from a primary page this session (GitHub README).
- **[S]** = taken from a web-search result summary/snippet of the cited primary page; the page itself was NOT opened. Numbers tagged [S] must be re-checked against the paper before being used as targets in the R&D plan.
- Anything in "Inferences" is my reasoning, not a sourced fact. Items explicitly marked *recall* are background knowledge not verified this session.
- "Semantic Gravity Fields" / "Fixed Memory, Long Context" (arXiv 2612.17084) surfaced in one search result list; per instructions it was not opened and nothing here derives from it.

---

## 1. What each method does exactly, and which run in true streaming mode with a fixed absolute budget on input far longer than the trained context

### Takeaway
Only a small subset is genuinely "unbounded stream, constant absolute cache": StreamingLLM (sinks + recent window), InfiniPot (consume-and-compress with catalyst prompt + novelty), LaCache (ladder pattern + iterative compaction), block-prefill evictors (KeyDiff, EpiCache) and decode-time evictors (H2O/Scissorhands/TOVA/Keyformer style). SnapKV, PyramidKV, Ada-KV, CAKE and KVzip in their reference form are one-shot *prefill* compressors expressed as a *ratio* of a prompt that must first fit in memory, so they do not by themselves bound peak memory.

### Cited Findings

**Classification table (policy column is quoted from the ACL-2026 survey's curated list).**

| Method | Venue | Eviction / budget policy (survey wording) | Code |
|---|---|---|---|
| H2O | NeurIPS 2023 | "Recent + H2" (heavy hitters) | github.com/FMInference/H2O |
| Scissorhands | NeurIPS 2023 | "Recent + attention scores" | none listed |
| FastGen | ICLR 2024 (oral) | "Hybrid (special token/punctuation/locality/H2)" | github.com/machilusZ/FastGen |
| StreamingLLM | ICLR 2024 | "Recent + sink" | github.com/mit-han-lab/streaming-llm |
| Keyformer | MLSys 2024 | "Recent + key (Gumbel-softmax scores)" | github.com/d-matrix-ai/keyformer-llm |
| NACL | ACL 2024 | "Attention w.r.t. proxy token & randomness" | PaddlePaddle/Research NLP/ACL2024-NACL |
| PyramidInfer | ACL Findings 2024 | "recent + PvC (via ensemble attention); budget: preset (layer-wise, pyramid)" | github.com/mutonix/pyramidinfer |
| TOVA | EMNLP 2024 | "Drop lowest attention score token at each step" | github.com/schwartz-lab-NLP/TOVA |
| SnapKV | NeurIPS 2024 | "Observation window-based identification" | github.com/FasterDecoding/SnapKV |
| PyramidKV | COLM 2025 | "observation window-based identification; budget: preset (layer-wise, pyramid)" | github.com/Zefan-Cai/KVCache-Factory |
| CAKE | ICLR 2025 | "recent + mean & variance of attention scores; budget: adaptive (layer-wise, layer preference)" | github.com/antgroup/cakekv |
| Ada-KV | NeurIPS 2025 | "Eviction policy: plug-in; budget: adaptive (head-wise, attention sparsity)" | github.com/FFY0/AdaKV |
| D2O | ICLR 2025 | "recent + sink + H2 & recall via merging; budget: adaptive (layer-wise, attention density)" | github.com/AIoT-MLSys-Lab/D2O |
| LaCache | ICML 2025 | "ladder pattern based; budget: preset (layer-wise, ladder)" | github.com/GATECH-EIC/LaCache |
| SepLLM | ICML 2025 | "Recent + sink + separator tokens" (note: involves training in the paper; not verified) | github.com/HKUDS/SepLLM |
| KeyDiff | NeurIPS 2025 | "key similarity" | none listed |
| KVzip | NeurIPS 2025 (oral) | query-agnostic, context reconstruction | github.com/snu-mllab/KVzip |
| EpiCache | ICML 2026 | "Episode-specific KV cache eviction with block-wise prefill for bounded-memory long conversations" | github.com/apple-aiml-research/ml-epicache |
| BeaconKV | ICML 2026 | "Beacon-query-guided KV cache eviction with fixed-budget token retention" | github.com/aiha-lab/BeaconKV |

— all rows: [P] [Awesome-KV-Cache-Optimization README (ACL 2026 survey repo)](https://github.com/jjiantong/Awesome-KV-Cache-Optimization)

**Scoring functions as implemented in NVIDIA kvpress (one line each, [P]):**
- KNorm: "inverse norm of the key"; SnapKV: "average attention weight of the last queries"; TOVA: "attention weight of the last query averaged across heads"; ObservedAttention (H2O-style): "average attention weight observed during in prefilling phase"; StreamingLLM: "keep only the initial and recent tokens"; PyramidKV: "more cache budget to lower layers and less to higher layers"; Q-Filter: project keys on the main SVD component of query vectors to approximate attention; KeyDiff: "evict tokens based solely on key similarity"; LagKV: "query free, attention-weight free, and flash-attention compatible"; ExpectedAttention: "expected attention weight during the generation phase"; CriticalKV: refine scores with the L1 norm of Wo @ values; DuoAttention: retrieval heads uncompressed, streaming heads use StreamingLLM; SimLayerKV: identify "lazy" layers and apply StreamingLLM to them; Ada-KV wrapper: "prune bottom scores of any ScorerPress but across all heads, achieving head-wise compressions"; CAM: decoding press that "merges the kv cache of evicted tokens into keep tokens" — [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)
- kvpress applies compression during prefill by default; decoding-time compression is "experimental" via `DecodingPress(base_press, compression_interval=512, target_size=2048, hidden_states_buffer_size=256)`, which enforces an *absolute* `target_size` rather than a ratio; only score-based presses are supported as the base — [P] [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)
- kvpress `BlockPress` (from the KeyDiff paper) "segment[s] input sequence into non-overlapping blocks and compress[es] iteratively" but is flagged "not a true chunked-prefill implementation" — i.e. the reference library does not actually bound peak prefill memory — [P] [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)
- `DMSPress` evicts by score *threshold* instead of top-k, supports prefill and decoding, "only supports dense-prefill and not sparse-prefill" — [P] [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)

**StreamingLLM (Xiao et al., ICLR 2024).**
- Cache = a few initial "attention sink" tokens (four in the paper) + rolling window of most recent tokens; window attention without the sinks fails once text length exceeds cache size — [S] [arXiv 2309.17453](https://arxiv.org/pdf/2309.17453); abstract also [P] [streaming-llm README](https://github.com/mit-han-lab/streaming-llm)
- Stable language modeling "with up to 4 million tokens and more" on Llama-2, MPT, Falcon, Pythia; up to 22.2x speedup vs sliding-window recomputation — [P] [streaming-llm README](https://github.com/mit-han-lab/streaming-llm)
- Authors' own FAQ: the context window is NOT expanded; max cache = pretraining window (4096 for Llama-2); feeding a book yields a summary of only the concluding paragraphs; "we neither expand the LLMs' context window nor enhance their long-term memory" — [P] [streaming-llm README](https://github.com/mit-han-lab/streaming-llm)
- License MIT — [P] [streaming-llm repo](https://github.com/mit-han-lab/streaming-llm)

**InfiniPot (Kim et al., EMNLP 2024, arXiv 2410.01518).**
- Training-free; Continual Context Distillation (CCD) is a consume-and-compress loop: when the fixed "pot" nears its limit, the cache is compressed to a much smaller set and processing continues — [S] [arXiv 2410.01518](https://arxiv.org/abs/2410.01518v1), [ACL Anthology](https://aclanthology.org/2024.emnlp-main.897)
- Catalyst Prompt (CaP): a short "volatile" auxiliary prompt (e.g. "Summarize the critical points...") is appended at the end of a memory chunk; its attention over existing tokens is a proxy for future importance; the catalyst tokens are then removed from the cache — [S] [arXiv 2410.01518](https://arxiv.org/pdf/2410.01518)
- Novelty-under-Compression (NuC): negative log-probability of each token given its prefix, computed against the compressed context plus recently processed tokens — [S] [arXiv 2410.01518](https://arxiv.org/pdf/2410.01518)
- Combination: coarse per-token novelty score is applied first, then the per-head CaP "representativeness" score; novelty alone can hurt by reducing diversity — [S] [arXiv 2410.01518](https://arxiv.org/html/2410.01518v1)
- Context-Reset RoPE (CR-RoPE): position indices are reassigned to retained tokens after every distillation step — [S] [alphaxiv overview of 2410.01518](https://alphaxiv.org/overview/2410.01518v1)
- Experiments use LLaMA-3-8B-Instruct and Mistral-7B-v0.3 with a 4K context memory; accuracy reported as maintained on NIAH out to 512K tokens; one secondary summary says "tested with 4k to 1M tokens" — [S] [arXiv 2410.01518](https://arxiv.org/pdf/2410.01518); the 1M figure only from [themoonlight review](https://www.themoonlight.io/en/review/infinipot-infinite-context-processing-on-memory-constrained-llms)
- Overhead: ~1–3% added time-to-first-token; throughput independent of context length — [S] [alphaxiv overview](https://alphaxiv.org/overview/2410.01518v1) (secondary)
- Follow-up InfiniPot-V (arXiv 2506.15745): same idea for streaming video, training-free and query-agnostic, Value-Norm ranking, up to 94% lower peak GPU memory — [S] [arXiv 2506.15745](https://arxiv.org/pdf/2506.15745v2)

**LaCache (Shi et al., ICML 2025, arXiv 2507.14204, Georgia Tech + NVIDIA).**
- Ladder-shaped pattern: KV pairs are stored "not only sequentially (left-to-right within each layer) but also across layers (from shallow to deep)", so that under the same budget more distinct tokens are covered than StreamingLLM; plus an iterative compaction step applied each time the cache fills, progressively compressing older caches to free room within a fixed size ("continuous generation without OOM") — [S] [arXiv 2507.14204](https://arxiv.org/abs/2507.14204), [PMLR v267](https://proceedings.mlr.press/v267/shi25b.html)
- The pattern is data-independent (no attention scores needed): parameters are `--span` (ladder span; examples 8, 9, 14, 16) and `--overlap` (examples 0, 3, 4, 7); rule of thumb for LM/perplexity "span = {1/2, 1/4} * model layers", for LongBench/NIAH "span = model layers * budget", then tune overlap from 0 — [P] [LaCache README](https://github.com/GATECH-EIC/LaCache)
- Budgets in the repo: absolute `--cache_size` 256/512 for perplexity; fractional `--budget` 0.5/0.25 for LongBench and NIAH; NIAH example at `--max_tokens 131072` — [P] [LaCache README](https://github.com/GATECH-EIC/LaCache)
- Models: Llama-2-7b-chat, Meta-Llama-3-8B, Llama-3.1/3.2, Llama-3.2-3B-Instruct (NIAH), SmolLM2-1.7B-Instruct (LongBench); built on transformers, LongBench, streaming-llm, LongMamba — [P] [LaCache README](https://github.com/GATECH-EIC/LaCache)
- License BSD-3-Clause — [P] [LaCache repo](https://github.com/GATECH-EIC/LaCache)

**KeyDiff (Park et al., Qualcomm, NeurIPS 2025, arXiv 2504.15364).**
- Attention-free: evict keys with highest cosine similarity to an anchor/other cached keys (later versions: choose subset minimizing pairwise key cosine similarity = maximize key diversity). Runs block by block during prompt processing: compute block KVs, score, evict to the memory limit, pass cache to the next block. FlashAttention-compatible since it never reads attention weights — [S] [arXiv 2504.15364](https://arxiv.org/html/2504.15364v4)

**EpiCache (Kim et al., Apple/Hanyang, ICML 2026, arXiv 2509.17396) — same first author as InfiniPot.**
- Training-free; block-wise prefill evicts after each block for a constant memory footprint; conversation history is clustered into semantic "episodes" and a topic-specific compressed cache is kept per episode; adaptive layer-wise budget from measured per-layer sensitivity to eviction — [S] [arXiv 2509.17396](https://arxiv.org/html/2509.17396v3), [PMLR v306](https://proceedings.mlr.press/v306/kim26ag.html)

**KVzip (Kim et al., NeurIPS 2025 oral, arXiv 2505.23416).**
- Scores each KV pair by how much the model needs it to *reconstruct the original context* from the cache; query-agnostic; 3–4x cache reduction, ~2x FlashAttention decoding latency reduction — [S] [arXiv 2505.23416](https://arxiv.org/pdf/2505.23416)
- Scoring happens at prefill; a context-independent variant (`load_score=True`, head-level, DuoAttention-style, recommended ratio 0.6) removes the compression overhead at lower compression; "Fast KVzip" (01/2026) "eliminates compression overhead"; evaluated incl. Qwen2.5-7B-Instruct-1M; MIT license — [P] [KVzip README](https://github.com/snu-mllab/KVzip)

**2026 successors/adjacent (titles and one-liners only; papers not read).**
- "What Matters for Aggressive Decoding-Time KV Eviction? Temporal Aggregation and Ranking Preservation" (EMNLP 2026, arXiv 2609.03515): EMA-aggregated decoding-time eviction; Zipage (ACL Findings 2026): token-wise decode-time eviction integrated with PagedAttention; HARD-KV (ICML 2026): head-adaptive decode-time eviction with "Cascade Cache"; ContrastKV (ACL 2026): query-agnostic eviction for multi-query generalization; RestoreKV (arXiv 2608.01247): query-agnostic eviction + learned restore tokens (LoRA — not training-free); "Reducing Peak Memory Usage for Modern Multimodal LLM Pipelines" (ACL Findings 2026): prefill-time block-wise eviction under fixed peak-memory budgets; IntentKV (ACL 2026): intention-aware block-level eviction; StructKV (ACL Findings 2026): global-centrality retention; "Learning to Evict from Key-Value Cache" (Apple, ICML 2026): learned RL eviction policies (not training-free) — [P] [Awesome-KV-Cache-Optimization README](https://github.com/jjiantong/Awesome-KV-Cache-Optimization)
- kvpress additions in 2026: KVzap (surrogate model approximating KVzip+), FastKVzip (lightweight gate), CapPress (log-det leverage), DropKV (closed-form output-deviation score), EchoPress (approximate KVzip by re-rotating prefill queries/keys to the positions of a virtual repetition), AfterglowPress (propagate scores forward with decay to keep the whole answer span) — [P] [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)
- A search specifically for a 2026 text-LLM "successor to InfiniPot/LaCache" for unbounded streams returned only streaming-video work (InfiniPot-V, DeltaS arXiv 2609.27470, DSCache arXiv 2605.01858, HERMES ACL 2026) — [S] [DeltaS arXiv 2609.27470](https://arxiv.org/html/2609.27470v1)

### Inferences
- **True streaming + absolute budget, input >> trained context:** StreamingLLM (yes, but recency only), InfiniPot (yes, designed for it, 4K pot), LaCache (yes for LM/generation via iterative compaction; LongBench/NIAH runs use a *fraction* of a context that the model natively supports), KeyDiff and EpiCache (block prefill, absolute budgets like 6K/8K), decode-time H2O/Scissorhands/TOVA/Keyformer (greedy per-step eviction to a fixed size — *recall*: H2O keeps k/2 heavy hitters by accumulated attention + k/2 recent per head; TOVA drops the single lowest-attention token of the last query per layer when the cache is full; Scissorhands evicts by counting how often a token's attention falls below a threshold within a history window; Keyformer adds Gumbel noise and temperature to the accumulated score). Not verified this session beyond the one-line survey labels.
- **Not streaming in reference form:** SnapKV, PyramidKV, CAKE, Ada-KV, KVzip, DuoAttention: they score after a full (or dense) prefill using a trailing observation window, so peak memory is O(n). They can be converted to chunked operation (that is what KeyDiff's block prefill, EpiCache and kvpress `BlockPress`/`ChunkPress` do), but the published accuracy numbers do not transfer automatically.
- For a C engine targeting multi-million-token input, the only published *text* designs whose numbers were produced in the regime "pot of ~4K–8K, stream of 100K–1M" are InfiniPot and (for perplexity/generation) StreamingLLM and LaCache. Everything else is evidence about scoring quality at 4K–128K with ratios of 10–50%.
- LaCache's data-independent ladder is the cheapest pattern to implement natively (pure index arithmetic, no attention read-out), InfiniPot's is the most expensive (extra forward pass on catalyst tokens + per-token NLL at every compaction).

### Gaps
- InfiniPot: exact pot/compressed sizes, exact CaP text, NuC formula, per-length NIAH table and whether 1M was actually evaluated could not be read from the primary source (arXiv/ACL Anthology blocked). No official code repository was found in search results; availability and license unverified.
- LaCache: the precise ladder definition (which layers keep which token spans for given span/overlap) and the compaction recursion were not readable; the README does not explain the mechanism.
- Exact algorithms of Scissorhands, FastGen, NACL, Keyformer, PyramidInfer, CAKE were not re-verified from primary papers; only the survey's one-line policy labels are sourced.
- Licenses verified only for StreamingLLM (MIT), LaCache (BSD-3-Clause), KVzip (MIT), KIVI (MIT) and kvpress (Apache-2.0). Licenses of H2O, SnapKV, KVCache-Factory, TOVA, Ada-KV, CAKE, Keyformer, PyramidInfer, EpiCache, BeaconKV repos were NOT verified (GitHub API blocked for those repos).

---

## 2. Accuracy on RULER, LongBench, LongBench v2, NIAH at 128K–1M+, and where methods collapse

### Takeaway
I could not obtain a single verified table of eviction methods on RULER/NIAH at 128K–1M from a primary source this session; the available evidence is mostly at 4K–128K with ratio budgets, plus InfiniPot's 4K-pot results up to 512K. Published evidence consistently points to exact/string retrieval, multi-request reuse and small absolute budgets as the collapse regimes, while global/summary-style tasks degrade least.

### Cited Findings
- InfiniPot, LongBench average with a 4K memory: InfiniPot beats StreamingLLM (29.87), H2O (31.01), SirLLM (35.43), TOVA (36.26) and truncation (31.24); Mistral-v0.3 + InfiniPot-4K reaches 44.22 vs GPT-3.5-16K 43.74 and a 32K-context full-cache model 47.84 — [S] [liner.com review of arXiv 2410.01518](https://liner.com/review/infinipot-infinite-context-processing-on-memoryconstrained-llms) (secondary; attribution of the baseline numbers to a specific model not confirmed)
- InfiniPot NIAH: LLaMA-3-4K and Mistral-7B-v0.3-4K "maintain high accuracy even at context lengths of 512K tokens" — [S] [arXiv 2410.01518](https://arxiv.org/pdf/2410.01518)
- LaCache: evaluated on 21 LongBench datasets with Llama2-7B/13B-Chat and SmolLM2-1.7B-Instruct at 50% and 25% budgets, "consistently" above StreamingLLM; NIAH with Llama3.2-3B-Instruct-128k at 50% budget and LongChat-7b-v1.5-32k at 25%; lower perplexity than StreamingLLM at equal decoding length. Actual scores not in the search results — [S] [arXiv 2507.14204](https://arxiv.org/pdf/2507.14204)
- KeyDiff, LongBench: ≤1.5% and ≤0.04% gap to the non-evicting baseline at 6K and 8K absolute budgets (8K ≈ 23% cache reduction) for Llama-3.1-8B / Llama-3.2-3B; up to 30% lower end-to-end latency than other eviction methods — [S] [arXiv 2504.15364](https://arxiv.org/pdf/2504.15364v4)
- EpiCache: LongMemEval / Realtalk / LoCoMo; near-full-cache accuracy at 4–6x compression; up to 30% accuracy gain over baselines (arXiv versions say 40%), latency −2.4x, peak memory −3.7x (arXiv: 3.5x) — [S] [PMLR v306 kim26ag](https://proceedings.mlr.press/v306/kim26ag.html); conflicting figures in [arXiv 2509.17396](https://arxiv.org/abs/2509.17396v2)
- "Protection Is (Nearly) All You Need" (arXiv 2605.18053, preprint): seven eviction policies incl. H2O and SnapKV under one *global absolute cap*; without structural protection all are near zero on six transformer models (F1 ≤ 0.064); at a 4,096-token budget H2O+protection reaches only 7.8% of the full-cache ceiling and H2O without protection is 0.000 F1 — [S] [arXiv 2605.18053](https://arxiv.org/html/2605.18053)
- Contradicting view: EpiKV (arXiv 2606.26472) reports that under the "logical" position convention (as opposed to "rewound") that collapse does not occur and H2O is a competitive baseline at every budget — [S] [arXiv 2606.26472](https://arxiv.org/pdf/2606.26472)
- SCBench (Li et al., Microsoft, ICLR 2025): all evaluated long-context methods lose some *Retrieval* capability while largely keeping *Global Information* capability; adds key-value, prefix-suffix and multi-hop string retrieval tasks; KV-dropping methods with sub-O(n) cache "perform well only in the first request" — [S] [arXiv 2412.10319](https://arxiv.org/abs/2412.10319)
- "Hold Onto That Thought" (arXiv 2512.12008, NeurIPS 2025 workshop listing): on eight reasoning tasks, heavy-hitter methods (H2O, decode-enabled SnapKV-D) are best under tight budgets for reasoning models; recency/heuristic methods degrade substantially; for Llama-3.1-8B-Instruct no single strategy wins; low budgets can produce *longer* reasoning traces (cost shifts from memory to tokens) — [S] [arXiv 2512.12008](https://arxiv.org/html/2512.12008v1)
- ReST-KV reports +2.58% on LongBench and +15.2% on RULER over baselines and 10.61x latency reduction at 128K with FlashAttention-2; DropKV has RULER-128K tables at 10% and 30% budgets (numbers not retrieved) — [S] [arXiv 2610.22130 (DropKV)](https://arxiv.org/pdf/2610.22130)
- kvpress publishes a RULER leaderboard, but at **4K** context length only — [P] [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)
- Bayreuth Study B evaluates LongBench-v2 (503 multiple-choice questions) on Qwen3-30B-A3B but truncates prompts to 31.5K–36.8K tokens — [P] [benchmark repo README](https://github.com/agrawal-nikita/Benchmarking-KV-Cache-Optimizations-across-Task-Quality-and-System-Performance)

### Inferences
- There is no evidence found that any training-free eviction method holds RULER multi-key / variable-tracking / aggregation accuracy at 128K+ under a small *absolute* budget. The positive long-length evidence (InfiniPot 512K NIAH) is single-needle retrieval, the easiest case, and LongBench averages (≤ ~32K-token documents for most tasks).
- Expected collapse modes, by construction: (a) multi-key / KV-retrieval needles need many low-salience tokens that no query-agnostic score distinguishes from distractors; (b) variable tracking and aggregation need coverage proportional to input length, impossible with O(1) slots; (c) single absolute cap shared across heads removes structurally necessary tokens unless explicitly protected.
- A 4K–8K pot is the regime the published streaming methods were tuned in; "multi-million tokens" is ~250–1000x compression, an order of magnitude beyond any verified result here (512K/4K = 128x, single-needle).

### Gaps
- No verified per-method RULER numbers at 128K, and none at all at 1M, for H2O/SnapKV/PyramidKV/TOVA/StreamingLLM/InfiniPot/LaCache. DropKV's appendix (arXiv 2610.22130) and the ReST-KV paper are the places to look.
- LongBench v2 results for eviction methods at full length (not truncated to ~32K) were not found.
- The "KV Cache Compression, But What Must We Give in Return?" benchmark (Yuan et al., EMNLP Findings 2024, arXiv 2407.01527, code github.com/henryzhongsc/longctx_bench; 10+ methods, 65 settings) was identified but its per-task findings could not be read — [S] [arXiv 2407.01527](https://arxiv.org/abs/2407.01527).
- LaCache's actual LongBench/NIAH/perplexity numbers not retrieved.

---

## 3. Query-aware vs query-agnostic eviction: what is lost when the question arrives after compression, and who solves it

### Takeaway
Query-aware scorers (SnapKV, PyramidKV, and most ratio-based prefill methods) depend on the question being in the trailing observation window; when the cache is compressed first and reused, they degrade sharply — KVzip reports degradation even when only 10% is evicted. Fixes fall into three families: stronger query-agnostic scores (reconstruction, key diversity, expected attention, catalyst/beacon prompts), per-topic caches (EpiCache), and not evicting at all but tiering to slower memory with retrieval (FreeKV, OmniKV, ArborKV-style rehydration).

### Cited Findings
- SnapKV/PyramidKV select KV pairs from attention of a trailing window during prefill, so retained pairs are relevant only to the initial query; on SQuAD with LLaMA-3.1-8B SnapKV is accurate when prefill+compression is redone per query but "performance significantly declines when reusing the cache compressed from the initial query"; existing methods degrade "even at 10% KV eviction" (90% budget) in multi-query settings; re-prefilling per query is the costly workaround — [S] [KVzip, arXiv 2505.23416](https://arxiv.org/pdf/2505.23416)
- SCBench: sub-O(n)-memory methods are "almost infeasible in multi-turn decoding" (authors' slides); O(n)-memory methods with sub-O(n²) prefill (sparse encoding) are robust and improve as requests accumulate — [S] [SCBench, arXiv 2412.10319](https://arxiv.org/abs/2412.10319), [ICLR slides](https://iclr.cc/media/iclr-2025/Slides/28803_LGFBcpb.pdf)
- InfiniPot's answer: a generic catalyst prompt as a stand-in for the unknown future query + novelty score — [S] [arXiv 2410.01518](https://arxiv.org/pdf/2410.01518)
- Fixed-memory streaming methods "maintain a fixed memory budget by deciding what to retain before the question is known" (InfiniPot-V, StreamMem, HERMES named as examples) — [S] [DeltaS, arXiv 2609.27470](https://arxiv.org/html/2609.27470v1)
- KVzip's answer: reconstruction-based importance, at the cost of multiple forward passes ("near-lossless compression at the cost of multiple forward passes") — [P] [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)
- Expected Attention (Devoto, Jeblick, Jégou, arXiv 2510.00636): estimate attention from the *distribution of future queries* rather than an observed query — [P] [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)
- EpiCache's answer: cluster history into episodes, keep an episode-specific compressed cache, pick the matching one at question time — [S] [arXiv 2509.17396](https://arxiv.org/html/2509.17396v3)
- Retrieval instead of deletion (memory-hierarchy class in the survey): "FreeKV: Boosting KV Cache Retrieval for Efficient LLM Inference" (ICLR 2026), "OmniKV: Dynamic Context Selection for Efficient Long-Context LLMs" (ICLR 2025), ArborKV (ICML 2026, "tree-aware KV cache eviction with lazy rehydration"), V-Rex (HPCA 2026, "dynamic KV cache retrieval" for streaming video) — [P] [Awesome-KV-Cache-Optimization README](https://github.com/jjiantong/Awesome-KV-Cache-Optimization)
- 2026 multi-query-robust eviction: ContrastKV (ACL 2026) and RestoreKV (arXiv 2608.01247, uses a LoRA module, so not training-free) — [P] [Awesome-KV-Cache-Optimization README](https://github.com/jjiantong/Awesome-KV-Cache-Optimization), [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)

### Inferences
- With a hard constant RAM budget, "KV retrieval from disk" is the only family that does not lose information irreversibly: RAM stays O(1), storage is O(n). It converts the problem from *selection before the query* to *retrieval after the query*, which is where query-aware scorers (SnapKV-style) are known to work well. This is the natural complement to an in-RAM InfiniPot/LaCache-style pot for a native engine with mmap'd KV pages.
- Two-pass ("read question first, then stream the document with a query-aware scorer") is implementable whenever the question is known up front; SnapKV-per-query numbers are an upper bound for it. No paper found this session evaluates that exact two-pass streaming protocol at 128K+.
- A KV pair recomputed or retrieved later is only exact if it was produced with full prior context; KVs produced *after* eviction are already conditioned on the lossy cache, so a disk tier stores "KV as computed under compression", not ground truth.

### Gaps
- FreeKV / OmniKV mechanisms and numbers were not read (titles only).
- No source found that quantifies the query-agnostic penalty specifically at 128K–1M with an absolute budget.

---

## 4. Attention sinks: which tokens must never be evicted; position handling after eviction

### Takeaway
The initial tokens (BOS + first few, four in StreamingLLM) must be pinned, along with a recent window; a 2026 preprint claims this structural protection matters more than the scoring function under a global cap. Position handling splits into two conventions — re-index positions inside the cache (StreamingLLM, InfiniPot CR-RoPE) vs keep original positions — and the choice is contested and can flip benchmark conclusions.

### Cited Findings
- StreamingLLM: attention sinks are the initial tokens, which attract strong attention "even if they are not semantically important"; keeping their KV "largely recover[s] the performance of window attention"; a dedicated learnable sink token added in pre-training improves streaming further (that part requires training) — [P] [streaming-llm README (abstract)](https://github.com/mit-han-lab/streaming-llm)
- Four initial tokens are used as sinks in the paper — [S] [arXiv 2309.17453](https://arxiv.org/pdf/2309.17453)
- Positions: StreamingLLM assigns positions *within the cache*, not the original text: with cached tokens [0,1,2,3,6,7,8] and decoding the 9th token, assigned positions are [0..7], not [0,1,2,3,6,7,8,9]. For RoPE, keys are cached *before* the rotary transform and the rotation is applied to the rolling cache at each decoding step; this is what allows operation beyond the pre-training window — [S] [arXiv 2309.17453 / ICLR 2024 proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/file/5e5fd18f863cbe6d8ae392a93fd271c9-Paper-Conference.pdf)
- InfiniPot's CR-RoPE likewise resets/reassigns position indices of retained tokens after each distillation; it is one of the three ablated components (CR-RoPE, CaP, NuC) on NIAH — [S] [arXiv 2410.01518](https://arxiv.org/html/2410.01518v1)
- kvpress ships `KeyRerotationPress` ("rerotate pruned keys to have continuous RoPE embeddings") and FINCH does "key value re-rotation"; by default kvpress presses keep keys as computed (original positions) — [P] [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)
- Under a global cap, without structural protection all seven tested policies are near zero; title claim: "Structural Protection Dominates Scoring in Globally Capped KV Eviction" — [S] [arXiv 2605.18053](https://huggingface.co/papers/2605.18053.md)
- The position convention ("logical" vs "rewound") changes conclusions: EpiKV states the reported H2O collapse does not occur under the logical convention — [S] [arXiv 2606.26472](https://arxiv.org/pdf/2606.26472)
- Other never-evict classes used by published methods: separators (SepLLM: "Recent + sink + separator tokens"), special tokens/punctuation (FastGen hybrid policy), recent window (H2O, Scissorhands, Keyformer, CAKE, D2O, DiffKV all list "recent") — [P] [Awesome-KV-Cache-Optimization README](https://github.com/jjiantong/Awesome-KV-Cache-Optimization)
- NVIDIA's June 2026 blog says the geometric property it exploits for attention-free eviction is "hidden beneath RoPE" — [S] [NVIDIA Efficient AI blog](https://research.nvidia.com/labs/eai/blogs/kv-cache-compression-and-its-infra-problems/)

### Inferences
- For multi-million-token streams, original absolute positions are not an option for RoPE models (positions far beyond anything seen in training), so a native engine must store pre-rotation keys (or un-rotate) and apply cache-relative positions — exactly the StreamingLLM/CR-RoPE design. Cost: re-rotating all cached keys whenever indices shift (O(budget) per compaction, or per step if done naively). An alternative is to keep relative order with gaps compressed only at compaction time, which is what "context reset" amounts to.
- Re-indexing destroys true distance information between survivors; it is benign for recency/sink caches and for single-needle retrieval, but it is a plausible contributor to failures on order-sensitive tasks (variable tracking, "the Nth occurrence"). Not verified by a source.
- Minimum pin set for an implementation: BOS/first ~4 tokens, system-prompt/template tokens, a recent window, and (cheap, data-independent) separators.

### Gaps
- The exact definition of "structural protection" and of "logical vs rewound" conventions in arXiv 2605.18053 / 2606.26472 could not be read; both are 2026 preprints whose peer-review status is unverified.
- No verified ablation numbers for CR-RoPE vs original positions.

---

## 5. Quantization of the KV cache as a complementary axis (KIVI etc.) and combined approaches

### Takeaway
Quantization gives a fixed, modest, length-independent factor (roughly 4–8x at 2–4 bits) with the most stable quality, and it composes with eviction; it cannot by itself bound memory for unbounded input. Hybrid quantization+eviction is an active 2026 direction (HqeKV; mixed-precision "keep important tokens at higher precision" designs).

### Cited Findings
- KIVI (Liu et al., ICML 2024): tuning-free asymmetric 2-bit quantization; keys quantized per-channel (outlier channels confine error per channel), values per-token (also streaming-friendly: new tokens append directly); a full-precision residual window of recent tokens; 2.6x lower peak memory *including model weights* on Llama-2-7B; up to 4x larger batch; 2.35–3.47x throughput — [S] [arXiv 2402.02750](https://arxiv.org/abs/2402.02750), [PMLR v235](https://proceedings.mlr.press/v235/liu24bz.html)
- KIVI configs used by the Bayreuth benchmark: 2-bit and 4-bit, group size 32, residual length 32 or 128; KIVI repo license MIT — [P] [benchmark repo README](https://github.com/agrawal-nikita/Benchmarking-KV-Cache-Optimizations-across-Task-Quality-and-System-Performance)
- kvpress supports quantization orthogonally to any press through transformers `QuantizedCache` (quanto backend, e.g. nbits=4) — [P] [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)
- Combined/hybrid work listed by the survey: HqeKV "Towards Hybrid Quantization and Eviction for KV Cache in Long-Context LLM Inference" (ACL Findings 2026, code github.com/skywclouds/HqeKV); PM-KVQ progressive mixed-precision for long-CoT (ICLR 2026); channel-aware mixed-precision quantization (ICLR 2026); SKVQ sliding-window quantization (COLM 2024); GEAR (quantization + low-rank + sparse residual); "KV Cache Transform Coding for Compact Storage" (ICLR 2026); BitDecoding (HPCA 2026, tensor-core low-bit KV decoding) — [P] [Awesome-KV-Cache-Optimization README](https://github.com/jjiantong/Awesome-KV-Cache-Optimization)
- "Accurate KV Cache Quantization with Outlier Tokens Tracing" (ACL 2025, arXiv 2505.10938) exists as a KIVI refinement (title only) — [S] [ACL Anthology 2025.acl-long.631](https://aclanthology.org/2025.acl-long.631.pdf)
- KV Pareto (arXiv 2512.01953) studies joint trade-offs of KV quantization, chunked prefill and accuracy — [S] [arXiv 2512.01953](https://arxiv.org/pdf/2512.01953)
- NVIDIA ships an NVFP4 KV cache path and KV-cache compression in TensorRT-LLM (blog titles only) — [S] [NVIDIA developer blog](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/)

### Inferences
- For a fixed byte budget, 4-bit quantization of the pot quadruples the number of token slots vs fp16 at near-zero quality cost (consistent with the Bayreuth result that KIVI-4 is the most stable). It should be treated as the default storage format for the "old" part of the pot, with the recent window in full precision (KIVI's residual), and eviction decides *which* tokens occupy the slots.
- Quantization is also what makes a disk/mmap tier practical: 4-bit KV is ~4x less I/O per retrieved token.

### Gaps
- HqeKV's design and numbers were not read. No verified number for KIVI at 128K+ contexts.
- TurboQuant: appears as "Q4, 4-bit" in the Bayreuth repo; its paper was not read.

---

## 6. The benchmark paper "Benchmarking KV-Cache Optimizations across Task Quality and System Performance for Long-Context Serving" (arXiv 2607.05399, Agrawal & Mayer, University of Bayreuth)

### Takeaway
Its central conclusion is that compression ratio is a weak predictor of end-to-end serving performance and that the mechanism must be chosen per workload: 4-bit KIVI is the most stable on quality, SnapKV gives the best long-context throughput, CaM (merging) is highly workload-sensitive. All of it is on LongBench-scale inputs (≤ ~37K tokens), not 128K+.

### Cited Findings
- Authors Nikita Agrawal and Ruben Mayer; "[Experiment, Analysis & Benchmark]" paper; metrics: task quality, mean output throughput, mean TTFT and *realized* compression ratio across context-length buckets — [S] [arXiv 2607.05399](https://arxiv.org/abs/2607.05399), [EPub Bayreuth](https://epub.uni-bayreuth.de/id/eprint/9365/)
- Conclusions (abstract-level): compression ratio alone is a poor predictor of end-to-end performance; SnapKV has the strongest long-context throughput (on par with full KV on Llama, above it on Mistral); KIVI-4 gives the most stable quality across models; SnapKV and CaM "remain competitive but do not outperform KIVI"; KIVI and SnapKV slightly *increase* TTFT (prefill overhead of quantization / token selection); KIVI and CaM show modest throughput degradation; CaM gives large gains on selected QA workloads but is highly workload-sensitive; recommendation: workload-aware selection, not one-size-fits-all — [S] [arXiv 2607.05399](https://arxiv.org/pdf/2607.05399)
- Configurations in the released code: FK full KV; Q1 KIVI 2-bit (group 32, residual 32); Q2 KIVI 2-bit (residual 128); Q3 KIVI 4-bit (residual 32); Q4 TurboQuant 4-bit; E1 SnapKV ratio 0.75 (window 64, kernel 5); E2 SnapKV ratio 0.5; M1 CaM ratio 0.75, target 1024, interval 32, merge budget 32; M2 CaM interval 512 — [P] [benchmark repo README](https://github.com/agrawal-nikita/Benchmarking-KV-Cache-Optimizations-across-Task-Quality-and-System-Performance)
- Study A: LongBench, 13 datasets, Llama-3.1-8B-Instruct and Qwen3-14B. Study B: LongBench-v2, 503 MC questions, Qwen3-30B-A3B, reasoning on/off, prompts capped at 36,800 (KIVI) / 31,500 (SnapKV, CaM) tokens. Hardware: NVIDIA A100-SXM4-40GB (40 GB for A, 80 GB for B). Built on vendored KIVI (MIT) and NVIDIA kvpress (Apache-2.0) — [P] [benchmark repo README](https://github.com/agrawal-nikita/Benchmarking-KV-Cache-Optimizations-across-Task-Quality-and-System-Performance)
- **Conflict:** search summaries of the arXiv paper say models are Llama-3.1-8B-Instruct and *Mistral-7B-Instruct-v0.3* and "six datasets across four task categories"; the current repo README says Llama-3.1-8B + *Qwen3-14B* (13 datasets) plus a LongBench-v2 study on Qwen3-30B-A3B — [arXiv 2607.05399 (S)](https://arxiv.org/abs/2607.05399) vs [repo README (P)](https://github.com/agrawal-nikita/Benchmarking-KV-Cache-Optimizations-across-Task-Quality-and-System-Performance). Likely the repo reflects a later/extended revision than the arXiv v1 abstract; unverified.

### Inferences
- The benchmark covers one pruning method (SnapKV, query-aware, prefill, ratio), one merging method (CaM) and two quantizers, all with full prefill and moderate ratios (keep 25–50%... note kvpress "compression_ratio 0.75" = fraction *removed*). It says nothing about streaming/absolute-budget methods or lengths beyond ~37K, so its "quantization is safest" result should not be extrapolated to the 100–1000x regime where quantization cannot reach.
- Its transferable lessons for a native engine: (1) measure *realized* bytes and end-to-end tokens/s, not nominal ratio; (2) selection cost lands in TTFT/prefill; (3) merging is fragile across workloads; (4) SnapKV speeds decoding because the cache is physically shorter, while quantization adds dequantization work.

### Gaps
- The paper PDF could not be opened (arXiv and epub.uni-bayreuth.de blocked); no per-dataset numbers, no TTFT/throughput figures, and no exact wording of the quantization-vs-pruning-vs-merging conclusion were verified. The result CSVs referenced in the README were not found at the guessed repo paths (404). Repo license not verified.

---

## 7. Surveys of KV cache compression (2025–2026) and the open problems they identify

### Takeaway
The 2026 surveys are system-oriented and converge on: deployment gap (FlashAttention hides attention scores; per-token eviction does not free paged memory), lack of production case studies and framework integration, hybrid/adaptive methods, and hardware co-design. The benchmark literature adds multi-turn/multi-query robustness and retrieval-type tasks as the unsolved quality problems.

### Cited Findings
- "Towards Efficient Large Language Model Serving: A Survey on System-Aware KV Cache Optimization" (Jiang et al., ACL Findings 2026, arXiv 2607.08057): taxonomy by temporal (execution & scheduling), spatial (placement & migration) and structural (representation & retention: quantization, low-rank, structural, codec-based compression; allocation & reuse; eviction) behavior; analyzes cross-behavior co-design affinity and behavior–objective effects to reveal "overlooked regions and concrete open challenges"; companion repo has 432 stars and is still updated — [P] [Awesome-KV-Cache-Optimization](https://github.com/jjiantong/Awesome-KV-Cache-Optimization), [ACL Anthology 2026.findings-acl.1916](https://aclanthology.org/2026.findings-acl.1916.pdf)
- "KV Cache Optimization Strategies for Scalable and Efficient LLM Inference" (arXiv 2603.20397, March 2026): five directions — eviction, compression, hybrid memory, novel attention mechanisms, combined strategies; cites InfiniPot — [S] [arXiv 2603.20397](https://arxiv.org/abs/2603.20397v1)
- "A Survey on LLM Acceleration based on KV Cache Management" (Li et al., arXiv 2412.19442 v3): token-level (selection, budget allocation, merging, quantization, low-rank), model-level, system-level; future directions include real-world production case studies and addressing implementation complexity, scalability and framework integration — [S] [arXiv 2412.19442](https://arxiv.org/html/2412.19442v3)
- August 2025 review (arXiv 2508.06297): future directions = hybrid optimization, adaptive dynamic strategies, software–hardware co-design — [S] [arXiv 2508.06297](https://arxiv.org/html/2508.06297v1)
- "From Tensor Buffer to Distributed Memory Hierarchy: A Survey of KV Cache Management for LLM Serving" (arXiv 2607.02574) exists (title only) — [S] [arXiv 2607.02574](https://arxiv.org/pdf/2607.02574)
- NVIDIA Efficient AI blog "KV Cache Compression and Its Infra Problems" (12 June 2026; Mao, Chen, Huang, Yang, Wang, Han): most KV compression "works in the lab, much less in real deployment"; two infrastructure problems papers rarely discuss — (1) FlashAttention does not expose the attention scores many eviction methods rely on; (2) repeated token-level eviction frees no paged GPU memory (what matters is the count of freed blocks, not evicted tokens) — [S] [NVIDIA blog](https://research.nvidia.com/labs/eai/blogs/kv-cache-compression-and-its-infra-problems/)
- arXiv 2503.24000 reports that KV-compression gains diminish further when combined with FlashAttention and PagedAttention — [S] [arXiv 2503.24000](https://arxiv.org/html/2503.24000v1)
- SCBench: KV-cache-lifecycle view (generation, compression, retrieval, loading); sub-O(n) memory unresolved for multi-turn — [S] [arXiv 2412.10319](https://arxiv.org/abs/2412.10319)

### Inferences
- Open problems most relevant to a constant-memory multi-million-token design, synthesized across these sources: (a) query-agnostic retention that survives later, unknown, multiple queries; (b) bounded *peak* memory during prefill (true chunked prefill, not post-hoc pruning); (c) scoring without attention matrices; (d) block-granular freeing; (e) position handling after eviction; (f) evaluation at realistic lengths with absolute budgets and hard tasks (RULER multi-key/aggregation), which is largely missing.
- None of the surveys found appears to claim that constant memory at multi-million tokens with general-task fidelity is solved.

### Gaps
- The explicit "open challenges" lists in the ACL 2026 survey (Section 6) and in arXiv 2603.20397 could not be read; only their framing is sourced. The README reproduces the analysis figures as images only.

---

## 8. Per-token overhead of scoring/eviction, GPU-friendliness

### Takeaway
Attention-score-based evictors (H2O, SnapKV, TOVA, CAKE, …) need materialized attention weights, which optimized kernels (FlashAttention) do not expose; attention-free scores (key norm, key similarity, value norm, ladder patterns, sink+recent) are the kernel-compatible family. Token-wise eviction only pays off if it frees whole blocks/pages; reconstruction/catalyst-style scoring costs extra forward passes.

### Cited Findings
- FlashAttention hides attention scores; token-wise eviction does not free paged memory — [S] [NVIDIA blog, June 2026](https://research.nvidia.com/labs/eai/blogs/kv-cache-compression-and-its-infra-problems/)
- KeyDiff and LagKV are explicitly attention-free and FlashAttention-compatible; KeyDiff reports up to 30% lower end-to-end latency than other token-eviction methods — [S] [arXiv 2504.15364](https://arxiv.org/pdf/2504.15364v4); [P] [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)
- "StreamingLLM and KNorm are fastest → no attention accumulation. H2O incurs mild overhead" — [S] [Hold Onto That Thought poster / arXiv 2512.12008](https://arxiv.org/html/2512.12008v1)
- InfiniPot: ~1–3% TTFT overhead, context-length-independent throughput — [S] [alphaxiv overview](https://alphaxiv.org/overview/2410.01518v1) (secondary)
- KVzip: "near-lossless compression at the cost of multiple forward passes"; KVgrad: one backward pass per chunk; KVCompose: extra pass over the full context temporarily creating a ~2x-length KV cache; Fast KVzip / KVzap replace this with a lightweight gate or surrogate model — [P] [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress), [KVzip README](https://github.com/snu-mllab/KVzip)
- kvpress FAQ: memory reduced by about `compression_ratio * kv_cache_size`; decoding faster because the cache is smaller; decode-time compression runs every `compression_interval` steps (default 512), i.e. amortized rather than per token — [P] [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)
- Serving-system integrations of eviction with paging: Zipage (Microsoft, "Compressed PagedAttention", ACL Findings 2026) and DiffKV (SOSP 2025, "Differentiated Memory Management ... with Parallel KV Compaction") — [P] [Awesome-KV-Cache-Optimization README](https://github.com/jjiantong/Awesome-KV-Cache-Optimization)
- Bayreuth benchmark: KIVI and SnapKV slightly increase TTFT vs full KV; SnapKV has best throughput — [S] [arXiv 2607.05399](https://arxiv.org/pdf/2607.05399)
- KVzip README notes Gemma3 "has no optimized kernel yet", so compression gives no real efficiency gain there — per-head/non-uniform sparsity needs custom kernels to convert into speed — [P] [KVzip README](https://github.com/snu-mllab/KVzip)

### Inferences
- In a native C engine the FlashAttention objection is weaker (the engine owns the attention loop and can accumulate per-key score sums at ~1 add per attended key), but the memory-layout objection is stronger: per-head budgets (Ada-KV, H2O per-head) produce ragged caches; per-layer-uniform token sets (StreamingLLM, LaCache, KeyDiff with shared indices, InfiniPot's coarse token-level stage) keep contiguous arrays and SIMD-friendly attention. Batch eviction at compaction boundaries (InfiniPot/LaCache/kvpress DecodingPress style) amortizes cost to O(budget) every `interval` tokens and avoids per-token memmoves.
- Cost ranking per ingested token (lowest first): sink+recent / ladder index pattern (zero scoring) < key-norm or value-norm (one norm per key) < key similarity to an anchor (one dot product per key per head) < accumulated attention (needs explicit softmax weights) < catalyst prompt (extra forward pass of a short prompt per compaction) + NuC (needs per-token logits) < reconstruction (multiple full passes).

### Gaps
- No verified absolute timings (ms/token, compaction latency) for any method at 128K+; LaCache throughput/latency numbers were not found.
- The NVIDIA blog's proposed fix (the "geometric property hidden beneath RoPE") was not readable.
