# Episodic memory and KV-retrieval tiers for LLM inference, plus agent context compaction (as of December 2026)

Access note for the report writer: `arxiv.org` and `opentrain.ai` could not be fetched from this session (DNS blocked). Everything marked "search snippet" below comes from search-engine summaries of the arXiv pages, not from reading the paper. Items read directly from a primary page are marked "fetched". Numbers from 2026 papers (NoteBank, HeadMem, ReFold, py-kvcache) are all snippet-level and should be re-checked against the PDFs before they go into a plan.

## 1. EM-LLM (Fountas et al., ICLR 2025, arXiv 2407.09450): algorithm and results

### Takeaway
EM-LLM is InfLLM plus better chunk boundaries: it cuts the evicted token stream into variable-size "events" where the model's own next-token surprise spikes, optionally refines the cuts with a graph metric over attention keys, and retrieves whole events' KV by k-NN on representative tokens plus their temporal neighbours. Measured gains over InfLLM are small on average (0.2 to 1.8 LongBench points) and concentrated in retrieval tasks; it is the closest published, training-free, embedding-model-free design to a "second tier beside a small KV cache", with MIT-licensed code.

### Cited Findings
- Memory formation: tokens are grouped into episodic events "using a combination of Bayesian surprise and graph-theoretic boundary refinement in an online fashion"; segmentation needs no extra computation because surprise is a by-product of the forward pass; refinement is O(kn) (search snippet of the abstract) — [arXiv 2407.09450](https://arxiv.org/abs/2407.09450)
- Boundary rule: a boundary is placed where token surprise exceeds T = mu(t-tau) + gamma * sigma(t-tau), a moving-window mean plus scaled standard deviation; gamma controls sensitivity (search snippet; secondary summaries of the paper) — [themoonlight review](https://www.themoonlight.io/en/review/human-like-episodic-memory-for-infinite-context-llms), [arXiv PDF](https://arxiv.org/pdf/2407.09450)
- Retrieval is two-stage: a similarity buffer filled by k-NN over representative tokens, and a contiguity buffer (size kc) into which the temporal neighbours of retrieved events are enqueued; final context = initial tokens + buffers + local context. A contiguity buffer equal to or smaller than the similarity buffer works best (search snippet) — [arXiv PDF](https://arxiv.org/pdf/2407.09450)
- Released defaults (fetched from the repo page): `surprisal_threshold_gamma` 1.0; `similarity_metric` modularity (conductance optional; `intra_inter_sim` described as not working well); `similarity_refinement` false by default; `refine_from_layer` 20; `min_block_size` 8, `max_block_size` 128; `n_init` 128; `n_local` 4096; `n_mem` 2048 retrieved tokens; `repr_topk` 4 representative tokens per event; `contiguity_buffer_size` 0.3 of `n_mem`; `em_splitter` surprisal | random | sentence — [em-llm/EM-LLM-model](https://github.com/em-llm/EM-LLM-model)
- Offload tiers in the released code (fetched): representative tokens move to CPU past `vector_offload_threshold` = 50,000 tokens; disk offload (flag `-o`) starts past `disk_offload_threshold` = 300,000 tokens; `min_free_cpu_memory` = 100 GB; `max_cached_block` = 512 events on GPU — [em-llm/EM-LLM-model](https://github.com/em-llm/EM-LLM-model)
- License MIT; base models wired in `run.sh`: Mistral-7B-Instruct-v0.2, LLaMA-3, LLaMA-3.1-8B, Phi-3-mini, Phi-3.5-mini (fetched) — [em-llm/EM-LLM-model](https://github.com/em-llm/EM-LLM-model)
- LLaMA-3.1-8B, EM-LLM_S (4K local + 4K retrieved) vs RAG (NV-Embed-v2) vs full context, LongBench average: 51.58 vs 36.44 vs 39.30. Per task: PassageRetrieval 99.50 / 65.50 / 100.00; LCC (code completion) 67.45 / 13.16 / 19.30; RepoBench-P 64.33 / 18.66 / 18.33; TREC 71.50 / 22.50 / 4.50; Musique 25.37 / 30.90 / 33.52; NarrativeQA 26.05 / 22.54 / 29.14 (fetched) — [further_results.md](https://raw.githubusercontent.com/em-llm/EM-LLM-model/main/benchmark/further_results.md)
- Same setup on InfiniteBench: average 66.66 (EM-LLM) vs 58.97 (RAG) vs 66.33 (full context); Retrieve.KV 96.80 / 31.80 / 92.60; En.MC 44.54 / 64.19 / 58.07 (EM-LLM clearly worse there); Code.Debug 22.59 / 22.59 / 21.70 (fetched) — [further_results.md](https://raw.githubusercontent.com/em-llm/EM-LLM-model/main/benchmark/further_results.md)
- EM-LLM vs InfLLM, LongBench average: Mistral v2 43.7 vs 41.9 (SM+C variant); LLaMA-3 47.2 vs 47.0 (S); LLaMA-3.1 51.3 vs 51.1 (SM); Phi-3 35.4 vs 34.5 (S); Phi-3.5 34.9 vs 34.2 (S). InfiniteBench Retrieve.KV: Mistral 99 vs 95.6; LLaMA-3.1 90.2 vs 81; LLaMA-3 4.2 vs 5 (both fail). The best variant differs per model (fetched) — [further_results.md](https://raw.githubusercontent.com/em-llm/EM-LLM-model/main/benchmark/further_results.md)
- v1 abstract headline: 4.3% overall relative improvement over InfLLM, 33% on PassageRetrieval; later versions claim retrieval "across 10 million tokens" and surpassing full context "in most tasks" (search snippet) — [arXiv v1](https://arxiv.org/abs/2407.09450v1), [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c05144b635df16ac9bbf8246bbbd55ca-Abstract-Conference.html)
- The parent design, InfLLM (Xiao et al., arXiv 2402.04617, Feb 2024; NeurIPS 2024): evicted KV grouped into fixed blocks; each block represented by the `r_k` tokens with highest representative score; only the `k_m` best blocks are loaded into attention; most units live in CPU RAM; tested to 1,024K tokens; no training (search snippet) — [arXiv 2402.04617](https://arxiv.org/abs/2402.04617), [thunlp/InfLLM](https://github.com/thunlp/InfLLM)

### Inferences
- The large LongBench "wins" over full context are on tasks where an 8B model with a long prompt collapses (TREC 4.5, LCC 19.3, SAMSum 8.7 for full context). They measure the damage of long context to a small model as much as the quality of the memory. On multi-hop QA (Musique) and long-novel multiple choice (En.MC), EM-LLM loses to both RAG and full context.
- The surprise-based segmentation itself contributes little: the improvement over InfLLM's fixed blocks is 0.2 points on the two LLaMA models. The transferable ideas for ds4 are (a) block-level KV with a handful of representative key vectors as the index, (b) the contiguity buffer, and (c) the three-tier placement GPU → host RAM → disk at 50K / 300K tokens.
- Refinement being off by default and the S variant being reported for three of five models suggests the graph-theoretic step is optional engineering, not the core.
- The code-task numbers (LCC 67, RepoBench-P 64) are completion-style similarity metrics, not agentic coding; they say nothing about recovering an exact identifier or number from far back.

### Gaps
- Exact form of the adjacency matrix used for modularity/conductance (which layers' keys, which similarity) was not read from the paper; the only primary evidence is the config `refine_from_layer: 20`.
- The 10M-token retrieval experiment (model, task, accuracy, time) is not in the fetched results file; only the claim is confirmed.
- No latency, throughput or bytes-per-token figures for EM-LLM's CPU/disk offload were found. No results on LongMemEval, LoCoMo, RULER or LongBench v2 were found for EM-LLM or InfLLM.
- How retrieved KV keeps its positional encoding (retrieved blocks carry KV computed at their original position and with their original left context) was not verified from the paper text.

## 2. CacheBlend and related KV reuse / blending (TurboRAG, RAGCache, KVLink, EPIC, prompt-cache composition)

### Takeaway
Splicing independently precomputed KV chunks breaks two things: position (fixable for RoPE models by re-rotating keys, since only relative distance matters) and missing cross-chunk attention (not fixable for free). Training-free fixes recompute a subset of tokens (CacheBlend about 15% per layer; EPIC a few tokens at each chunk start); the alternatives (TurboRAG, KVLink) fine-tune the model, which is outside this plan's constraints.

### Cited Findings
- CacheBlend (Yao et al., arXiv 2405.16444, May 2024; EuroSys 2025): reuses precomputed per-chunk KV and selectively recomputes the tokens with the highest KV deviation (HKVD); "an update fraction of less than 15% can typically generate same-quality responses"; recomputing r% of tokens per layer costs r% of a full prefill; TTFT reduced 2.2 to 3.3x and throughput raised 2.8 to 5x; implemented on vLLM, code in the LMCache repository (search snippet) — [arXiv 2405.16444](https://arxiv.org/abs/2405.16444), [Microsoft Research page](https://www.microsoft.com/en-us/research/publication/you-only-prefill-once-combining-cached-knowledge-for-large-language-model-serving-with-cacheblend/)
- The baseline for CacheBlend's 2.2 to 3.3x differs by version: v3 states it against prefix caching, the EuroSys / v2 abstract against full KV recompute (search snippet; conflict noted) — [arXiv v3](https://arxiv.org/html/2405.16444v3); contradicted by [arXiv v2](https://arxiv.org/abs/2405.16444v2)
- EPIC (Hu et al., arXiv 2410.15332, Oct 2024; ICML 2025): defines position-independent caching (PIC); its linking algorithm (AttnLink in v1, LegoLink in v3) uses static attention sparsity and removes the attention-sink effect at each chunk start so only a small fixed set of tokens is recomputed; up to 8x TTFT and 7x throughput over existing systems with negligible accuracy loss; measures CacheBlend's own overhead at 16.3% to 63.56% of TTFT; code at github.com/DerekHJH/epic (search snippet) — [arXiv 2410.15332](https://arxiv.org/abs/2410.15332), [ICML 2025 poster](https://icml.cc/virtual/2025/poster/43926)
- TurboRAG (Lu et al., arXiv 2410.07590; EMNLP 2025): KV of each document precomputed offline; relies on the fact that for RoPE "the absolute token index is irrelevant; only pairwise distance matters"; fine-tunes the LLM to tolerate independent chunk attention; TTFT reduced up to 9.4x (8.6x average) with accuracy comparable to standard RAG (search snippet) — [ACL Anthology](https://aclanthology.org/2025.emnlp-main.334), [arXiv 2410.07590](https://arxiv.org/abs/2410.07590v1)
- KVLink (arXiv 2502.16002, Feb 2025; NeurIPS 2025): per-document KV precomputed independently, positional embeddings adjusted at inference, and a small set of trainable link tokens inserted between segments to restore cross-document attention; +4% average QA accuracy over prior methods on 7 datasets; TTFT down up to 96%; 90% latency cut at 5,000 context tokens (search snippet) — [arXiv 2502.16002](https://arxiv.org/abs/2502.16002), [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/poster/116061)
- RAGCache (Jin et al., arXiv 2404.12457, Apr 2024): stores KV of retrieved documents in a prefix "knowledge tree" across GPU and host memory; up to 4x lower TTFT and 2.1x throughput vs vLLM+Faiss, 3.5x / 1.8x vs SGLang. It is prefix-ordered reuse, so no mismatch to repair, but a chunk's KV is only valid behind the same prefix (search snippet) — [arXiv 2404.12457](https://arxiv.org/abs/2404.12457v2)
- FusionRAG (2026) restates the failure mode: independently computed chunk KV "produces overlapping position IDs when naively concatenated"; prefill is 95.53% of inference time in its RAG setting (search snippet) — [arXiv 2601.12904](https://arxiv.org/html/2601.12904v1)

### Inferences
- For a frozen model the only menu is: (1) exact prefix reuse (lossless, but order-bound), (2) re-rotate RoPE and recompute some tokens (CacheBlend / EPIC), (3) accept the mismatch (InfLLM / EM-LLM do exactly this: retrieved blocks keep KV computed in their original context and it works well enough for retrieval tasks).
- Memory records retrieved for a coding agent are short (hundreds to a few thousand tokens). At that size, recomputing 15% per layer plus the bookkeeping saves little against simply re-prefilling the text; CacheBlend-style blending pays off for many large chunks per request, which is the RAG serving case, not the single-user agent case.
- A record's KV computed in its original context contains information from that context (it attended to what came before). That is an asset for recall (InfLLM's argument) and a liability for correctness after the surrounding facts changed (see staleness, section 8).

### Gaps
- CacheBlend's exact RoPE handling, HKVD selection procedure (layer-1 full recompute, gradual filtering), per-token KV size and its storage-device controller numbers could not be read: the arXiv HTML fetch was blocked.
- "KV cache as memory" as a named paper was not identified; Block-Attention (RAG) was searched and not returned. No license was verified for EPIC, KVLink or TurboRAG repos. LMCache's license was not fetched this session.
- None of these systems were found evaluated on DeepSeek/Qwen/GLM-class MoE models or on models with non-standard attention; all cited numbers are for 7B to 70B dense models on RAG QA.

## 3. NoteBank, and conversation-memory systems (MemGPT/Letta, Mem0, Zep, A-MEM, HippoRAG, LongMemEval)

### Takeaway
Conversation-memory products all store text (facts, graphs, summaries) and re-enter as prompt text; their benchmark numbers are vendor-reported, mutually disputed and mostly use GPT-4o-class answerers. The most useful data point for this plan is negative: a plain filesystem-plus-search agent and even a full-context baseline land in the same range as the dedicated memory layers on LoCoMo.

### Cited Findings
- NoteBank = "History Replays Itself: Unleashing Long-Context Capability in Linear Attention" (arXiv 2610.15715, Oct 2026): a sparse episodic memory that stores selected text ahead of any known query, reuses the backbone's own features to write and address entries, and feeds retrieved evidence back through the model's normal forward pass; argues the fixed recurrent state need not carry all long-term storage (search snippet of a mirror page; not read) — [opentrain.ai mirror](https://www.opentrain.ai/papers/history-replays-itself-unleashing-long-context-capability-in-linear-attention--arxiv-2610.15715/)
- LongMemEval (Wu et al., arXiv 2410.10813; ICLR 2025): 500 questions over five memory abilities; the standard setting is about 115k tokens (about 40 sessions); commercial assistants and long-context LLMs show a 30% accuracy drop over sustained interactions; a cleaned dataset version exists (search snippet) — [arXiv 2410.10813](https://arxiv.org/abs/2410.10813v2), [repo README](https://raw.githubusercontent.com/xiaowu0162/LongMemEval/main/README.md)
- Zep (temporal knowledge graph) self-reports 71.2% on LongMemEval with GPT-4o vs 60.2% for full context (search snippet) — [Zep blog](https://blog.getzep.com/state-of-the-art-agent-memory/)
- Mem0 self-reports 94.4% on LongMemEval for its April 2026 algorithm at about 6,800 tokens per query; another Mem0 page says 93.4% (search snippet; vendor numbers, internally inconsistent) — [Mem0 blog](https://mem0.ai/blog/ai-memory-benchmarks), [Mem0 library page](https://mem0.ai/library/agent-memory/ai-memory-benchmarks-in-2026)
- Letta (Aug 2025): an agent using only filesystem tools scored 74.0% on LoCoMo with GPT-4o mini, above Mem0's then-reported 68.5% for its graph variant (search snippet) — [Letta blog](https://www.letta.com/blog/benchmarking-ai-agent-memory)
- A third-party analysis says a plain full-context baseline scores about 73% on the same LoCoMo setup, and that Mem0 (92.5%) and Zep (94.7%) 2026 claims use different models and evaluation setups (search snippet; secondary, low reliability) — [DEV Community post](https://dev.to/gaurav_dadhich/the-state-of-ai-memory-in-2026-claimed-vs-observed-1n94)
- Small-model data point: HeadMem on Llama-3.1-8B, LongMemEval-S: 43.2% with BM25 fusion vs 45.3% for dense RAG (not significantly different) (search snippet, via social/news summaries of the paper) — [arXiv 2611.41395](https://arxiv.org/abs/2611.41395)

### Inferences
- LoCoMo no longer discriminates: grep-over-files, full context and graph memory are within noise of each other with a capable answer model. LongMemEval still does, but every high score uses a frontier answerer and an LLM judge; nothing found shows a local 8B to 35B model above roughly 45% on LongMemEval-S.
- NoteBank is the published design closest to "store text, select with the model's own features, replay through the normal forward pass", and it predates December 2026. It targets linear-attention/recurrent models, so its results do not transfer numerically to a transformer with a small KV window, but the architecture does.

### Gaps
- NoteBank: authors, write-selection signal, addressing features, benchmarks, numbers and code/license could not be verified; the only source is a search summary of a mirror.
- MemGPT/Letta (arXiv 2310.08560, Oct 2023: OS-style paging between main context, recall storage and archival storage, via function calls), Mem0 (arXiv 2504.19413), A-MEM (arXiv 2502.12110), HippoRAG / HippoRAG 2 (arXiv 2405.14831, 2502.14802): mechanisms and results were not retrieved this session; identifiers given from background knowledge only. All of them use an external embedding model and/or extra LLM calls at write time, as far as I know, which puts them outside the "no separate embedding model" constraint.
- No independent head-to-head of Zep / Mem0 / Letta on LongMemEval was found. No RULER or LongBench v2 results were found for any memory system in this section.

## 4. Retrieval using the model's own signals instead of an embedding model: prior art with dates

### Takeaway
Selecting what to recall from the LLM's own attention or key vectors is well published from early 2024 onward, and by late 2026 there is a compact form (HeadMem: 32 to 448 bytes per token of stored keys from a few "retrieval heads"). Using surprisal to decide what to store or where to cut is published since July 2024 (EM-LLM).

### Cited Findings
- Feb 2024, InfLLM: relevance of a stored KV block = attention-style score between current query vectors and the block's representative token keys; training-free — [arXiv 2402.04617](https://arxiv.org/abs/2402.04617)
- Jul 2024, EM-LLM: surprise (next-token negative log-likelihood) thresholded over a moving window decides event boundaries; k-NN on representative tokens plus temporal contiguity decides recall — [arXiv 2407.09450](https://arxiv.org/abs/2407.09450)
- 2024 (Findings of EMNLP), LongHeads: training-free framework exploiting attention-head structure to pick relevant chunks of a long input — [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.417.pdf)
- Feb 2025, InfiniRetri: works on any Transformer without training, uses the model's own attention in place of an embedding model, and keeps sentence-level token IDs (text) selected by attention score instead of KV (search snippet) — [arXiv 2502.12962](https://arxiv.org/abs/2502.12962)
- Mar 2025, ATTRIEVAL: training-free retrieval of relevant facts from long context using internal attention weights; gains reported at 32K context (search snippet) — [arXiv 2503.09819](https://arxiv.org/abs/2503.09819)
- 2025 (EMNLP), Query-Focused Retrieval Heads (QRRetriever): identifies heads by aggregating attention with respect to the query and uses them as retrieval scores for long-context reasoning and re-ranking (search snippet) — [ACL Anthology](https://aclanthology.org/2025.emnlp-main.1214.pdf)
- Feb 2026, AttentionRetriever: attention scores are more precise than model outputs at collecting relevant information and suffer less from lost-in-the-middle (search snippet) — [arXiv 2602.12278](https://arxiv.org/html/2602.12278)
- Nov 2026, HeadMem: query-agnostic, training-free; retrieval heads identified once per model; only their compressed keys are stored; later the model's own retrieval signal picks which history tokens to re-read; 448 bytes/token on Llama-3.1-8B, 32 bytes/token with the top two heads, stated as 290x smaller than the KV cache; 128k multi-question task: 72.1 (73.9 with BM25 fusion) vs 69.4 full cache vs 6.9 to 10.3 SnapKV (search snippet from social and news summaries; verify in the paper) — [arXiv 2611.41395](https://arxiv.org/abs/2611.41395)
- Oct 2026, NoteBank: backbone's own features used to write and address stored text (search snippet) — [opentrain.ai mirror](https://www.opentrain.ai/papers/history-replays-itself-unleashing-long-context-capability-in-linear-attention--arxiv-2610.15715/)

### Inferences
- Earlier publications that already disclose the elements attributed in the brief to SGF's "orbital memory/recall" (not legal advice; a patent professional must judge claim scope):
  - storing statement text rather than KV, chosen by a model-internal signal: InfiniRetri (Feb 2025), NoteBank (Oct 2026); text stores in general: MemGPT (Oct 2023, background knowledge);
  - surprisal as the gate for what gets formed into memory: EM-LLM (Jul 2024);
  - bringing a record back as KV rather than as prompt text: InfLLM (Feb 2024), EM-LLM (Jul 2024);
  - computing a chunk's KV in a separate context and splicing it into the live one: prompt-cache composition, CacheBlend (May 2024), TurboRAG and EPIC (Oct 2024), KVLink (Feb 2025);
  - replaying stored text through the normal forward pass: NoteBank (Oct 2026), HeadMem's "re-read" (Nov 2026).
- For ds4 the cheapest index is HeadMem-like: a few key vectors per token (or per block, as in InfLLM's 4 representative tokens) kept in host RAM, scored against the current query vectors of the same heads. It reuses computation already done during prefill and needs no second model.
- A lexical index (BM25 / grep) over the lossless text log is complementary: HeadMem's best numbers use BM25 fusion, and exact identifiers, hashes and numbers are what lexical search is good at and dense signals are bad at.

### Gaps
- "Attention in Large Language Models Yields Efficient Zero-Shot Re-Rankers" (ICR, arXiv 2410.02642, Oct 2024) was searched and not returned; cited from background knowledge only.
- Titans (Google, arXiv 2501.00663, Jan 2025) uses a gradient-based "surprise" to decide what to write into a neural memory, but needs training; not retrieved this session, background knowledge only.
- No paper was found that gates storage by surprisal at the statement level specifically and then evaluates exact-detail recall (numbers, names, code) at million-token distance. No hidden-state-similarity-at-intermediate-layers retrieval paper was verified beyond the attention/key-based ones above.
- HeadMem's code availability and license were not found.

## 5. KV offloading to SSD/host and paging (LMCache, llama.cpp slots, CacheGen)

### Takeaway
Restoring KV from local SSD is one to two orders of magnitude faster than re-prefilling the same tokens, but KV is enormous: tens to over a hundred KiB per token uncompressed, so a million tokens of KV is tens of GB even after CacheGen-class compression. Disk-backed KV is a session-resume and prefix-reuse tool, not a searchable long-term memory.

### Cited Findings
- llama.cpp server exposes slot save/restore to files via `--slot-save-path`; files are written only when the save endpoint is called; an auto-persist request was closed as not planned (search snippet) — [llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- Reported sizes vary by model: about 128 KiB/token estimated for an 8B-class model at f16 (about 2 GiB for 16k tokens); about 40 KiB/token measured on another model; 219 MB for about 4K tokens and about 2.7 GB for a 50K-token chat; 304 MB for 19,794 tokens on a small hybrid model (search snippet; community reports) — [lemonade issue #2962](https://github.com/lemonade-sdk/lemonade/issues/2962), [ai-muninn blog](https://ai-muninn.com/en/blog/kv-cache-disk-restore-7x), [CambrianTech llama.cpp PR #70](https://github.com/CambrianTech/llama.cpp/pull/70)
- Restore vs re-prefill: 87 ms restore (211 ms save) for a 219 MB file; 105 ms restore vs 9.4 s to re-prefill 7,048 tokens at 739 t/s; 0.7 s to restore a 0.5 GB file vs 9.1 s for a cold 25k-token prefill on an RTX 5080 laptop (search snippet; page-cache state not controlled) — [ai-muninn blog](https://ai-muninn.com/en/blog/kv-cache-disk-restore-7x)
- CacheGen (Liu et al., arXiv 2310.07240; SIGCOMM 2024): custom quantization plus arithmetic coding of KV into a bitstream; 3.5 to 4.3x smaller than default quantization at similar task quality; code at UChi-JCL/CacheGen (search snippet) — [arXiv 2310.07240](https://arxiv.org/abs/2310.07240v6)
- LMCache (arXiv 2510.09665): KV stored and loaded in configurable chunks much larger than a page; tiers are CPU memory, local disk, remote disk, Redis (search snippet) — [arXiv 2510.09665](https://arxiv.org/html/2510.09665v2)
- py-kvcache (arXiv 2609.11744, 2026): on disk-only cache-hit paths it is about 1.5x faster than LMCache without preload and 2.0 to 2.5x with preload (search snippet) — [arXiv 2609.11744](https://arxiv.org/pdf/2609.11744)
- Red Hat benchmark (Nov 2026, H100, roughly 50K-token agentic prompts): tiered KV offload gave up to 5.8x throughput and cut mean TTFT from 60 s to 10 s; CPU-RAM tier alone 3.3x; local NVMe was the lowest-latency secondary tier (search snippet) — [Red Hat Developer](https://developers.redhat.com/articles/2026/11/02/benchmarking-tiered-kv-cache-offloading-h100-gpus-openshift-ai-3-5)
- ds4 already has this tier: sessions saved under `~/.ds4/kvcache` with `/save`, `/list`, `/switch`, `/del`, and `/strip` (keeps text and title, drops the KV payload, so resuming needs a prefill); "compatible local KV snapshots avoid rebuilding the prompt"; sessions with images cannot be saved yet (fetched) — [antirez/ds4 README](https://raw.githubusercontent.com/antirez/ds4/master/README.md)
- EM-LLM's code moves KV blocks to disk past 300,000 tokens and keeps 512 blocks on GPU (fetched) — [em-llm/EM-LLM-model](https://github.com/em-llm/EM-LLM-model)

### Inferences
- Arithmetic from the figures above: at 40 to 128 KiB/token, 1M tokens of raw KV is about 38 to 122 GiB; with CacheGen's roughly 4x it is still about 10 to 30 GiB. The same 1M tokens as text is about 4 MB. A HeadMem-style key index at 32 to 448 bytes/token is 32 to 448 MB per million tokens.
- So on a 128 GB Spark whose RAM is mostly model weights, the affordable layout is: text log on disk (lossless, negligible size), a small key/lexical index in RAM, and full KV only for the live window plus a handful of recent or pinned blocks.

### Gaps
- No sourced NVMe sequential-read figure for the DGX Spark's SSD was found, so KV load time on the target machine cannot be stated; it must be measured.
- ds4's KV file format, size per token for its supported models, and automatic checkpoint behaviour are in `docs/SERVER.md`, which was not fetched.
- vLLM-native KV offload numbers, and any "disk-backed attention" system that pages KV from NVMe inside the attention loop with published tokens/s, were not found. LMCache's own standalone NVMe throughput numbers were not retrieved.

## 6. Agent context compaction for coding agents: measured effect

### Takeaway
The best controlled evidence says dropping old tool outputs works as well as LLM summarization on SWE-bench Verified at half the cost of doing nothing, because tool observations are about 84% of the tokens. Learned or structured folding helps further only with training; reversible, training-free folding (stub now, restore on demand) is the newest direction and keeps success flat while cutting tokens.

### Cited Findings
- "The Complexity Trap" (JetBrains Research, arXiv 2508.21433; NeurIPS 2025 workshop): observation tokens are about 84% of an average SWE-agent turn; simple observation masking halves cost vs the raw agent and matches or slightly beats LLM summarization on SWE-bench Verified across five model configurations; e.g. Qwen3-Coder 480B solve rate 53.8% raw vs 54.8% with masking; a hybrid cuts cost a further 7% vs masking and 11% vs summarization; OpenHands replication described as initial evidence only (search snippet) — [arXiv 2508.21433](https://arxiv.org/abs/2508.21433v3)
- Context-Folding (arXiv 2510.11967; ICML 2026): agent gets `branch` and `return` actions; a returned branch is replaced in the main thread by its summary; with FoldGRPO training it reaches 0.580 pass@1 on SWE-bench Verified with a 32K active context, reported as +8.8% absolute over 327K-context ReAct; without RL the folding agent underperformed long-context ReAct (search snippet). A second snippet gives 0.492 untrained vs 0.550 RL-trained on Seed-OSS-36B (numbers differ between snippets; check the paper) — [arXiv 2510.11967](https://arxiv.org/abs/2510.11967v1), [PMLR v306](https://proceedings.mlr.press/v306/sun26x.html)
- ReFold (arXiv 2610.07863, Oct 2026): training-free rendering layer; the full interaction history is preserved and only the rendered context is compressed; content an earlier turn already displayed becomes a stub, turns the agent reports finished fold to a one-line note; a wrong removal costs one restore from history; claims up to 2.5x fewer tokens and half the KV-cache memory per session without degrading success on five benchmarks and two frontier models; appendix on 21 SWE-bench Verified tasks with Claude Opus 4.8: 13 resolved base vs 12 with ReFold, tokens down 24%, cost down 11% (search snippet; small sample; no maintained code found) — [arXiv 2610.07863](https://arxiv.org/pdf/2610.07863)
- Anthropic (29 Sep 2025, vendor internal eval): context editing (clearing stale tool results) alone improved an agentic-search eval by 29%; with the file-based memory tool, 39%; in a 100-turn web-search eval context editing cut token consumption by 84%; the memory tool is client-side files driven by tool calls (search snippet) — [Anthropic: context management](https://www.anthropic.com/news/context-management)
- Anthropic's engineering guidance defines "context rot": recall accuracy falls as the token count in the window grows; goal is the smallest set of high-signal tokens (search snippet) — [Anthropic engineering](https://anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- Claude Code compaction as described by third parties: an auto-compact that summarizes the conversation and clears old tool outputs when a threshold is crossed, plus a lighter "micro-compact" that removes old tool results only, and manual `/compact`; reported thresholds are inconsistent across sources (search snippet; third-party, unverified) — [The New Stack](https://thenewstack.io/claude-code-400k-autocompact/), [DEV Community](https://dev.to/oldeucryptoboi/how-claude-code-manages-infinite-conversations-in-a-finite-context-window-4ld0)
- Recursive Language Models (Zhang, Kraska, Khattab, arXiv 2512.24601, Dec 2025): the long prompt lives in a REPL variable and the model inspects, slices and recursively calls itself on pieces; RLM-GPT-5 91.3% on BrowseComp+ vs 70.5% for a GPT-5 summary agent; about 50% on OOLONG-Pairs at 1M tokens; RLM-Qwen3-8B 14% vs 0% base (search snippet) — [arXiv 2512.24601](https://arxiv.org/abs/2512.24601)
- Independent RLM reproduction (Wang, CUHK, arXiv 2603.02615, Mar 2026): RLM at depth 1 helps models that fail on long context but hurt S-NIAH for base models already at 100%; depth 2 made models "overthink" (search snippet) — [arXiv 2603.02615](https://arxiv.org/html/2603.02615v1)
- ds4's own agent keeps a searchable chat log under `~/.ds4/chatlogs/` that survives context compaction, recording turn numbers, speakers and, for tools, name, path and outcome; tool output and private reasoning are omitted from the log (fetched) — [antirez/ds4 README](https://raw.githubusercontent.com/antirez/ds4/master/README.md)

### Inferences
- What is safe to lose: the body of old tool outputs that can be regenerated (file reads, greps, test logs), since masking them does not lower solve rate. What the cited designs take care to keep: the agent's own actions and reasoning trail (masking keeps them verbatim), and a pointer that lets the content be restored (ReFold stubs, Anthropic memory files, RLM variable).
- No retrieved study isolates which lost item hurts most (file contents vs tool outputs vs decisions). The indirect evidence points at decisions and state that cannot be re-derived from the environment: untrained summary-and-fold agents underperform long-context ReAct, while masking re-derivable observations is free.
- The ds4 chat log currently omits tool output. A lossless second tier needs the tool output too (or at least the command and a content hash, so re-execution can be checked for drift).

### Gaps
- No primary Anthropic description of Claude Code's compaction prompt, thresholds or measured task-success effect was retrieved; OpenHands condenser documentation and SWE-agent history-processor docs were not fetched; Factory.ai's compression evaluation was searched and not returned.
- No controlled measurement of compaction on multi-hour or multi-day coding sessions (millions of tokens) was found; SWE-bench Verified tasks are short-horizon.
- Sub-agent summarization as a compaction method: no quantitative coding-task result was found.

## 7. Which memory design fits coding-agent workloads (tool outputs dominate)?

### Takeaway
A lossless on-disk log plus re-read (grep, re-run the tool, re-open the file) fits best; summaries serve as the always-in-context index of decisions; KV retrieval is the wrong unit for tool outputs because they are large, cheap to regenerate and go stale.

### Cited Findings
- Tool observations are about 84% of tokens in a SWE-agent turn, and dropping old ones does not lower solve rate — [arXiv 2508.21433](https://arxiv.org/abs/2508.21433v3)
- A filesystem-tools agent (74.0% LoCoMo) matched or beat specialised memory layers — [Letta blog](https://www.letta.com/blog/benchmarking-ai-agent-memory)
- Reversible stubs with restore-from-history keep success flat while cutting tokens up to 2.5x (snippet-level claim) — [arXiv 2610.07863](https://arxiv.org/pdf/2610.07863)
- File-based memory plus clearing stale tool results gave Anthropic's largest reported gain (39%) — [Anthropic: context management](https://www.anthropic.com/news/context-management)
- KV-retrieval memory wins on exact-retrieval tasks (Retrieve.KV 96.8, PassageRetrieval 99.5 on an 8B model) but loses on multi-hop and long-narrative comprehension — [EM-LLM further_results.md](https://raw.githubusercontent.com/em-llm/EM-LLM-model/main/benchmark/further_results.md)
- Raw KV costs 40 to 128 KiB per token on disk in community measurements — [lemonade issue #2962](https://github.com/lemonade-sdk/lemonade/issues/2962), [ai-muninn blog](https://ai-muninn.com/en/blog/kv-cache-disk-restore-7x)

### Inferences
- Proposed tiering for ds4 (my synthesis, not a published design): tier 0 the fixed-size live KV; tier 1 a compact running summary and task state kept in context; tier 2 a lossless append-only text log of every turn and tool result on disk, addressed by turn id, with a lexical index; tier 3 (optional, experimental) a per-block key index from the model's own retrieval heads to rank log records when the query has no usable keyword. Records re-enter as prompt text and are re-prefilled.
- KV injection is worth testing only for a narrow case: conversational or specification text (user requirements, design decisions) that never goes stale, where exact wording matters and the record is recalled repeatedly.
- The model can drive tier 2 itself with ordinary tools (search log, open turn N), which is what RLM, Letta's filesystem agent and Anthropic's memory tool have in common, and needs no engine change beyond keeping the log complete.

### Gaps
- No benchmark was found that compares lossless-log-plus-grep, KV retrieval and summaries on the same long-horizon coding workload. The recommendation above is an inference from separate studies.
- No result was found on RULER or LongBench v2 for any of the three designs at local-model sizes.

## 8. Costs: re-prefill of a rehydrated record vs loading stored KV from disk; staleness

### Takeaway
Loading KV is roughly 10 to 100x faster than re-prefilling the same tokens, but for the record sizes a memory tier recalls (hundreds to a few thousand tokens) re-prefill costs about a second on a Spark with a fast model and several seconds with a slow one, while stored KV costs about four orders of magnitude more disk and is tied to the exact model, quantization and left context it was computed with.

### Cited Findings
- ds4 prefill on a single DGX Spark: Qwen4-35B-A3B Q4 at 2,300 t/s on an 8,192-token prompt; Qwen3.8 Flash Next Q2 at 250 t/s (16K prompt); DeepSeek V4.1 Flash Q2 at 384 t/s for a 32K initial prompt and 88 t/s for a 3.2K append with a 64 GiB cache budget, 93 to 96 t/s with SSD streaming (fetched) — [ds4 README](https://raw.githubusercontent.com/antirez/ds4/master/README.md), [ds4 docs/DGX_SPARK.md](https://raw.githubusercontent.com/antirez/ds4/master/docs/DGX_SPARK.md)
- KV restore measurements elsewhere: 105 ms vs 9.4 s re-prefill for 7,048 tokens (about 90x); 0.7 s vs 9.1 s for about 25k tokens (about 13x) — [ai-muninn blog](https://ai-muninn.com/en/blog/kv-cache-disk-restore-7x)
- CacheBlend: recomputing r% of tokens per layer costs r% of full prefill; under 15% is typically enough — [arXiv 2405.16444](https://arxiv.org/abs/2405.16444)
- EPIC measured CacheBlend's overhead at 16.3% to 63.56% of TTFT — [arXiv 2410.15332](https://arxiv.org/abs/2410.15332)
- ds4 `/strip` exists precisely to drop the large KV payload and fall back to prefill on resume — [ds4 README](https://raw.githubusercontent.com/antirez/ds4/master/README.md)

### Inferences
- Worked example from the cited rates: rehydrating a 2,000-token record by re-prefill takes about 0.9 s at 2,300 t/s, about 8 s at 250 t/s, and about 23 s at 88 t/s. The same record as stored KV is about 80 to 250 MB (40 to 128 KiB/token), a sub-second read on any NVMe, plus whatever blending recompute is needed. So KV loading only clearly wins for the slow-prefill models, and there the appended-token prefill rate (88 t/s for V4.1 Q2) is the number that matters.
- Staleness has three layers: (1) content staleness: a stored file read or test output may no longer match the repository, which affects text and KV alike but text can be cheaply re-validated by hash or re-run; (2) context staleness: KV was computed attending to a left context that is no longer present, so it encodes relations to things the model can no longer see; (3) artifact staleness: KV is invalid after any change of model file, quantization, tokenizer, chat template or system prompt prefix, while text survives all of them.
- Re-prefilled text is always consistent with the current window and with position encoding; it is the only option that is exact by construction.

### Gaps
- No measurement of ds4 KV save/load size or time on a DGX Spark, and no sourced read throughput of the Spark's NVMe, were found. The worked example uses llama.cpp community sizes, which may differ a lot for ds4's models (MoE, different head counts, possible KV quantization).
- No published accuracy comparison of "retrieved KV injected with mismatched context" versus "same record re-prefilled as text" on exact-detail recall was found; InfLLM/EM-LLM compare against RAG with a different retriever, which confounds selection with injection.
- Whether ds4's attention implementation allows non-contiguous KV insertion (position handling for its supported models) was not checked.
