# Benchmarks and evaluation methodology for long-context inference and bounded/compressed KV caches (as of 2026-12-14)

Verification legend used below:
- **[P]** read from the primary source in this session (repo file, README, licence file).
- **[S]** taken from a search-result summary of the primary source (arXiv abstract/HTML snippet); numbers not re-read in the full text.
- Direct fetch of `arxiv.org` and `epub.uni-bayreuth.de` was blocked in this environment, so every arXiv paper below is **[S]** unless a GitHub file is cited.

## 1. RULER (Hsieh et al., arXiv 2404.06654; NVIDIA/RULER)

### Takeaway
RULER is the cheapest fully offline, auto-generated, arbitrarily long benchmark and the de facto comparison point for KV-compression papers, but its published reference numbers stop at 128K and its scoring is a lenient substring match. At 1M+ tokens the default 500 samples per task is unaffordable on one DGX Spark, so the harness has to subsample and report intervals.

### Cited Findings
- The 13 task configurations are: `niah_single_1` (noise haystack, word key, number value), `niah_single_2` (essay haystack, word key, number value), `niah_single_3` (essay haystack, word key, UUID value), `niah_multikey_1` (essay, 4 keys of which 1 queried), `niah_multikey_2` (haystack made entirely of needles, word keys), `niah_multikey_3` (haystack of needles, UUID keys and UUID values), `niah_multivalue` (4 values for one key), `niah_multiquery` (4 queries), `vt` (variable tracking, 1 chain, 4 hops, noise haystack), `cwe` (common words extraction, freq_cw 30, freq_ucw 3, num_cw 10), `fwe` (frequent words extraction, alpha 2.0), `qa_1` (SQuAD), `qa_2` (HotpotQA). [P] — [scripts/synthetic.yaml](https://raw.githubusercontent.com/NVIDIA/RULER/main/scripts/synthetic.yaml)
- The four categories are retrieval, multi-hop tracing, aggregation and question answering. [P] — [NVIDIA/RULER README](https://github.com/NVIDIA/RULER)
- Default sample count is `NUM_SAMPLES=500` per task per length. [P] — [scripts/config_tasks.sh](https://raw.githubusercontent.com/NVIDIA/RULER/main/scripts/config_tasks.sh)
- Lengths are generated per model: `data/prepare.py` takes `--tokenizer_path`, `--tokenizer_type`, `--max_seq_length` and `--model_template_type`, so the haystack is sized with the target model's tokenizer and chat template; it is not a fixed dataset. [P] — [scripts/run.sh](https://raw.githubusercontent.com/NVIDIA/RULER/main/scripts/run.sh)
- Scoring is case-insensitive substring containment, with no normalisation and no penalty for extra output. `string_match_all` (niah, vt, cwe, fwe) gives the fraction of reference strings found in the prediction; `string_match_part` (qa) gives 1 if any reference is found. [P] — [scripts/eval/synthetic/constants.py](https://raw.githubusercontent.com/NVIDIA/RULER/main/scripts/eval/synthetic/constants.py)
- The 85.6 threshold is Llama-2-7B's score at 4K; a model's "effective length" is the longest length at which it stays above that bar. The README states that almost all models fall below the threshold before their claimed context length. [P] — [NVIDIA/RULER README](https://github.com/NVIDIA/RULER)
- Supported client frameworks are `hf`, `vllm`, `trtllm`, `openai`, `gemini` (and `sglang` in `run.sh`). The README does not document a custom base URL for the `openai` framework. Requirements and Docker instructions on `main` are marked deprecated in favour of the `rulerv1-ns` and `rulerv2-ns` branches. [P] — [NVIDIA/RULER README](https://github.com/NVIDIA/RULER), [run.sh](https://raw.githubusercontent.com/NVIDIA/RULER/main/scripts/run.sh)
- Licence: Apache-2.0; stated as research-only, not an official NVIDIA product. [P] — [NVIDIA/RULER README](https://github.com/NVIDIA/RULER)
- Leaderboard reference rows relevant to the target model family (score % at 4K / 8K / 16K / 32K / 64K / 128K, average; `*` = reported by the model authors, not by NVIDIA) [P] — [NVIDIA/RULER README](https://github.com/NVIDIA/RULER):

| Model | Claimed | Effective | 4K | 8K | 16K | 32K | 64K | 128K | Avg |
|---|---|---|---|---|---|---|---|---|---|
| Jamba-1.5-large* | 256K | >128K | 96.7 | 96.6 | 96.4 | 96.0 | 95.4 | 95.1 | 96.0 |
| Gemini-1.5-pro | 1M | >128K | 96.7 | 95.8 | 96.0 | 95.9 | 95.9 | 94.4 | 95.8 |
| Qwen2.5-14B-Instruct-1M* | 1M | >128K | 97.5 | 97.1 | 94.6 | 94.9 | 94.9 | 92.2 | 95.7 |
| Qwen3-235B-A22B* | 128K | >128K | 97.7 | 97.2 | 96.4 | 95.1 | 93.3 | 90.6 | 95.0 |
| Qwen3-32B* | 128K | >128K | 98.4 | 96.0 | 96.2 | 94.4 | 91.8 | 85.6 | 93.7 |
| Qwen2.5-7B-Instruct-1M* | 1M | >128K | 96.8 | 95.3 | 93.0 | 91.1 | 90.4 | 84.4 | 91.8 |
| Qwen3-30B-A3B* | 128K | 64K | 96.5 | 97.0 | 95.3 | 92.4 | 89.1 | 79.2 | 91.6 |
| GPT-4-1106-preview | 128K | 64K | 96.6 | 96.3 | 95.2 | 93.2 | 87.0 | 81.2 | 91.6 |
| Llama3.1 (70B) | 128K | 64K | 96.5 | 95.8 | 95.4 | 94.8 | 88.4 | 66.6 | 89.6 |
| GLM4 (9B) | 1M | 64K | 94.7 | 92.8 | 92.1 | 89.9 | 86.7 | 83.1 | 89.9 |
| Llama3.1 (8B) | 128K | 32K | 95.5 | 93.8 | 91.6 | 87.4 | 84.7 | 77.0 | 88.3 |
| Mixtral-8x22B | 64K | 32K | 95.6 | 94.9 | 93.4 | 90.9 | 84.7 | 31.7 | 81.9 |

- The leaderboard has no evaluated column beyond 128K; the "1M" entries are claimed context lengths. [P] — [NVIDIA/RULER README](https://github.com/NVIDIA/RULER)
- A later paper extended RULER "to 1M using the same recipe"; "Bootstrap Your Own Context Length" (arXiv 2412.18860) reports RULER from 4K to 1M for its SelfLong models (e.g. `niah_single_1` at 1M: 76.0 for the 1B model, 60.0 for the 3B model) and mentions 2M and 4M models evaluated with a 64K-token interval, but that method involves training. [S] — [arXiv 2412.18860](https://arxiv.org/pdf/2412.18860)
- LaMPE (training-free positional scaling) only tests RULER from 8K to 128K and reports a dramatic YaRN drop at 64K extrapolation. [S] — [arXiv 2508.02308](https://arxiv.org/pdf/2508.02308)
- HELMET reports that on RULER Gemini Flash outperforms Gemini Pro (an implausible ranking), and that simple synthetic tasks such as NIAH do not correlate well with downstream tasks, while harder variants (e.g. RULER multi-value) correlate better. [S] — [HELMET, arXiv 2410.02694](https://arxiv.org/html/2410.02694v3)
- KV-compression papers that report RULER: RDKV (LongBench, RULER, InfiniteBench), PolyKV (LongBench, RULER; Llama-3.1-8B, Qwen3-8B), AnchorKV (RULER-32K, RULER-64K, LongBench, matched byte budgets, TurboQuant baseline), KV² (RULER 4K/16K plus 200K InfiniteBench), KVTC (LongBench, RULER), FAS-KV (RULER plus LongBench v2). [S] — [RDKV 2605.08317](https://arxiv.org/pdf/2605.08317), [PolyKV 2606.15157](https://arxiv.org/html/2606.15157v1), [AnchorKV 2608.02901](https://arxiv.org/pdf/2608.02901), [KV² 2610.03198](https://arxiv.org/pdf/2610.03198), [KVTC 2511.01815](https://arxiv.org/pdf/2511.01815v2), [FAS-KV 2611.40486](https://arxiv.org/pdf/2611.40486)

### Inferences
- **Scoring artifacts to guard against.** Because the metric is substring containment, (a) a model that dumps many candidate numbers/UUIDs scores full marks; (b) a thinking model whose reasoning text mentions the value gets credit even if the final answer is wrong; (c) a short number reference can match inside a longer number. The harness should strip reasoning blocks, cap `max_tokens`, and additionally record a strict score (exact set match after normalisation) alongside the official one.
- **Lexical-shortcut weakness.** In all 8 NIAH variants the query repeats the needle key verbatim, so an eviction policy that scores tokens by similarity to the query (or any attention-based retention) is rewarded. A bounded cache can score near-perfectly on RULER retrieval and still fail when the cue is semantic; NoLiMa (section 4) is the control. `vt`, `cwe` and `fwe` are the RULER tasks most sensitive to lossy caches because every part of the context matters.
- **`niah_multikey_2/3` are the hardest retrieval cases for compression**: the haystack is all distractor needles, so there is no "unimportant" text to drop.
- **Cost at long lengths (own arithmetic).** Full RULER at one length is 13 × 500 × L tokens. At L = 1M that is 6.5B prompt tokens; at the 2,300 tok/s prompt speed ds4 reports for Qwen4-35B-A3B Q4 on a DGX Spark ([ds4 README](https://github.com/antirez/ds4)) that is about 33 days of pure prefill, assuming prefill speed does not degrade with length (it will for a full cache). With 50 samples per task: 1M ≈ 3.3 days, 4M ≈ 13 days. With 20 samples per task at 4M: ≈ 5.2 days. Larger models (DeepSeek V4 Flash, GLM 5.x) will be slower; no prompt-speed figure for them on Spark was found.
- **Prefix reuse does not help stock RULER** because the needle sits at a random depth, so each sample has a different prefix. To make 1M–4M affordable, use a *shared-haystack, many-queries* design: build one long context containing many independent needles/chains, prefill once, snapshot the KV state, and ask N questions each from the snapshot (this is also the SCBench "multi-request" mode, section 7). Samples then cluster by haystack and the statistics must account for it (section 10).
- The `openai` framework can probably be pointed at ds4 through the OpenAI SDK's `OPENAI_BASE_URL` environment variable, but this was not verified in `pred/call_api.py`; a thin custom client that reads the generated JSONL and calls `/v1/chat/completions` is the low-risk route. The tokenizer for length generation must be the target model's own.
- Published RULER rows marked `*` are self-reported and run with different prompts/templates; treat them as order-of-magnitude references, and always run the same model with full KV at the same lengths as the real baseline.

### Gaps
- No published RULER scores at 512K, 2M or 4M for open models or training-free methods were found; the only >128K numbers found are SelfLong up to 1M [S]. Any multi-million-token RULER comparison will have to be self-generated.
- Not verified in this session (paper text unreachable): the paper's weighted-average (wAvg inc/dec) definitions, the exact answer-prefix prompt, and its stated limitations. The "RULER++" name attached to arXiv 2602.20459 in one search summary conflicts with that paper's listed title ("PreScience") and is not trusted.
- Contents and differences of the `rulerv2-ns` branch were not inspected.

## 2. LongBench v2 (Bai et al., ACL 2025, arXiv 2412.15204)

### Takeaway
LongBench v2 is a 503-question, four-option multiple-choice set with realistic documents including a code-repository category; it runs offline against any OpenAI-compatible server out of the box. Its small size and 25% chance floor make it too noisy to detect 2–3 point differences on its own.

### Cited Findings
- 503 multiple-choice questions; context length 8K to 2M words, majority under 128K; items carry short/medium/long and easy/hard labels. [P] — [THUDM/LongBench](https://github.com/THUDM/LongBench)
- Six task categories: single-document QA, multi-document QA, long in-context learning, long-dialogue history understanding, code repository understanding, long structured data understanding. [P] — [THUDM/LongBench](https://github.com/THUDM/LongBench)
- Human experts score 53.7% under a 15-minute limit; best direct-answer model 50.1%; o1-preview 57.7%. [P] — [THUDM/LongBench](https://github.com/THUDM/LongBench)
- Running: serve with an OpenAI-compatible server (vLLM in the example), set `URL` and `API_KEY` in `pred.py`, run `python pred.py --model <name>` with optional `--cot`, `--no_context`, `--rag N`, then `python result.py`; model path and max length go in `config/`. [P] — [THUDM/LongBench](https://github.com/THUDM/LongBench)
- Licence: MIT (repository). Live leaderboard at longbench2.github.io. [P] — [THUDM/LongBench](https://github.com/THUDM/LongBench)
- AsymKV (Cui and Xu, NeurIPS 2025) ran LongBench v2 with Llama-3.1-8B-Instruct at `cache_size=8192` and reports matching full context on short inputs and outperforming baselines on longer ones; partially extracted cells show AsymKV 28.85 vs 25.00 for H2O and CaM in one column and 30.02 vs 28.23 for H2O in another (column labels not recovered). On LongBench v1 with Llama-3.1-8B: AsymKV 43.95 vs H2O 38.89. [S] — [arXiv 2506.05410](https://arxiv.org/html/2506.05410v2)
- FAS-KV on LongBench v2 with Qwen3-8B: 32.41% at 70% eviction vs 33.40% for the full cache. [S] — [arXiv 2611.40486](https://arxiv.org/pdf/2611.40486)
- PolyKV on LongBench (v1) at a 512-token average budget recovers 54.5% and 25.7% of the gap to FullKV on Llama-3.1-8B and Qwen3-8B. [S] — [arXiv 2606.15157](https://arxiv.org/html/2606.15157v1)
- KVSlimmer (follow-up to AsymKV) reports +0.92 LongBench average with 29% less memory and 28% less latency on Llama-3.1-8B-Instruct. [S] — [arXiv 2603.00907](https://arxiv.org/pdf/2603.00907v2)

### Inferences
- 8B-class models sit at 28–33% on LongBench v2, only a few points above the 25% chance floor, so a compressed cache that destroys information can lose only ~5 points; small gaps there say little. With the stronger target models (expected well above chance) the benchmark has more dynamic range.
- With n = 503 and accuracy near 50%, the standard error of a single score is about 2.2 points (95% CI ≈ ±4.4); a 2–3 point change is not detectable unpaired. Use paired per-question comparison against the full-KV run and always run `--no_context` to quantify how many questions the model answers from memory.
- The "long" bucket (up to 2M words) is the only publicly maintained natural-text set that reaches the multi-million-token regime; it is a small subset, so report it separately with a wide interval.
- Multiple-choice extraction is a scoring pitfall: thinking models may emit several letters; fix a strict answer regex and count unparseable outputs as wrong, logging the rate.

### Gaps
- The per-model results table is an image in the README and was not extracted; the exact word-count boundaries of short/medium/long and the truncation policy in `pred.py` (how over-length inputs are cut) were not verified here.
- Full AsymKV LongBench v2 table (per-bucket numbers) not verified; check Table 2 of the paper.

## 3. InfiniteBench, BABILong, HELMET, NoCha, Loong, Michelangelo, Oolong, LongCodeBench

### Takeaway
BABILong is the only maintained benchmark with ready-made splits up to 10M tokens and is the natural multi-million-token reasoning test; LongCodeBench is the closest public match to the coding workload up to 1M. HELMET is the best argument that synthetic scores alone are insufficient, but it stops at 128K.

### Cited Findings
- **BABILong**: bAbI facts hidden inside PG19 book text; 20 reasoning tasks; pre-built evaluation sets with 100 and 1,000 samples per task per length at 0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512K, 1M and 10M tokens; HF datasets `RMT-team/babilong` and `RMT-team/babilong-1k-samples`; leaderboard and per-model predictions (`RMT-team/babilong_evals`) are public; headline results average QA1–QA5; the README says GPT-4 degrades beyond ~10% of its input capacity and that RAG does not help. NeurIPS 2024 Datasets and Benchmarks. [P] — [booydar/babilong README](https://github.com/booydar/babilong)
- **InfiniteBench (∞Bench)**: 12 tasks, mix of real and synthetic, contexts of 100K+ tokens (average ~200K per a later paper); e.g. Math.Find has 350 examples at 87.9K average input tokens. Licence MIT. [P] — [OpenBMB/InfiniteBench](https://github.com/OpenBMB/InfiniteBench); average length [S] — [HELMET, arXiv 2410.02694](https://arxiv.org/html/2410.02694v3)
- **HELMET**: seven application-centric categories, inputs 8K–128K; finds NIAH-style synthetic tasks correlate poorly with summarisation and cited generation; excludes coding tasks; repo has vLLM support and a correlation-analysis notebook, and lists ">128k input length" as not yet supported; the same repo hosts LongProc (long procedural generation). [S]/[P] — [arXiv 2410.02694](https://arxiv.org/html/2410.02694v3), [princeton-nlp/HELMET README](https://github.com/princeton-nlp/HELMET)
- **LongCodeBench** (COLM 2025): 1,043 instances from 108 repositories; LongCodeQA (comprehension from real GitHub issue discussions) and LongSWE-Bench (patch generation); evaluated at 32K, 64K, 128K, 256K, 512K and 1M; Claude 3.5 Sonnet on LongSWE-Bench drops from 29% to 3% between 32K and 256K; Qwen2.5 drops from 70.2% to 40%; dataset public on Hugging Face. [S] — [arXiv 2505.07897](https://arxiv.org/html/2505.07897v3)
- **LoCoBench** exists as a further long-context code benchmark (not examined). [S] — [arXiv 2509.09614](https://arxiv.org/html/2509.09614v1)
- **Oolong** (Bertsch et al., Nov 2025): aggregation over long context; OOLONG-synth built from in-context-learning classification datasets (controllable difficulty), OOLONG-real from Dungeons & Dragons show transcripts; GPT-5, Claude Sonnet 4 and Gemini 2.5 Pro all below 50% on both splits at 128K. [S] — [arXiv 2511.02817](https://arxiv.org/pdf/2511.02817)
- **Loong**: extended multi-document QA where every document is needed (Spotlight Locating, Comparison, Clustering, Chain of Reasoning); RAG performs poorly; code and data on GitHub under Alibaba DAMO-ConvAI. [S] — [arXiv 2406.17419](https://arxiv.org/html/2406.17419v2)
- **Michelangelo** (Google DeepMind): synthetic Latent Structure Queries, extendable to arbitrary lengths, designed to be leak-resistant and auto-scorable. [S] — [arXiv 2409.12640](https://arxiv.org/pdf/2409.12640)
- **NoCha**: built from novels read by annotators (natural, book-length). [S] — [LongBioBench comparison table, arXiv 2506.02921](https://arxiv.org/html/2506.02921v2)

### Inferences
- Aggregation-type tasks (Oolong, RULER cwe/fwe, Loong clustering) are the adversarial case for a fixed-memory cache: the answer depends on a count over the whole context, which any lossy summary state must preserve explicitly. They belong in the suite precisely because retrieval benchmarks do not expose that failure.
- BABILong at 1M with 100 samples × 5 tasks is 500M prompt tokens (≈ 2.5 days at 2,300 tok/s); at 10M it is 5B tokens and needs subsampling (e.g. 20 samples × 5 tasks = 1B tokens). Own arithmetic.
- BABILong's background text (PG19) and bAbI facts are lexically very different, so "surprising sentence" heuristics can find the facts; it complements rather than replaces NoLiMa-style tests.
- LongCodeQA is multiple choice and therefore cheap to score offline; LongSWE-Bench needs repository test execution in containers.

### Gaps
- Licences for BABILong, HELMET, LongCodeBench, Loong and Oolong data were not read. Michelangelo: no public dataset release was found in this session. NoCha: the leaderboard, claim-pair count and data-access policy were not retrieved (my recollection that most NoCha data is withheld to prevent leakage is unverified).
- No published results of any of these benchmarks at 2M–4M on open models were found, apart from BABILong's own leaderboard (not extracted).

## 4. NoLiMa (needles without lexical overlap)

### Takeaway
NoLiMa is the essential control against lexical-matching shortcuts: the question and the needle share almost no words, and most models lose more than half their short-context score by 32K. Its licence restricts use to noncommercial research.

### Cited Findings
- NIAH extension in which questions and needles have minimal lexical overlap, so the model must infer a latent association; ICML 2025 (PMLR 267). [S] — [arXiv 2502.05167](https://arxiv.org/html/2502.05167v3), [PMLR](https://proceedings.mlr.press/v267/modarressi25a.html)
- At 32K, 11 models fall below 50% of their short-context baseline; GPT-4o goes from 99.3% to 69.7%. (arXiv v2 counts 12 models, ICML abstract 13.) [S] — [ICML page](https://icml.cc/virtual/2025/poster/46685)
- Repo definitions: "base score" is accuracy at 250/500/1K tokens; "effective length" is the longest context keeping at least 85% of the base score; results tables cover 1K–32K with 64K and 128K run on fewer placements (11 instead of 26). [P] — [adobe-research/NoLiMa README](https://github.com/adobe-research/NoLiMa)
- Licence: Adobe Research License, noncommercial research purposes only (academic research and teaching; explicitly excludes development of commercial products). [P] — [NoLiMa LICENSE](https://raw.githubusercontent.com/adobe-research/NoLiMa/main/LICENSE)

### Inferences
- Because published NoLiMa tops out at 128K, the method (not the data) should be reproduced at 256K–4M: write original needle/question pairs linked only by world knowledge, place them in a long haystack, and normalise to a short-context base score as NoLiMa does. Writing original items also avoids the licence restriction for a commercial team.
- Report the RULER-NIAH vs NoLiMa-style gap for every cache configuration; a large gap indicates the cache keeps tokens that look like the query rather than tokens that matter.

### Gaps
- Whether the licence permits internal evaluation by a company is a legal question not answered here.

## 5. Conversation memory: LoCoMo, LongMemEval and 2026 work

### Takeaway
LongMemEval-S (500 questions, ~115K tokens each) is usable as a long-context test with a cleaned release; LoCoMo is small and has documented answer-key and judge problems. Both rely on an LLM judge, which breaks the fully-offline requirement unless a local judge is validated.

### Cited Findings
- LongMemEval: three files with 500 instances each — `longmemeval_s_cleaned.json` (~115K tokens, ~40 sessions per question, measured with Llama 3), `longmemeval_m_cleaned.json` (~500 sessions per question), `longmemeval_oracle.json` (evidence sessions only). Question types: single-session user/assistant/preference, multi-session, temporal reasoning, knowledge update, plus 30 abstention items (`_abs`). Scoring uses `src/evaluation/evaluate_qa.py` with `gpt-4o` as judge (needs an OpenAI key). A September 2025 "cleaned" release removed interfering history sessions. Repo licence MIT. [P] — [xiaowu0162/LongMemEval](https://github.com/xiaowu0162/LongMemEval)
- LoCoMo has 10 conversations; an audit by Penfield Labs (a memory-system vendor proposing its own benchmark) reports 99 score-corrupting errors in 1,540 questions (6.4%) and that the gpt-4o-mini judge accepted 62.81% of intentionally wrong but topically adjacent answers. [S] — [Penfield Labs audit](https://penfieldlabs.substack.com/p/we-audited-locomo-64-of-the-answer)
- LazyMem (arXiv 2607.22690) finds the opposite judge bias on LoCoMo — 293 of 294 flipped labels were false negatives — and judge–human agreement of 92.20% on LoCoMo vs 97.38% on LongMemEval (samples of 314 and 100 questions). [S] — [arXiv 2607.22690](https://arxiv.org/pdf/2607.22690); contradicts the judge-leniency claim in [Penfield Labs](https://penfieldlabs.substack.com/p/we-audited-locomo-64-of-the-answer)
- Criticism of LongMemEval-S: at 115K tokens it is a context-window test more than a memory test. [S] — [Penfield Labs](https://penfieldlabs.substack.com/p/we-audited-locomo-64-of-the-answer)
- Eywa (arXiv 2605.30771) recommends reading results per protocol and not averaging across memory benchmarks, because published rows differ in answer model, judge prompt, judge version and retrieval budget; it mentions a benchmark called BEAM as a stress test. [S] — [arXiv 2605.30771](https://arxiv.org/pdf/2605.30771)
- EvalMem (arXiv 2609.22231) is an operation-level diagnostic framework for long-term memory systems. [S] — [arXiv 2609.22231](https://arxiv.org/pdf/2609.22231)

### Inferences
- The "context-window test" criticism is an advantage here: LongMemEval-S directly measures whether a bounded cache retains facts across ~40 sessions, and `oracle` gives the per-question upper bound. LongMemEval-M (~500 sessions) is in the multi-million-token range and is where a fixed-memory cache can show a benefit over truncation.
- For offline runs, replace the gpt-4o judge with a local judge model, but first measure its agreement with gpt-4o labels on a fixed calibration set and keep the judge frozen for the whole study; also report exact-match on the items where it is well defined.
- LoCoMo should be at most a secondary signal: 10 conversations means the effective sample size is closer to 10 clusters than to 1,540 questions.

### Gaps
- `snap-research/locomo` README could not be fetched (404 on the default branch path tried); LoCoMo's licence, token length and question categories are not verified here.
- No settled 2026 successor benchmark was found; BEAM and the Penfield proposal are not independently established.
- LongMemEval dataset licence (as distinct from the repo's MIT) not stated on the page.

## 6. Coding-agent long-horizon benchmarks and trace replay

### Takeaway
Standard agentic coding benchmarks barely exercise long context (SWE-bench Verified trajectories are mostly under 20K tokens), so they will not discriminate between cache designs. The relevant evidence must come from benchmarks built to grow context (LOCA-bench, StaminaBench, SlopCodeBench, LongCodeBench) and from replaying the team's own long agent traces.

### Cited Findings
- "The Limits of Long-Context Reasoning in Automated Bug Fixing" (SWE-bench Verified): agentic trajectories tend to be under 20K tokens; in single-shot patch generation at 64K–128K performance falls sharply, with one model at a 7% resolve rate at 64K. [S] — [arXiv 2602.16069](https://arxiv.org/html/2602.16069v1)
- LOCA-bench (Feb 2026) benchmarks agents under growing context ("context rot"); performance generally degrades as environment state grows, and context-management techniques substantially recover success rate. [S] — [arXiv 2602.07962](https://arxiv.org/html/2602.07962)
- SlopCodeBench (Mar 2026): iterative long-horizon coding; no agent solves any problem end-to-end across 11 models; best checkpoint solve rate 17.2%; code quality erodes over the trajectory. [S] — [arXiv 2603.24755](https://arxiv.org/html/2603.24755)
- StaminaBench (Jun 2026): counts how many consecutive change requests a coding agent handles before failing. [S] — [arXiv 2606.19613](https://arxiv.org/html/2606.19613)
- Terminal-Bench 2.0: 89 curated terminal tasks run in Docker through the Harbor harness, which supports Claude Code, Codex CLI, OpenHands and Terminus 2; frontier agents resolve under 65%, small models around 15%. [S] — [arXiv 2601.11868](https://arxiv.org/html/2601.11868v1), [tbench.ai announcement](https://www.tbench.ai/news/announcement-2-0)
- SCBench finding relevant to agents: methods with sub-O(n) KV memory during decoding "perform well only in the first request" and degrade in multi-turn use, while O(n)-memory methods improve as requests accumulate. [S] — [SCBench, arXiv 2412.10319](https://arxiv.org/html/2412.10319v2)
- ds4 facilities useful for replay: endpoints `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/messages` (Anthropic style) and `/v1/models`; a disk KV cache (`--kv-disk-dir`, `--kv-disk-space-mb`) that persists prefixes across slot reuse and restarts; `--trace <file>` records prompt rendering and cache decisions; `--batched-session N` preallocates independent KV states. [P] — [ds4 docs/SERVER.md](https://raw.githubusercontent.com/antirez/ds4/main/docs/SERVER.md)

### Inferences
- **Trace replay design (proposal).** Record real agent sessions as the ordered list of requests (messages, tool calls, tool results). Replay in two modes:
  1. *Teacher-forced*: feed the recorded history verbatim and, at each assistant turn, score the compressed-cache model against the full-KV model on the same prefix — next-token NLL of the recorded assistant message, exact match of tool name and arguments, and KL of the first-token distribution. Deterministic, cheap, no sandbox; measures fidelity, not task success.
  2. *Probe questions*: at checkpoints (e.g. every 100K tokens) branch from the saved state and ask factual questions whose answers lie early in the trajectory (file paths read, error messages seen, decisions taken, the user's original constraints). This is the agent analogue of LongMemEval and directly measures what the bounded cache forgot.
  Free-running replay (letting the model act) is the only mode that measures task success, but it diverges from the trace and needs the sandbox; reserve it for a final confirmation on Terminal-Bench-style tasks.
- To force long trajectories on benchmarks whose natural length is short, chain tasks in one session without resetting context (StaminaBench style) and disable the agent's own compaction, so that the cache under test is the only context-management mechanism.
- Multi-turn evaluation is mandatory: the SCBench result implies a single-question benchmark will overstate a bounded cache's quality relative to an agent workload.
- Using the `/v1/messages` endpoint allows replaying Claude Code-format traces without conversion.

### Gaps
- No source was found that measures SWE-bench Pro or SWE-Lancer performance as a function of trajectory token count, and no public benchmark of replayed agent traces for KV-cache evaluation was found; the search for these returned nothing. SWE-Lancer's offline runnability was not researched.
- A Medium post citing production trajectories of 76K–617K tokens was seen but its methodology is unverified and it is not used.
- Chroma's "Context Rot" report was not retrieved in this session.

## 7. "Benchmarking KV-Cache Optimizations across Task Quality and System Performance for Long-Context Serving" (arXiv 2607.05399) and related KV benchmarks

### Takeaway
The paper's central message is that compression ratio alone is a poor predictor of end-to-end performance, so quality and system metrics must be measured jointly per workload. Only the abstract-level content could be verified.

### Cited Findings
- Authors Nikita Agrawal and Ruben Mayer (University of Bayreuth); formatted as a PVLDB experiment/analysis/benchmark paper; artifacts on GitHub under `nikagrwal`. [S] — [arXiv 2607.05399](https://arxiv.org/abs/2607.05399)
- Measures task quality, mean output throughput, mean time-to-first-token and *realized* compression ratio, each broken out by context-length bucket; quality from six LongBench datasets in four task categories (including multi-document and single-document QA). [S] — [arXiv 2607.05399](https://arxiv.org/abs/2607.05399)
- Findings: compression ratio alone is a poor predictor of end-to-end performance; SnapKV gives the strongest long-context throughput; CaM gives large gains on selected QA workloads but is strongly workload-sensitive; recommendation is workload-specific method selection. [S] — [arXiv 2607.05399](https://arxiv.org/abs/2607.05399)
- SCBench (Microsoft, ICLR 2025): evaluates 8 long-context LLMs and 13 methods across the KV-cache lifecycle in two shared-context modes (multi-turn within a session, multi-request across sessions); argues earlier benchmarks are single-request while real applications reuse the cache; sub-O(n) memory is "almost infeasible in multi-turn decoding"; dynamic sparsity beats static patterns; flags attention distribution shift in long generation. [S] — [arXiv 2412.10319](https://arxiv.org/html/2412.10319v2), [ICLR slides](https://iclr.cc/media/iclr-2025/Slides/28803_LGFBcpb.pdf)
- Earlier related benchmarks: "KV Cache Compression, But What Must We Give in Return?" (arXiv 2407.01527) and KV Pareto (arXiv 2512.01953, quantization and chunked-prefill trade-offs). [S] — [arXiv 2407.01527](https://arxiv.org/pdf/2407.01527), [arXiv 2512.01953](https://arxiv.org/pdf/2512.01953)

### Inferences
- Report *realized* memory (measured resident bytes of the cache) rather than the nominal budget, and plot quality against it per length bucket; a fixed-memory cache makes the x-axis the context length at constant bytes, which is the reverse of most published plots (fixed length, varying ratio).
- Adopt SCBench's multi-turn and multi-request modes as first-class protocol modes; they are the closest published analogue of an agent session.

### Gaps
- Could not read the full text (arxiv.org and epub.uni-bayreuth.de both unreachable): methods list, models, hardware, serving engine, bucket boundaries, sample counts and numeric results are unverified. The University of Bayreuth mirror is https://epub.uni-bayreuth.de/9365/1/main.pdf.
- The existence and content of this 2026 paper are known only through search summaries.

## 8. Low-cost proxy metrics for the inner loop

### Takeaway
Published evidence says proxies (perplexity, reconstruction error) track downstream quality in general but not monotonically, so they are suitable for rejecting bad configurations quickly and not for choosing between close ones. No paper was found that quantifies proxy-to-task correlation at 1M+ tokens.

### Cited Findings
- AlignPred: lower reconstruction error is generally associated with higher downstream quality, but local fluctuations make the relation imperfectly monotonic; it uses reconstruction error as a control variable and downstream evaluation to set the acceptable range per workload. [S] — [arXiv 2610.17970](https://arxiv.org/pdf/2610.17970)
- KV-CoRE reports that its compressibility metric correlates with perplexity. [S] — [arXiv 2602.05929](https://arxiv.org/pdf/2602.05929)
- OBCache and CurDKV argue that attention-weight heuristics do not capture the effect of removing a token on the attention *output*, which is what propagates to hidden states and predictions. [S] — [OBCache, arXiv 2510.07651](https://arxiv.org/html/2510.07651v1), [CurDKV, arXiv 2509.15038](https://arxiv.org/pdf/2509.15038v1)
- One study notes that long-context *generation* tasks are particularly sensitive to compression and that effects on core capabilities are understudied. [S] — [arXiv 2502.01941](https://arxiv.org/html/2502.01941v2)
- HELMET: synthetic retrieval scores correlate poorly with summarisation/cited-generation scores (a proxy-validity warning one level up). [S] — [arXiv 2410.02694](https://arxiv.org/html/2410.02694v3)
- ds4 has a perplexity mode in which prefix plus scored tokens must fit within `--ctx`. [P] — [ds4 README](https://github.com/antirez/ds4)

### Inferences
- Recommended proxy ladder, cheapest first, each computed against the full-KV model on identical inputs: (1) per-layer relative error of the attention output; (2) KL divergence and top-1 agreement of next-token distributions at sampled positions; (3) NLL delta on held-out long text; (4) NLL delta on *answer spans* of teacher-forced QA/agent traces.
- Average NLL on natural text is dominated by locally predictable tokens and is insensitive to loss of distant information. Measure NLL only on tokens that require long-range context (repeated identifiers, answers to earlier-stated facts, the second occurrence of a copied span), or the proxy will approve caches that fail retrieval.
- Full-KV references are only obtainable up to the length that fits in 128 GB; beyond that there is no ground-truth distribution, so proxies must be calibrated in the range where both fit (e.g. up to 128K–512K depending on model) and task benchmarks carry the evidence above it.
- Validate the proxies on this project's own data: compute Spearman correlation between each proxy and task scores across the first batch of configurations before trusting the proxy for pruning.

### Gaps
- No published quantitative correlation (e.g. Spearman) between perplexity/KL/reconstruction error and RULER or LongBench scores for KV compression was found; nothing found on logit-lens as a KV-compression proxy.
- Whether ds4's `/v1/completions` returns logprobs (needed for KL/NLL through the API rather than the native tool) was not verified.

## 9. Statistics, sample sizes, stopping rules

### Takeaway
Paired comparison against the full-KV run on identical items is what makes 2–3 point differences detectable at affordable sample counts; unpaired, thousands of items per arm are needed. Clustered items (many questions per haystack or conversation) need cluster-robust errors.

### Cited Findings
- "Adding Error Bars to Evals" (Evan Miller, Anthropic, arXiv 2411.00640): treat questions as a sample from a super-population; report standard errors (CLT, Bernoulli form for binary scores) beside each score; with grouped questions the naive standard error is too small — cluster-robust errors were up to about 3× larger in the paper's example; compare models with paired differences, whose precision improves with the correlation of per-question scores; report mean difference, standard error, confidence interval and correlation; use power analysis to plan question counts. [S] — [arXiv 2411.00640](https://arxiv.org/html/2411.00640v1), [Anthropic post](https://www.anthropic.com/research/statistical-approach-to-model-evals)
- The `errorbars` PyPI package implements CLT intervals, cluster-robust standard errors, intraclass correlation, paired comparisons and exact McNemar tests. [S] — [PyPI errorbars](https://pypi.org/project/errorbars/)
- LoCoMo's 10 conversations are an example where question-level percentages overstate certainty. [S] — [search summary of memory-benchmark critiques](https://dev.to/valesys/critical-flaws-in-long-term-memory-benchmarks-addressing-unreliable-and-uninterpretable-results-1o05)

### Inferences
- **Sample sizes (own calculation, two-sided α = 0.05, power 0.8, binary score near p = 0.7).** Unpaired: n ≈ 7.84 × 2p(1−p) / δ² per arm → about 3,660 items for δ = 3 points and 8,230 for δ = 2 points. Paired with per-item correlation ρ between full-KV and compressed runs, multiply by (1−ρ): ρ = 0.8 → ~730 (3 pt) / ~1,650 (2 pt); ρ = 0.9 → ~370 (3 pt) / ~820 (2 pt). So a few hundred to ~1,000 paired items per length bucket is the realistic target; LongBench v2 alone (503) is borderline for 3 points and insufficient for 2.
- At 1M–4M tokens such counts are unaffordable with independent contexts (section 1 arithmetic); use the shared-haystack many-queries design and compute intervals with a cluster bootstrap over haystacks (resample haystacks, not questions). Aim for at least ~20–30 distinct haystacks per length so the cluster bootstrap is meaningful.
- Use greedy decoding (temperature 0) and fixed seeds so that the full-vs-compressed difference is not inflated by sampling noise; if the engine is not bit-deterministic (batched-session mode changes floating-point reduction order per the ds4 server guide), measure run-to-run noise with repeated full-KV runs and include it.
- For binary paired outcomes use McNemar's exact test or a paired bootstrap on the difference; report the difference with a 95% interval, never two separate scores with overlapping bars.
- **Pre-registration.** Before running: fix the task list, lengths, sample counts, primary metric (e.g. mean paired difference vs full KV averaged over a named task set), the non-inferiority margin (e.g. −2 points) and the stopping rule (fixed n; if sequential looks are needed, use an alpha-spending correction rather than stopping at the first significant look).
- **Dev/test separation.** RULER-style generators take a seed: reserve a seed range for tuning and a disjoint, never-inspected range for the final report; for fixed datasets (LongBench v2, LongMemEval) split once by hash of item ID. Tuning cache hyper-parameters on the reported items is the main overfitting risk given how many knobs a bounded cache has. Correct for multiple comparisons when many configurations are compared on the test split.

### Gaps
- The exact power formula in the Miller paper was not read; the numbers above are a standard normal-approximation calculation, not quoted from a source.
- No published guidance specific to sample sizes for long-context benchmarks at 1M+ was found.

## 10. System metrics to log

### Takeaway
Log quality and system metrics in the same run and bucket them by context length; for a fixed-memory cache the key curves are resident memory and per-token cost versus tokens ingested, which should stay flat where a full cache grows.

### Cited Findings
- The Bayreuth benchmark's metric set: task quality, mean output throughput, mean time-to-first-token, realized compression ratio, per context-length bucket. [S] — [arXiv 2607.05399](https://arxiv.org/abs/2607.05399)
- ds4 reference speeds for Qwen4-35B-A3B Q4 (prompt / generation tok/s): DGX Spark 2,300 / 35.7 (40.5 with `--mtp`); M5 Max 1,832 / 69.2 (79.3 with `--mtp`); a DeepSeek V4 Flash Q2 sweep is in `docs/PERFORMANCE.md`. [P] — [ds4 README](https://github.com/antirez/ds4)
- ds4 server: `--ctx` sets context size; `--kv-disk-dir` / `--kv-disk-space-mb` bound the disk cache; tuning flags `--kv-cache-min-tokens`, `--kv-cache-cold-max-tokens`, `--kv-cache-continued-interval-tokens`, `--kv-cache-boundary-trim-tokens`, `--kv-cache-boundary-align-tokens`; cache files contain prompt text and model state and must be treated as sensitive; `--trace` logs cache decisions; with `--batched-session`, per-session caches run to several GiB at the default chunk. [P] — [ds4 docs/SERVER.md](https://raw.githubusercontent.com/antirez/ds4/main/docs/SERVER.md)
- ds4 licence MIT; supported models include DeepSeek V4 Flash / V4.1 Flash / V4 PRO, GLM 5.2 / 5.3 / 5.3 Flash, Qwen3.8 Flash Next and Qwen4-35B-A3B; DGX Spark is the main CUDA target. [P] — [ds4 README](https://github.com/antirez/ds4)

### Inferences
- Minimum log schema per request: context tokens before the request, new prompt tokens, output tokens, prefill wall time and tok/s, time-to-first-token, decode tok/s, peak and steady resident memory (process RSS plus GPU/unified memory on Spark), bytes held by the cache state, bytes written to and read from disk, cache hit/miss and restored-prefix length, compaction/eviction events and their wall time.
- Derived curves: (a) prefill tok/s vs position in context (reveals per-token overhead growth); (b) decode tok/s vs context length; (c) resident memory vs tokens ingested (flatness is the product claim); (d) amortised compression cost per ingested token; (e) snapshot save/restore time and size vs context length; (f) quality vs realized bytes.
- On a 128 GB unified-memory machine, log system-wide available memory and swap activity as well, because page-cache pressure from disk KV files can slow decode without changing process RSS.
- Record thermal/power state and run each speed measurement at least three times; report medians.

### Gaps
- The ds4 server guide's response fields (whether it returns `usage`, timings or logprobs) were not verified; whether ds4 exposes a maximum `--ctx` or any existing bounded-cache mode was not determined.
- No published speed numbers for DeepSeek V4 Flash or GLM 5.x on DGX Spark were extracted.

## 11. Suggested harness composition (synthesis)

### Takeaway
A three-tier suite — proxies, generated synthetic tasks at 128K–4M, and a small realistic set including agent-trace replay — covers the failure modes identified above while staying offline and affordable on one Spark.

### Cited Findings
- Offline-runnable, permissively licensed components verified here: RULER (Apache-2.0), LongBench v2 (MIT), InfiniteBench (MIT), LongMemEval repo (MIT, judge is gpt-4o by default), BABILong (pre-built up to 10M; licence not checked). — [RULER](https://github.com/NVIDIA/RULER), [LongBench](https://github.com/THUDM/LongBench), [InfiniteBench](https://github.com/OpenBMB/InfiniteBench), [LongMemEval](https://github.com/xiaowu0162/LongMemEval), [BABILong](https://github.com/booydar/babilong)
- NoLiMa is noncommercial-research only. — [NoLiMa LICENSE](https://raw.githubusercontent.com/adobe-research/NoLiMa/main/LICENSE)

### Inferences
- Tier 0 (minutes): proxy ladder of section 8 on fixed held-out long texts and recorded agent traces.
- Tier 1 (hours to days): RULER subset emphasising `niah_multikey_2/3`, `vt`, `cwe`, `fwe` at 128K / 512K / 1M / 2M / 4M using the shared-haystack design; a self-written NoLiMa-style non-lexical needle set at the same lengths; BABILong QA1–QA5 at 128K / 1M / (subsampled) 10M.
- Tier 2 (days): LongBench v2 (all, plus code-repository and long buckets reported separately), LongCodeQA up to 1M, LongMemEval-S and -M with a frozen local judge, agent-trace replay with probe questions, and a final free-running check on a small Terminal-Bench subset.
- Every tier runs the same items on full KV wherever full KV fits, plus two cheap baselines that a bounded cache must beat: truncation to the same memory budget (keep head + tail) and summarise-and-compact at the same budget.

### Gaps
- None of the target models (DeepSeek V4 Flash, GLM 5.x, Qwen4-35B-A3B) has published scores on any benchmark above that were found in this session; all baselines must be self-measured.
