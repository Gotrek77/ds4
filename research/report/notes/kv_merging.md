# Training-free KV cache MERGING methods (state as of 2026-12-14)

> **Verification status — read first.** In this session `arxiv.org` and `proceedings.mlr.press` were unreachable
> (DNS blocked by the session network policy) and I stopped trying further hosts as the environment instructs.
> No paper PDF/HTML, no GitHub README and no LICENSE file was opened directly. Everything under
> "Cited Findings" comes from **web-search result summaries** of the linked pages (primary pages were indexed, but I
> read only the search engine's extract). Exact formulas that the search extracts did not contain are listed under
> "Inferences" as **[RECALL, UNVERIFIED]** (my recollection of the papers, training cutoff mid-2026) and must be
> checked against the primary PDF before being used in the R&D plan or in any prior-art statement.
> Papers dated after ~June 2026 (SeKV, SelKV, ResKV, GraceKV, ECM, GRKV camera-ready) are known to me only through
> search extracts.
> The "Semantic Gravity Fields" paper (arXiv 2612.17084, "Fixed Memory, Long Context") appeared in search results;
> per the brief it is NOT used as a source to build on. Two statements below that only it supports are flagged as such.

## Q1. What exactly does each method do? (algorithms, formulas, models, numbers, repos)

### Takeaway
The merging literature evolved in four steps: (a) CaM/D2O/KVMerger/WeightedKV (2024-early 2025) fold evicted tokens into retained ones by convex combination, with no correction of the attention normaliser; (b) KeepKV (Apr 2025) and AsymKV (Jun 2025) add a per-entry multiplicity (votes / cardinality) so a merged entry counts as several tokens in the softmax; (c) KVSlimmer (Mar 2026) gives AsymKV a closed-form, backprop-free key merge; (d) GRKV / ECM / Attention-Matching (2026) recast merging as least-squares regression of the full-cache attention output. Exact equations could mostly NOT be verified from primary sources in this session.

### Cited Findings

**CaM — Cache Merging (trained-free, values merged)**
- "CaM: Cache Merging for Memory-efficient LLMs Inference", Yuxin Zhang, Yuxuan Du, Gen Luo, Yunshan Zhong, Zhenyu Zhang, Shiwei Liu, Rongrong Ji; ICML 2024, PMLR 235:58840–58850; official PyTorch code github.com/zyxxmu/cam — [PMLR](https://proceedings.mlr.press/v235/zhang24n.html), [repo](https://github.com/zyxxmu/cam)
- Claim: eviction always perturbs the output and the perturbation grows with compression ratio; CaM merges to-be-evicted cache into the remaining entries, with a sampling strategy "governed by the prominence of attention scores within discarded locations"; tested on LLaMA, OPT, GPT-NeoX — [PMLR](https://proceedings.mlr.press/v235/zhang24n.html), [Semantic Scholar](https://www.semanticscholar.org/paper/CaM:-Cache-Merging-for-Memory-efficient-LLMs-Zhang-Du/3ebf3cf8f370c02393c965fcbbb77ef35545ceb8)
- KeepKV describes CaM as the first to propose merging the evicted **value** states into others — [KeepKV](https://arxiv.org/pdf/2504.09936)
- A survey describes CaM as "a Bernoulli-based masking process to merge value states"; because future attention is unknown CaM uses "even merging": the evicted token's value is distributed over a local window of m retained (subsequent) tokens; a merge budget of 32 is mentioned by a benchmark paper — [KV survey 2412.19442](https://arxiv.org/pdf/2412.19442), [benchmark 2607.05399](https://arxiv.org/pdf/2607.05399)
- CONFLICT: one search summary stated CaM "merges both value and key states using an EMA threshold and cosine-similarity weighting" — that description matches D2O, not CaM, and contradicts KeepKV's and the survey's description (values only, Bernoulli/attention-ratio sampling). Treat the EMA/cosine statement as a search-engine conflation — [search summary source](https://icml.cc/virtual/2024/poster/34310); contradicted by [KeepKV](https://arxiv.org/pdf/2504.09936)
- A third-party MLX re-implementation uses a Bernoulli gate plus cosine blend and is explicitly NOT the paper's formula — [veloxquant](https://veloxquant-mlx.netlify.app/docs/algorithms/cam/)

**D2O — Dynamic Discriminative Operations**
- Wan et al., arXiv 2406.13035 (v1 June 2024 titled "...Efficient Generative Inference", later "...Efficient Long-Context Inference"), ICLR 2025 conference paper — [arXiv](https://arxiv.org/abs/2406.13035), [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d862f7f5445255090de13b825b880d59-Abstract-Conference.html)
- Two levels, no fine-tuning. Layer level: per-layer budget from an "inverse variance softmax" over the attention-weight density metric. Token level: accumulative-attention eviction (H2O-style); an EMA threshold on the similarity between just-evicted and retained tokens decides whether an evicted token is recalled and merged (weighted merging) into its most similar retained token or dropped — [arXiv html v3](https://arxiv.org/html/2406.13035v3), [ICLR slides](https://iclr.cc/media/iclr-2025/Slides/30197.pdf)
- Cache size written as S = T + N + M; experiments on Llama-3-8B on A100-80G; authors claim >3x throughput — [arXiv html v2](https://arxiv.org/html/2406.13035v2)
- ResKV summarises D2O as merging the Key or Value of evicted tokens with retained tokens by cosine similarity — [ResKV](https://arxiv.org/html/2607.29591)

**KVMerger**
- "Model Tells You Where to Merge: Adaptive KV Cache Merging for LLMs on Long-Context Tasks", Zheng Wang, Boxiao Jin, Zhongzhi Yu, Minjia Zhang; arXiv 2407.08454, v1 11 Jul 2024, v2 21 Jul 2024; preprint (no venue found) — [arXiv](https://arxiv.org/abs/2407.08454)
- Observation: key states are highly similar at token level within one sequence; this "sparsity" is dataset-independent and persists at model level. Step 1 "merging set identification": cosine-similarity matrix; consecutive keys above a threshold are grouped (threshold 0.75 reported in one source; KeepKV reports using 0.8 for KVMerger). Step 2 "Gaussian kernel weighted merging": states closer to the pivotal state get larger weights; σ set to the mean of kernel weights in the set (ablation: σ=5 best at 50% budget on Llama2-7B-chat) — [arXiv html v2](https://arxiv.org/html/2407.08454v2), [review](https://www.themoonlight.io/en/review/model-tells-you-where-to-merge-adaptive-kv-cache-merging-for-llms-on-long-context-tasks), [KeepKV](https://arxiv.org/pdf/2504.09936)
- Evaluation: Llama2-7B-chat and Llama2-13B-chat, LongBench and ZeroSCROLLS, 50% and 35% budgets (ratios), beats H2O and CaM on nearly all datasets — [arXiv](https://arxiv.org/abs/2407.08454)

**WeightedKV**
- "WeightedKV: Attention Scores Weighted Key-Value Cache Merging for Large Language Models", Jian Yuan, Ziwei He, Haoli Bai, Jingwen Leng, Bo Jiang; arXiv 2503.01330 (v1 March 2025), accepted ICASSP 2025 — [arXiv](https://arxiv.org/abs/2503.01330v1), [IEEE](https://ieeexplore.ieee.org/document/10889583/)
- Keys of less important tokens are DISCARDED (not merged); their values are merged into neighbouring retained tokens by a convex combination weighted by average attention scores; deterministic (contrast with CaM's sampling). Evaluated on four language-modelling datasets (perplexity; PG-19 mentioned), gains largest at low budget ratio — [arXiv html](https://arxiv.org/html/2503.01330v1)
- Unofficial reproduction: find least-attended token by running-average attention, delete its key, merge its value into the adjacent token; motivation "keys have strong low-rank structure, values carry more information" — [reproduction repo](https://github.com/eshwarikhurd/weightedkv)

**KeepKV (not in the brief's list, but the first LLM KV method with an explicit multiplicity counter)**
- Tian, Wang, Peng, Yuan, Wang, Yi, Liu, Cui, Yang; arXiv 2504.09936 (April 2025); v1 title "Eliminating Output Perturbation in KV Cache Compression...", later "Achieving Periodic Lossless KV Cache Compression..."; published in AAAI (OJS article 40611) — [arXiv](https://arxiv.org/html/2504.09936), [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/40611)
- "Electoral Votes": each cache entry carries an integer vote count p_i recording how many original pairs were merged into it; attention scores are adjusted by the votes so a merged pair behaves like p_i separate copies. "Zero Inference-Perturbation Merging" (ZIP-Merging): the merged (k_r, v_r) is a scaled (not plain convex) combination chosen so the current step's attention output is unchanged; claims single-step lossless compression plus error bounds for multi-step — [arXiv v1 html](https://arxiv.org/html/2504.09936v1), [arXiv html](https://arxiv.org/html/2504.09936), [review](https://www.themoonlight.io/en/review/keepkv-eliminating-output-perturbation-in-kv-cache-compression-for-efficient-llms-inference)

**AsymKV**
- "Homogeneous Keys, Heterogeneous Values: Exploiting Local KV Cache Asymmetry for Long-Context LLMs", Wanyun Cui, Mingwei Xu; arXiv 2506.05410 (June 2025), NeurIPS 2025 main track; code github.com/the-scale-lab/Asymkv; the paper's NeurIPS checklist states Apache License 2.0 (LICENSE file itself not seen) — [NeurIPS](https://papers.neurips.cc/paper_files/paper/2025/hash/750b0f9fccafad88e0da366315e03d1a-Abstract-Conference.html), [repo](https://github.com/the-scale-lab/Asymkv), [arXiv html v2](https://arxiv.org/html/2506.05410v2)
- Finding: adjacent keys receive similar attention weights (local homogeneity); adjacent values have distinct, heterogeneous distributions. Method: merge ADJACENT keys (positions m, m+1) — information loss is shifted from values to keys — and keep values via "cardinality-aware normalization" described as mathematically lossless; the merged pair is (key = k*, value = v_m + v_{m+1}) — [arXiv html v2](https://arxiv.org/html/2506.05410v2)
- Key merge is derived from a second-order expansion of the LM loss L(K) around (k_m, k_{m+1}); the Hessian is approximated by a diagonal Fisher information matrix (cross-parameter interactions assumed negligible) — which needs gradients, i.e. backprop — [arXiv html](https://arxiv.org/html/2506.05410), [KVSlimmer](https://arxiv.org/html/2603.00907v2)
- Result: LLaMA3.1-8B LongBench average 43.95 vs H2O 38.89 — [NeurIPS abstract](https://papers.neurips.cc/paper_files/paper/2025/hash/750b0f9fccafad88e0da366315e03d1a-Abstract-Conference.html)

**KVSlimmer**
- "KVSlimmer: Theoretical Insights and Practical Optimizations for Asymmetric KV Merging", Lianjun Liu et al. (corresponding author Yunshan Zhong); arXiv 2603.00907, 1 Mar 2026, v2 8 Mar 2026; code github.com/lianjunl13-sudo/KVSlimmer, "built upon the open-source AsymKV codebase" (license badge present, licence name not captured) — [arXiv](https://arxiv.org/abs/2603.00907), [repo](https://github.com/lianjunl13-sudo/KVSlimmer)
- Derives the exact Hessian including the off-diagonal coupling between adjacent keys (Eqs. 20–22 of the paper) and a closed-form merged key using forward-pass variables only (no backprop). Caveat seen in v2 text: the closed form still contains a scalar sensitivity term and the authors note the sensitivity terms depend on the gradient E — how this is eliminated must be read in the paper — [arXiv html v2](https://arxiv.org/html/2603.00907v2)
- Results: Llama3.1-8B-Instruct, chunk_size 512, LongBench (16 English tasks) average 44.04 = +0.92 over AsymKV, with −29% memory cost and −28% latency vs AsymKV — [arXiv html v2](https://arxiv.org/html/2603.00907v2)

**GRKV**
- "GRKV: Global Regression for Training-Free KV Cache Compression in Long-Context LLMs", Junjie Peng et al. (Sun Yat-sen Univ., ShanghaiTech); arXiv 2605.31105, 29 May 2026; EMNLP 2026 main (ACL Anthology 2026.emnlp-main.2199); code github.com/pjunjie/GRKV — [arXiv](https://arxiv.org/abs/2605.31105), [ACL Anthology](https://aclanthology.org/2026.emnlp-main.2199/), [repo](https://github.com/pjunjie/GRKV)
- Method: plug-in merge on top of span-based eviction (SnapKV family); ridge-regression merge steps propagate evicted tokens' information onto retained tokens by directly minimising the discrepancy between compressed-cache and full-cache attention OUTPUTS; ridge term prevents over-smoothing / "carrier-token blurring" — [arXiv pdf](https://arxiv.org/pdf/2605.31105)
- Observation: under span-based retention the merge assignments of prior methods concentrate near span boundaries. Claim: across 16 LongBench + 13 RULER tasks GRKV is the only merging method that improves overall performance on top of modern span-based eviction; appendix has 20% budget results; repo table shows gains of roughly +0.2 to +3.6 points over Critical-AdaKV depending on model/benchmark/budget (unverified which numbers are final) — [arXiv pdf](https://arxiv.org/pdf/2605.31105), [repo](https://github.com/pjunjie/GRKV)

**Dynamic Memory Compression (TRAINED — contrast only)**
- Nawrot et al., arXiv 2403.09636 (March 2024), ICML 2024, PMLR 235:37396–37412 — [PMLR](https://proceedings.mlr.press/v235/nawrot24a.html), [arXiv](https://arxiv.org/abs/2403.09636)
- Per layer and head, a binary decision α_t ∈ {0,1}: append current (k,v) or merge (accumulate) with the LAST cache entry; importance weight ω_t ∈ [0,1]; merged key/value = running weighted average (new weight ω_t, existing entry weight z = accumulated ω). α_t and ω_t are read from the first neuron of k_t and q_t (no new parameters); α relaxed with Gumbel-sigmoid for training. Up to 4x compression preserving quality on Llama 2 (7B/13B/70B), using ~2% (2x) / ~4% (4x) of pre-training data for retrofitting; beats H2O, TOVA — [arXiv html v2](https://arxiv.org/html/2403.09636v2)

**Token Merging / ToMe (vision; origin of size-aware "proportional attention")**
- "Token Merging: Your ViT But Faster", Bolya et al. (Georgia Tech, Meta AI), arXiv 2210.09461 (October 2022), ICLR 2023 oral; code github.com/facebookresearch/ToMe — [arXiv](https://arxiv.org/pdf/2210.09461), [ICLR](https://iclr.cc/virtual/2023/oral/12533)
- Bipartite soft matching: tokens partitioned into sets A and B; each A token linked to its most similar B token; the r most similar edges are merged; similarity = cosine of attention KEYS; merge inserted between attention and MLP — [Meta blog](https://research.facebook.com/blog/2023/2/token-merging-your-vit-but-faster/)
- Size tracking: each token carries size s (number of patches represented); merged feature = size-weighted average (s_i x_i + s_j x_j)/(s_i + s_j). Proportional attention, paper Eq. 1: A = softmax(Q K^T / sqrt(d) + log s), s = row vector of token sizes; rationale: "performs the same operation as if you'd have s copies of the key"; tokens are weighted by s whenever aggregated — [arXiv](https://arxiv.org/pdf/2210.09461), restated by [Prune-and-Merge 2610.18039](https://arxiv.org/pdf/2610.18039)

### Inferences
- **[RECALL, UNVERIFIED] CaM**: built on H2O eviction; for evicted token i, merge probability p = clamp(Ā_i / mean(Ā_{j:j+m}), 0, 1) (ratio of the evicted token's attention to the mean attention of the next m retained tokens), mask ~ Bernoulli(p); if merge: V_k ← V_k + V_i/m for k in the m following retained tokens. Keys untouched; no normaliser correction.
- **[RECALL, UNVERIFIED] D2O**: for evicted key k_e, u = max_c cos(k_e, k_c) over retained c; threshold τ_t = β·mean/max-sim_t + (1−β)·τ_{t−1} (β≈0.7); merge if u ≥ τ_t else drop; merged k_c ← w_c k_c + Σ_e w_e k_e (same for v) with softmax-like weights from similarities. Layer budgets: layers with lower attention variance (denser attention) get more budget.
- **[RECALL, UNVERIFIED] KVMerger**: merging sets are maximal runs of CONTIGUOUS tokens with adjacent-key cosine above threshold; pivot = member with largest aggregated attention score; g_i = exp(−‖k_p − k_i‖² / 2σ²); k_M = w_p k_p + Σ w_i k_i, weights = normalised g; same weights applied to values. I am not certain whether the merged state is additionally scaled by the set size.
- **[RECALL, UNVERIFIED] KeepKV**: attention with votes A_i = p_i·exp(q·k_i) / Σ_j p_j·exp(q·k_j) (≡ adding ln p_i to the logit); merge e into c: p_r = p_e + p_c; v_r = (w_e v_e + w_c v_c)/(w_e + w_c) with w_i = p_i·s_i (s_i = current exp-score); k_r solved so that p_r·exp(q·k_r) = w_e + w_c at the current query → exact at the merge step, drift afterwards (hence "periodic lossless" and EMA-predicted scores for later steps).
- **AsymKV in one line (inferred from cited pieces)**: with value stored as the SUM v_m + v_{m+1} and the merged key counted with cardinality c in the denominator, output = Σ_i c_i·e^{q·k_i}·(v̄_i) / Σ_i c_i·e^{q·k_i}; i.e. numerically the same operator as ToMe's log-size bias with a mean value. It is exact iff the merged tokens had identical attention logits — which is exactly what "key homogeneity" asserts.
- **[RECALL, UNVERIFIED] DMC**: k' = (ω_t k_t + z_{t−1} k_prev)/(ω_t + z_{t−1}), z_t = z_{t−1} + ω_t — a learned, adjacency-only (append-or-merge-with-last) scheme; structurally the trained ancestor of AsymKV's adjacent merging.
- **[RECALL, UNVERIFIED] ToMe repo licence**: I recall CC BY-NC 4.0 (non-commercial) — only the published idea/formula, not the code, should be relied on.

### Gaps
- Exact equations of CaM, D2O, KVMerger, WeightedKV, KeepKV, AsymKV key weights, KVSlimmer closed form, GRKV ridge objective: not verifiable (arxiv.org blocked). Primary URLs to read: arxiv.org/pdf/{2406.13035, 2407.08454, 2503.01330, 2504.09936, 2506.05410, 2603.00907, 2605.31105}, proceedings.mlr.press/v235/zhang24n.html.
- Licences: only AsymKV (Apache-2.0, via paper checklist) has any evidence. CaM, D2O, KVMerger, WeightedKV (no official repo found), KeepKV, KVSlimmer, GRKV, SeKV licence files not seen. Must be checked on GitHub before reading/porting any code; publishing the algorithm from the paper is independent of code licence.
- Per-task benchmark tables (LongBench per model, RULER) for every method: not retrieved.
- Whether WeightedKV, D2O, KVMerger have official repos: not found in search.

## Q2. Which methods hold a FIXED ABSOLUTE budget while streaming arbitrarily long input?

### Takeaway
Among merging methods only the AsymKV → KVSlimmer line is clearly built as chunk-by-chunk streaming compression (chunk_size 512 confirmed for KVSlimmer); CaM, D2O, KVMerger, WeightedKV, KeepKV, GRKV, SelKV are evaluated at budget RATIOS of the prompt (50/35/25/20/10/5%), i.e. memory still grows with context. The absolute budget value for AsymKV could not be confirmed from a primary source.

### Cited Findings
- KVSlimmer runs with chunk_size = 512 on Llama3.1-8B-Instruct, LongBench avg 44.04 (AsymKV 43.12 implied by "+0.92"; AsymKV's own paper reports 43.95 for LLaMA3.1-8B — the two baselines differ, probably different setting/checkpoint) — [KVSlimmer](https://arxiv.org/html/2603.00907v2), [AsymKV](https://papers.neurips.cc/paper_files/paper/2025/hash/750b0f9fccafad88e0da366315e03d1a-Abstract-Conference.html)
- Only a secondary, excluded-as-basis source (the SGF paper) states that AsymKV and KVSlimmer "compress chunk by chunk to a fixed absolute budget (2,048 entries by default)" — NOT verified against the AsymKV paper/repo — [search extract of arXiv 2612.17084](https://arxiv.org/pdf/2612.17084v1)
- KVMerger: 50% and 35% budgets (ratios) — [arXiv](https://arxiv.org/abs/2407.08454)
- D2O: ratio budgets; a third-party summary cites a 20% retention setting on Llama-3-8B LongBench — [review](https://liner.com/review/d2o-dynamic-discriminative-operations-for-efficient-longcontext-inference-of-large)
- KeepKV: a secondary source reports ≳2x throughput at 5–10% cache budgets (ratios) — [blog review](https://www.zhongzhuzhou.org/blog/2026-06-10-keepkv-technical-review-en/)
- SelKV: 25% cache budget, LongBench 16 English sets, Llama-3.1-8B and Gemma-2-9B; at 100k tokens the compressed cache decodes 3.3x faster — [alphaxiv](https://www.alphaxiv.org/abs/2607.16213)
- GRKV: ratio budgets (20% in appendix), LongBench + RULER — [arXiv pdf](https://arxiv.org/pdf/2605.31105)
- GraceKV (Aug 2026) frames compression as global allocation "under a fixed cache budget", counts each entry (original token or prototype) as one physical slot, and claims robustness up to 128-fold compression, first in 24 of 32 settings — [arXiv 2608.07001](https://arxiv.org/pdf/2608.07001)
- ResKV (Jul 2026) is titled as "Fixed-Budget": keeps the main cache exact and stores omitted contributions in a separate residual cache inside the same budget — [arXiv 2607.29591](https://arxiv.org/html/2607.29591)
- DMC (trained) fixes a compression RATIO (2x/4x), not an absolute size — [arXiv](https://arxiv.org/html/2403.09636v2)

### Inferences
- A constant-memory multi-million-token design has, as closest published training-free antecedent, the AsymKV/KVSlimmer streaming loop: ingest a chunk, then merge adjacent keys (sum values, bump cardinality) until back at budget. Any ratio-based method can be turned into a fixed-budget one by invoking it every chunk, but none of the ratio papers reports accuracy in that regime, and repeated re-merging compounds error (KeepKV's bounds are only "periodic").
- No evidence was found of any merging method evaluated at multi-million-token inputs or on LongBench v2; "128-fold" (GraceKV) is the most extreme published ratio seen.

### Gaps
- AsymKV's default absolute budget and its behaviour vs. budget size (curve): unverified; read §4 of arXiv 2506.05410 and the repo config.
- LongBench v2 numbers for any merging method: none found. RULER: only GRKV (numbers not retrieved).
- Whether "fixed budget" in GraceKV/ResKV titles means absolute entries during streaming or a ratio per prompt: unverified.

## Q3. Key/value asymmetry and positional encoding (RoPE) when merging keys

### Takeaway
Three distinct published answers to the asymmetry: drop keys + merge values (WeightedKV, ECM, CaM), merge keys + keep values as sums with cardinality (AsymKV, KVSlimmer), or regress both to match attention output (GRKV, Attention Matching). No source found states how any of these treats RoPE explicitly — an open, unverified point.

### Cited Findings
- AsymKV: adjacent keys homogeneous (similar attention weights), adjacent values heterogeneous; so merge keys, never average values (values are summed and normalised by cardinality) — [arXiv html v2](https://arxiv.org/html/2506.05410v2)
- KVSlimmer: gives a theoretical account of the asymmetry and notes prior work relied on empirical observation plus gradient-based Hessian approximation — [arXiv](https://arxiv.org/abs/2603.00907)
- WeightedKV: opposite operational choice — discard keys (argued to be low-rank/redundant), merge values weighted by attention — [arXiv html](https://arxiv.org/html/2503.01330v1), [reproduction](https://github.com/eshwarikhurd/weightedkv)
- ECM (Findings of EMNLP 2026): "evicting keys while merging values"; value merging posed as MSE minimisation with closed form redistributing evicted values by historical attention contribution, routed to semantically similar retained tokens by global semantic matching — [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.921/)
- KVMerger: key states highly similar at token level within a sequence (basis for merging contiguous runs) — [arXiv](https://arxiv.org/abs/2407.08454)
- SelKV: when the evicted token's VALUE vector is dissimilar to its merge target, the merge is damped by a soft cosine gate (per-token merge-or-drop continuum) — [alphaxiv](https://www.alphaxiv.org/abs/2607.16213)
- ResKV: criticises merging because it "writes evicted terms into retained slots, changing the retained keys and values themselves" — [arXiv](https://arxiv.org/html/2607.29591)
- RoPE generic fact (from a KV-fragment-merging PR, different problem): cached keys carry the rotation of their original absolute position; re-using them at another position needs re-rotation, which fixes only the positional phase — [MemOS PR #2304](https://github.com/MemTensor/MemOS/pull/2304)
- VLM KV merging paper (IKOD): cached keys keep their original rotary phases after merging while the query uses the shortened cache length as position index — [arXiv 2508.03469](https://arxiv.org/pdf/2508.03469)

### Inferences
- In HF-style implementations RoPE is applied to q and k before caching, so all the methods above merge ALREADY-ROTATED keys. Averaging two adjacent rotated keys k_m R(m), k_{m+1} R(m+1) yields a vector whose high-frequency RoPE pairs partially cancel (|cos(θ_i/2)| attenuation per frequency pair for a 1-position gap) while low-frequency pairs are preserved; i.e. adjacent merging acts as a positional low-pass filter. This likely explains why adjacency (AsymKV, KVMerger contiguity constraint, DMC merge-with-last) is the universally chosen pairing: similarity of rotated keys is dominated by nearby positions. (My reasoning; no source found.)
- For merges spanning large position gaps (clustering/centroid designs, multi-million tokens) the rotated-key average degenerates in all but the lowest frequencies; a design would need either un-rotated key storage + representative position, or to accept "content-only" far memory. Not covered by any source found — a genuine open design question and potential differentiator.
- Query position must keep counting true token positions (not cache slots) for a streaming fixed cache, otherwise relative distances to recent un-merged tokens are wrong; IKOD does the opposite in its VLM setting.

### Gaps
- Explicit RoPE treatment in AsymKV/KVSlimmer/KVMerger/D2O/KeepKV: not found (needs paper + code reading).
- KVMerger's claimed explanation of key similarity (I recall a positional-encoding argument) could not be verified.

## Q4. Size-aware attention: who first published the log-count logit bias?

### Takeaway
The earliest source found is ToMe (Bolya et al., arXiv 2210.09461, Oct 2022; ICLR 2023): A = softmax(QK^T/√d + log s), for ViT token merging. For LLM KV caches the first found are KeepKV "Electoral Votes" (arXiv April 2025) and AsymKV "cardinality-aware normalization" (arXiv June 2025, NeurIPS 2025), followed by learned/fitted per-token biases in Attention Matching (Feb 2026). The idea is therefore solidly prior art well before December 2026.

### Cited Findings
- ToMe Eq. 1: softmax(QK^T/√d + log s), s = token sizes, "same operation as if you'd have s copies of the key"; size-weighted averaging on every aggregation; arXiv October 2022, ICLR 2023 oral — [arXiv 2210.09461](https://arxiv.org/pdf/2210.09461), [ICLR](https://iclr.cc/virtual/2023/oral/12533)
- KeepKV (arXiv 2504.09936, April 2025; AAAI): vote count p_i per KV pair, makes a merged pair act like p_i separate copies in attention — [arXiv v1](https://arxiv.org/html/2504.09936v1), [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/40611)
- AsymKV (arXiv 2506.05410, June 2025; NeurIPS 2025): cardinality-aware normalisation of merged entries — [arXiv](https://arxiv.org/html/2506.05410v2)
- Attention Matching ("Fast KV Compaction via Attention Matching", Zweiger, Fu, Guo, Kim; arXiv 2602.16284, Feb 2026; ICML 2026 poster; code github.com/adamzweiger/compaction): each compact entry = key, value and a per-token scalar bias; biases fitted by non-negative least squares so reweighted keys carry the full attention mass; values by ordinary least squares; keys chosen by attention ranking or OMP; up to 50x compaction in seconds, beats eviction/summarisation at 20–100x — [arXiv](https://arxiv.org/html/2602.16284v1), [ICML](https://icml.cc/virtual/2026/poster/61178), [repo](https://github.com/adamzweiger/compaction)
- "Folding Attention Biases into Keys Makes Compacted KV Caches Run on Standard Kernels" (arXiv 2610.36520, Oct 2026): removes the need for a custom biased-attention kernel — [arXiv](https://arxiv.org/pdf/2610.36520)
- SelKV (2026): decoding-time logit bias to fix "attention sag" of merged entries, using a prefill-derived attention ratio INSTEAD of raw merge counts because raw counts become unstable at high compression — [alphaxiv](https://www.alphaxiv.org/abs/2607.16213)
- A public GitHub issue proposes "merge instead of drop ... (mean key + log-count bias)" for a KV-evict flag (date/owner not checked) — [goodmai/basalt #352](https://github.com/goodmai/basalt/issues/352)
- llama.cpp has an open research issue to implement Attention Matching — [llama.cpp #20037](https://github.com/ggml-org/llama.cpp/issues/20037)

### Inferences
- Multiplying exp-scores by a count and adding log(count) to the logit are the same operator; so ToMe (2022), KeepKV (Apr 2025) and AsymKV (Jun 2025) all publish the same size-aware softmax; ToMe is first overall, KeepKV first for LLM KV caches (among sources found).
- Folding the bias into the key: because q·k is linear, a constant bias cannot in general be absorbed into k for all q, unless a (near-)constant query direction exists; 2610.36520 claims a way — relevant to a C engine that wants to reuse an unmodified attention kernel. Method details not retrieved.
- SelKV's instability remark is a published warning: raw log-count over-weights large clusters at high compression (a merged centroid of 1000 heterogeneous tokens does not deserve +6.9 logit for every query). Counts are exact only under key homogeneity.

### Gaps
- Earlier (pre-2022) appearances were not searched exhaustively. Leads I recall but did not verify: "Fast Transformers with Clustered Attention" (Vyas et al., NeurIPS 2020, cluster-size weighting of centroids), Set Transformer / inducing points, Nyström-style attention. A prior-art search should check these.
- Exact form of KeepKV's vote-adjusted score and AsymKV's normaliser: unverified (see Q1 gaps).

## Q5. Newer 2026 merging/clustering fixed-budget work (SeKV, phase transition, others)

### Takeaway
2026 work moved from pairwise heuristics to (i) regression/reconstruction of attention output (GRKV, ECM, Attention Matching, ARC-KV, ResKV), (ii) mixed-resolution caches (SeKV, GraceKV), and (iii) merge-or-drop gating with logit compensation (SelKV). SeKV is NOT training-free. The "phase transition" paper is an analysis of eviction/compression limits (hallucination cliff near 90% compression), not a method.

### Cited Findings
- SeKV, arXiv 2606.31145 (30 Jun 2026), Abaskohi, Carenini, West, He; code github.com/AmirAbaskohi/SeKV: entropy-guided spans; per span a lightweight summary vector on GPU (coarse routing) plus a low-rank SVD basis on CPU for on-demand token-level reconstruction; a TRAINED zoom-in mechanism (<0.05% extra parameters, base LLM frozen); +5.9% avg over SentenceKV at 10% GPU-resident budget; −53.3% GPU memory vs full cache at 128K — [arXiv](https://arxiv.org/abs/2606.31145), [HF page](https://huggingface.co/papers/2606.31145)
- "Understanding the Physics of Key-Value Cache Compression for LLMs through Attention Dynamics", Ananthanarayanan & Chakraborty (IIT Delhi), arXiv 2603.01426, 2 Mar 2026 (CC BY 4.0 preprint): all evaluated architectures show a sharp hallucination "safety cliff" near 90% compression, correlated with a spike in the Global Eviction Ratio (answer-critical tokens evicted in all heads/layers) — a phase transition in "semantic reachability"; reasoning persists while sparse token-route "lottery tickets" survive; collapse when global eviction or excessive consensus removes routing flexibility — [arXiv](https://arxiv.org/html/2603.01426v1)
- SelKV, arXiv 2607.16213 (2026; date inconsistently indexed): per-token soft cosine gate between merge and drop + decoding-time logit bias vs "attention sag"; suggests selective merging acts as an implicit attention filter — [arXiv](https://arxiv.org/pdf/2607.16213)
- ResKV, arXiv 2607.29591: exact main cache + residual cache for omitted contributions within the same budget — [arXiv](https://arxiv.org/html/2607.29591)
- GraceKV, arXiv 2608.07001 (7 Aug 2026), Tian & Liu: global allocation between resolution (original tokens) and coverage (prototypes) under a fixed entry budget; up to 128x — [arXiv](https://arxiv.org/pdf/2608.07001)
- ECM, Findings of EMNLP 2026 — [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.921/)
- ARC-KV "Amortizing Anchor Search for Reconstruction-Based KV Cache Compaction", arXiv 2609.36835 (title only) — [arXiv](https://arxiv.org/pdf/2609.36835)
- "Practical Online KV Cache Compaction for LLM Agents: An Empirical Study", arXiv 2608.00902; "Thought-Aware KV Cache Compaction ... Adaptive Attention Matching", arXiv 2608.12331 (titles only) — [2608.00902](https://arxiv.org/pdf/2608.00902), [2608.12331](https://arxiv.org/pdf/2608.12331)
- "Benchmarking KV-Cache Optimizations across Task Quality and System Performance for Long-Context Serving", arXiv 2607.05399 (includes CaM) — [arXiv](https://arxiv.org/html/2607.05399)
- "The risk of KV cache compression", arXiv 2607.01520 (title only) — [bytez mirror](https://bytez.com/docs/arxiv/2607.01520/paper)
- KVSculpt: distils compressed regions into virtual KV pairs (mentioned by ResKV) — [ResKV](https://arxiv.org/html/2607.29591)

### Inferences
- The 90% "safety cliff" is reported for eviction-style compression at ratio budgets; a multi-million-token fixed cache operates at >99.9% compression, far beyond it. The published mitigation directions are exactly merging-with-multiplicity and multi-resolution memory; no paper found demonstrates surviving that regime training-free.
- Multi-resolution (recent tokens exact + old tokens as prototypes/centroids with counts) is already published in pieces: GraceKV (resolution vs coverage, prototypes), SeKV (span summaries + reconstruction, trained), AsymKV (adjacent merging + cardinality). A hierarchical, recency-graded merging cache would be a combination of these published ideas.

### Gaps
- Methods and numbers of GraceKV, ResKV, ARC-KV, SelKV, ECM beyond abstracts: not retrieved.
- No paper found (by search) on pure k-means/centroid clustering of KV entries under a streaming absolute budget for text LLMs; absence in my searches is weak evidence — a dedicated search is needed.

## Q6. Theory: error bounds, what makes keys mergeable, per-layer/head sensitivity

### Takeaway
Published theory is thin: KeepKV (single-step exactness + multi-step bounds), AsymKV (second-order loss expansion, diagonal Fisher), KVSlimmer (exact Hessian with adjacent-key coupling, spectral account of asymmetry), GRKV/ECM/Attention Matching (least-squares optimal merges). Mergeability criterion common to all: entries whose attention logits are (nearly) equal for the queries that matter.

### Cited Findings
- CaM: eviction perturbation grows with compression ratio; merging can be lossless given exact attention ratios (unknown at inference, hence sampling approximations) — [PMLR](https://proceedings.mlr.press/v235/zhang24n.html), [survey](https://arxiv.org/pdf/2412.19442)
- KeepKV: single-step lossless merge and error bounds for multi-step compression — [arXiv](https://arxiv.org/html/2504.09936)
- AsymKV: merge weights from Hessian of LM loss at (k_m, k_{m+1}), diagonal Fisher approximation — [arXiv](https://arxiv.org/html/2506.05410)
- KVSlimmer: exact Hessian with off-diagonal adjacent-key coupling, closed form from forward variables — [arXiv](https://arxiv.org/html/2603.00907v2)
- D2O: layers differ in attention density; budgets assigned by inverse-variance softmax — [ICLR slides](https://iclr.cc/media/iclr-2025/Slides/30197.pdf)
- GRKV: merge assignments concentrate near span boundaries; ridge term needed against over-smoothing of carrier tokens — [arXiv](https://arxiv.org/pdf/2605.31105)
- Phase-transition paper: failure is governed by global (all-head) eviction of answer-critical tokens rather than average loss — [arXiv](https://arxiv.org/html/2603.01426v1)
- SelKV: results reported separately for MHA vs GQA models (Llama-3.1-8B, Gemma-2-9B are GQA) — [alphaxiv](https://www.alphaxiv.org/abs/2607.16213)

### Inferences
- Elementary bound (my derivation, standard): replacing tokens i∈S (logits ℓ_i, values v_i) with one entry (logit ℓ* + log|S|, value mean v̄) is exact when all ℓ_i are equal; otherwise the output error is ≤ (attention mass of S) × max_i‖v_i − v̄_w‖ × O(max_i|ℓ_i − ℓ*|), i.e. the product of logit spread and value spread within the cluster. Hence: merge where key spread (along the query subspace) is small; heterogeneous values are harmless only if key spread is ~0 — the formal content of AsymKV's asymmetry claim.
- GQA matters for a merging cache: one K/V head is shared by several query heads, so a merge must be acceptable to all of them at once (more constraints per entry, fewer entries to store).
- Per-layer budgets (D2O) and per-head independent merge decisions (DMC is per layer and head) mean a "token" may be merged differently in each head; a fixed-size C layout should allow per-layer(-head) index/count arrays rather than one global token map.

### Gaps
- The actual statements of KeepKV's theorems and KVSlimmer's spectral argument: unverified.
- No published per-head sensitivity map for merging (as opposed to eviction) found.

## Q7. Computational cost of merging

### Takeaway
Reported costs: AsymKV needs backprop for key-merge weights (expensive); KVSlimmer removes it and is 28% faster with 29% less memory than AsymKV; Attention Matching compacts 50x "in seconds"; SelKV decoding is 3.3x faster than the full cache at 100k tokens. No amortised per-token merge cost figures were retrieved for any method.

### Cited Findings
- AsymKV uses an approximate Hessian relying on gradient backpropagation; KVSlimmer is forward-only, −29% memory, −28% latency vs AsymKV on Llama3.1-8B-Instruct at chunk_size 512 — [KVSlimmer](https://arxiv.org/html/2603.00907v2)
- D2O claims >3x inference throughput — [arXiv](https://arxiv.org/abs/2406.13035)
- Attention Matching: closed-form sub-problems (OLS values, NNLS biases), up to 50x compaction in seconds — [arXiv](https://arxiv.org/html/2602.16284v1)
- SelKV: at 100k tokens compressed-cache decoding 3.3x faster than full cache — [alphaxiv](https://www.alphaxiv.org/abs/2607.16213)
- GraceKV: under the same entry budget, compressed methods have similar steady-state system cost (an entry is one physical slot whether token or prototype) — [arXiv](https://arxiv.org/pdf/2608.07001)
- GRKV claims "minimal overhead" — [arXiv](https://arxiv.org/pdf/2605.31105)
- DMC adds no parameters and decides per token at inference (but requires retrofitting training) — [arXiv](https://arxiv.org/html/2403.09636v2)

### Inferences
- Adjacent-pair merging with a closed-form score (KVSlimmer-style) is O(chunk) vector ops per layer/head per chunk — trivially batched on GPU (or SIMD in C) — amortised O(1) small dot-products per ingested token per layer; nearest-neighbour schemes (D2O) cost O(evicted × retained) similarity per step; regression schemes (GRKV, Attention Matching) need linear solves over reference queries and suit periodic/offline compaction rather than per-token streaming.
- With a fixed budget B, attention cost per new token is O(B) regardless of context length — the constant-time property claimed by all fixed-budget designs; the size-aware bias costs one add per entry (or zero if folded into keys per 2610.36520).

### Gaps
- Wall-clock overhead tables of CaM, KVMerger, KeepKV, GRKV, AsymKV: not retrieved.
- Whether KVSlimmer is truly gradient-free (v2 text mentions residual dependence on gradient E): unresolved.
