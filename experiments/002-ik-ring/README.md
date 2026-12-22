# 002 — R1.2: `ik_cache` di Qwen4 a ring

Data: 2026-12-17. Piano: `LOG_Sviluppo/2026-12-17-r12-ik-cache-ring.md`. Formato v4 del payload approvato da Patanè il 2026-12-17.

## Cosa cambia

- `layer_ik_cache` (F32, 512 B per riga per layer di attention) passa da `ctx` righe a un ring di `round_up4(chunk + 3 + 16)` righe, con chunk 8192: 8212 righe, circa 4 MB per layer. Solo `block_key` legge queste righe, e solo per i blocchi appena completati.
- I kernel CUDA e ROCm (`attn_prep`, `block_key`) indicizzano con `pos % righe`, dove `righe` si ricava dalla dimensione del tensore. Le firme non cambiano. Con `righe = ctx` gli indici sono quelli di prima.
- Il cold path di MTP azzera le righe con il wrap e rifiuta `T + 3 > righe`.
- Payload Qwen4 v4 (`0x51573804`): salva solo le `n % 4` righe del blocco aperto. I file v2 e v3 si caricano ancora: le righe dei blocchi completi si saltano.
- `DS4_QWEN4_IK_RING=0` spegne il ring (righe = ctx).
- Metal resta a `ctx` righe: i suoi kernel non conoscono ancora il ring (shortcut annotato in `qwen4_ik_cache_rows`).

## Gate (gx10, GB10, Qwen4-35B-A3B Q4, MTP del server attivo)

| Gate | Prova | Esito |
|---|---|---|
| Kernel | `tests/test_qwen4_cuda`, attention con ring da 6 righe (wrap a metà blocco, 30 posizioni, ramo sparse) | ok |
| Suite | tutti i binari di test Qwen4 compilabili sul gx10, ring contro base | stessi esiti; `test_qwen4_memory` aggiornato alla nuova stima e verde. Gli altri falliscono anche su base: servono argomenti o modello (`cuda_production`, `ngram_state`, `prefill`), servono Metal (`generation`), o non linkano nel container (`mtp_prefill`, `resident_arithmetic`) |
| A | ds4-bench teacher-forced, frontiere da 32769 a 262152 a passi di 32769 (`n % 4` = 1, 2, 3, 0), restore dallo snapshot del payload a ogni frontiera, 128 passi per frontiera. Base (2eedede, v3) contro ring (v4) | 1024/1024 righe di logit identiche bit per bit, KL 0 |
| A' | base contro ring spento (`DS4_QWEN4_IK_RING=0`) | 1024/1024 identiche |
| B | server con `--mtp`, prompt da 26672 token, 48 token greedy: base, ring senza cache su disco | messaggio identico (sha1 `bd765271a5a9`), decode 43.4 contro 44.5 t/s. Da solo non basta: il trunk verifica le bozze, quindi un errore del predittore abbasserebbe solo l'accept rate. Vale D |
| C | il ring carica il file v3 scritto dal server base (hit a 26624 token, `% 4 = 0`) | hit, messaggio identico |
| C3 | file v3 da 26671 token (`% 4 = 3`, trim 1, nessun allineamento) caricato da base e da ring | hit in entrambi, messaggio identico |
| D | stato a 26720 token dopo C3 (v3 di base contro v4 del ring) confrontato byte per byte: testo, trailer, K, V, block_key, stati lineari, coda MTP, pos3 e le righe di coda di ik (layer next-n, `26719 % 4 = 3`) | identico fuori dalle righe complete di ik (11 sezioni: 10 layer di attention + next-n). Controllo negativo con 1 byte alterato: rilevato |
| D' | il ring scrive un v4 da 26671 token, lo ricarica, genera; stato a 26720 contro base | identico fuori dalle righe complete di ik |

## Memoria

| Contesto | KV prima | KV ring | Differenza |
|---|---|---|---|
| 262K (bench) | 7.05 GiB | 5.72 GiB | −1.33 GiB (−19%) |
| 65K (server) | 1.76 GiB | 1.46 GiB | −0.30 GiB (−17%) |

- Snapshot del bench a 229K: da 6.09 a 4.92 GB (−19%).
- File su disco a 26720 token: da 800.18 a 656.67 MiB (−18%).
- Velocità: decode uguale entro il rumore. Prefill tra −4% e +1% a seconda della frontiera, su una sola corsa per braccio.
- Stima a 1M (scalando la memoria prevista): circa −5.3 GiB.

## Limiti

- Compatibilità su disco: le build precedenti, compreso il server live (72d6bae), non leggono i file v4. Il kvstore scrive "kv cache load failed", invalida la sessione e rifà il prefill; il file non viene cancellato (`ds4_kvstore.c:1310-1319`). `DS4_QWEN4_IK_RING=0` spegne il ring ma scrive comunque v4: il rollback del formato è il revert del commit.
- Il server live non è stato toccato: passa al ring solo con un'approvazione esplicita, perché condivide `kv-qwen4/`.

- ROCm: stessa modifica di CUDA, ma non compilata né provata (manca la macchina).
- Metal: ring non attivo, quindi nessun guadagno. Il codice condiviso (payload v4, cold path) passa anche da lì con `righe = ctx`; non compilato né provato.
- Le prove di velocità sono una corsa per braccio.

Dati: `gx10:/mnt/data/ds4test/r12/` cancellati il 2026-12-22 (pulizia disco). Restano i risultati in questo README e 4 script in `gx10-scripts/`; log, csv e dump dei logit sono persi.
