# R0.3 — PR upstream #1395 e #1397

Data: 2026-12-16. Stato di entrambe: OPEN, **base `ergo`** (branch upstream separato da `main`), toccano solo il modello Ergo.

| PR | Cosa fa sulla KV | Esatto? | Tocca V4.1 o Qwen4? |
|---|---|---|---|
| #1395 (tedin7) "FP8 KV cache", OPT16 | `DS4_ERGO_KV_DTYPE=bf16\|fp8`: KV di Ergo in BF16 oppure FP8 E4M3, metà memoria rispetto a BF16 | BF16 sì, se il valore era già arrotondato. **FP8 E4M3 no**: ha 3 bit di mantissa contro i 7 di BF16. La parità dichiarata ("lossless") è misurata solo con `KV_DTYPE=bf16` | No: solo `ds4_ergo_*`, `metal/ergo.metal` e il caricamento GGUF di Ergo in `ds4.c` |
| #1397 (GiorgioOppo) "halve KV cache memory" | Salva in parole da 16 bit chiavi e valori già arrotondati a BF16. Restano caricabili gli snapshot vecchi in F32 | Sì: bit-identico per costruzione | No: in `ds4.c` cambia solo `ergo_context_memory()` (`raw_bytes` da `sizeof(float)` a `sizeof(uint16_t)`) |

## Conseguenze per il piano

- **L0 (R1.1, R1.2) non esiste upstream** per V4.1 e Qwen4, e queste PR non ci si sovrappongono.
- #1397 è il precedente da seguire per R1.1. Chi produce i valori li arrotonda già. Si salva la rappresentazione stretta e si tiene il caricamento dei file vecchi. L'esattezza si dimostra con un round trip.
- Per V4.1 resta valida la nota del piano: i codici FP4 con scala a potenza di due possono uscire dal range F16, quindi lo storage stretto deve essere codici e scale (oppure BF16), non F16.
- Se #1395 e #1397 verranno portate su `main`, il codice `ds4_ergo_*` dovrà convivere con le nostre modifiche. Oggi `main` non ha Ergo, quindi nessun conflitto.
