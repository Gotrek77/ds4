# Registro esperimenti — KV cache a memoria fissa

| ID | Task | Data | Stato | Esito |
|---|---|---|---|---|
| 000 | R0.1 workload Hermes | 2026-12-16 | parziale | Nessun `context_length_exceeded`. Il limite reale è la compattazione di Hermes a circa 75K token (2 stalli da 300 s su V4.1). Su Qwen4 il contesto è limitato dalla configurazione, non dalla memoria. Mancano i log del server. GA è deciso da R0.2. Soglie GA fissate prima di R0.2 in `000-workload/ga-soglie.md` |
| 000 | R0.3 PR #1395 e #1397 | 2026-12-16 | chiuso | Solo Ergo, sul branch `ergo`. L0 non esiste per V4.1 e Qwen4. #1397 è il modello da seguire per lo storage stretto esatto |
| 000 | R0.2 curva KV piena Qwen4, da 8K a 1M | 2026-12-17 | chiuso | rc=0 in 38 min. Decode 37.0 t/s a 32K, 32.8 a 512K, 29.4 a 1M. Prefill da 0 a 512K in circa 11 min. Memoria a 1M 72.77 GiB. **GA fallisce in senso buono**: U1, U2 e U3 passano (`000-workload/ga-soglie.md`), basta alzare `--ctx` e il piano si riduce a R1+L2. Snapshot a 1M di 0 byte per come è fatto ds4-bench (all'ultimo passo non si salva), stimato circa 27.6 GB |
| — | R0.4 ADR-000 confine SGF | 2026-12-16 | approvato | `research/adr/ADR-000-confine-sgf.md`: niente meccanismi SGF, registro di prior art, 6 domande per il consulente |
| 001 | R0.5 harness dei logit | 2026-12-16 | chiuso | Riusa il dump per passo di `ds4-bench` e aggiunge `compare_decode_logits.py`. Qwen4 a 32K contro sé stesso: 128/128 bit-identici, KL 0, top-1 100% |
| 002 | R1.2 `ik_cache` a ring | 2026-12-17 | chiuso | Ring di 8212 righe al posto di ctx, payload v4 (solo le righe del blocco aperto). Logit identici bit per bit a base su 1024 passi (32K-256K, `n % 4` = 0..3, restore da snapshot); Con MTP attivo, stato dopo il caricamento di v3 (`% 4 = 3`) e di v4 identico byte per byte a base fuori da ik. KV −19% a 256K, file su disco −18%. ROCm non provato, Metal senza ring |
