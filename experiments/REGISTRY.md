# Registro esperimenti — KV cache a memoria fissa

| ID | Task | Data | Stato | Esito |
|---|---|---|---|---|
| 000 | R0.1 workload Hermes | 2026-12-16 | parziale | Nessun `context_length_exceeded`. Il limite reale è la compattazione di Hermes a circa 75K token (2 stalli da 300 s su V4.1). Su Qwen4 il contesto è limitato dalla configurazione, non dalla memoria. Mancano i log del server: GA resta aperto. Soglie GA fissate prima di R0.2 in `000-workload/ga-soglie.md` |
| 000 | R0.3 PR #1395 e #1397 | 2026-12-16 | chiuso | Solo Ergo, sul branch `ergo`. L0 non esiste per V4.1 e Qwen4. #1397 è il modello da seguire per lo storage stretto esatto |
| 000 | R0.2 curva KV piena Qwen4, da 8K a 1M | 2026-12-17 | programmato | Contesto nativo 1 048 576 (GGUF `qwen4exp.context_length`), YaRN non serve. Parte il 17/12 alle 01:00 UTC (`gx10:/mnt/data/ds4test/r02/run_r02.sh`): server live fermo, limite di 6 h, riavvio garantito |
| — | R0.4 ADR-000 confine SGF | 2026-12-16 | approvato | `research/adr/ADR-000-confine-sgf.md`: niente meccanismi SGF, registro di prior art, 6 domande per il consulente |
| 001 | R0.5 harness dei logit | 2026-12-16 | chiuso | Riusa il dump per passo di `ds4-bench` e aggiunge `compare_decode_logits.py`. Qwen4 a 32K contro sé stesso: 128/128 bit-identici, KL 0, top-1 100% |
