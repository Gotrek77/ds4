# Registro esperimenti — KV cache a memoria fissa

| ID | Task | Data | Stato | Esito |
|---|---|---|---|---|
| 000 | R0.1 workload Hermes | 2026-12-16 | parziale | Nessun `context_length_exceeded`. Il limite reale è la compattazione di Hermes a circa 75K token (2 stalli da 300 s su V4.1). Su Qwen4 il contesto è limitato dalla configurazione, non dalla memoria. Mancano i log del server: GA resta aperto |
| 000 | R0.3 PR #1395 e #1397 | 2026-12-16 | chiuso | Solo Ergo, sul branch `ergo`. L0 non esiste per V4.1 e Qwen4. #1397 è il modello da seguire per lo storage stretto esatto |
