# Gate GA — soglie fissate prima di vedere i dati di R0.2

Data: 2026-12-16, prima del run notturno di R0.2. Il traffico reale di Hermes è troppo scarso per decidere GA, quindi GA si basa sugli usi dichiarati da Patanè (tutti e tre) e misurati con R0.2 su Qwen4 (GB10, 128 GB).

| Uso | Obiettivo | Soglia, misurata con R0.2 |
|---|---|---|
| U1 Sessione lunga senza compattazione | una sessione Hermes fino a 1M token | decode a 1M ≥ 50% del decode a 32K; il server sta in memoria con `--ctx 1048576` |
| U2 Documento lungo | ingestione di un documento da 512K token | prefill da 0 a 512K in ≤ 15 min; decode a 512K ≥ 50% di quello a 32K |
| U3 Sessioni in parallelo | 4 sessioni da 256K | 4 × `kvcache_bytes`(256K) più modello e buffer ≤ 100 GB (lascia spazio al sistema) |

**Lettura:**
- Tutte le soglie passano: il contesto lungo si ottiene alzando `--ctx`. GA fallisce "in senso buono" e il piano si riduce a R1 e L2. R1 resta utile come margine di memoria.
- Una soglia fallisce per memoria (U3, oppure U1 che non sta in memoria): GA passa, perché la KV piena è il limite.
- Una soglia fallisce per velocità (U1, U2): GA passa solo se la causa è la KV (letture dell'indexer e dell'attention che crescono col contesto). Va verificato con un profilo prima di decidere.
