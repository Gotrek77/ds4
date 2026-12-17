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

## Esito (2026-12-17)

R0.2 è finita con rc=0 in 38 minuti (`gx10:/mnt/data/ds4test/r02/`, build 72d6bae). Dati in `r02-qwen4_full_kv.csv`. Il server live è ripartito alle 01:38 UTC.

| Uso | Misura | Soglia | Esito |
|---|---|---|---|
| U1 | decode a 1M 29.41 t/s = 79% dei 37.02 t/s a 32K; memoria prevista 72.77 GiB (KV 28.21 + buffer 21.86 + modello 22.70) | ≥ 50%, sta in memoria | passa |
| U2 | prefill da 0 a 512K ≈ 671 s (11.2 min, somma dei passi); decode a 512K 32.83 t/s = 89% | ≤ 15 min, ≥ 50% | passa |
| U3 | 4 × 6.95 GB (25.9 GiB) + modello 22.70 + buffer 21.86 (misurati a 1M, quindi pessimistici) ≈ 70.5 GiB | ≤ 100 GB | passa |

**GA fallisce in senso buono.** Su GB10 la KV piena regge già 1M di contesto. Il contesto lungo si ottiene alzando `--ctx`, e il piano si riduce a R1 (margine di memoria) e L2.

Note:
- A 1M `kvcache_bytes` vale 0 per come è fatto ds4-bench, non per un guasto. La colonna è la dimensione dello snapshot (`ds4_bench.c:1070`), e lo snapshot si salva solo se `frontier < ctx_max` (`ds4_bench.c:867`, serve a ripristinare la sessione dopo il decode). All'ultimo passo non serve. Estrapolando la crescita lineare (+6.88 GB ogni 256K), a 1M servono circa 27.6 GB (25.7 GiB), in linea con i 28.21 GiB di KV previsti.
- U3 verifica solo la memoria. Non è stato verificato se il server gestisce 4 sessioni in parallelo.
