# 000 — Workload reale del server Hermes (R0.1)

Data: 2026-12-16. Fonti, tutte sul gx10 e lette in sola lettura:

- `state.db` di Hermes (`/mnt/data/hermes-work/home`): solo aggregati numerici, nessun contenuto;
- `logs/agent.log` e `logs/errors.log` di Hermes;
- header dei file della cache KV su disco: `kv/` (V4.1) e `kv-qwen4/` (Qwen4);
- `docker logs ds4srv-hermes`.

## Limiti del campione (leggere prima delle tabelle)

- **Un solo utente, circa 3 giorni attivi** (7–10/12), con due modelli: V4.1 fino al 10/12 11:39, poi Qwen4-35B. Dopo il 10/12 non c'è traffico utente: un solo job cron l'11/12 alle 01:00.
- **I log di ds4-server prima del 15/12 12:40 non esistono più**: i container precedenti sono stati rimossi. Il container attuale ha 55 righe, tutte dello smoke test all'avvio. Per questo hit e miss della cache KV live, le loro cause e il tempo reale di re-prefill **non sono misurabili** dalla storia.
- `input_tokens` vale 0 in tutte le sessioni di `state.db`, quindi da `cache_read_tokens` non si ricava un hit ratio.
- I file KV di Qwen4 creati il 10/12 fra le 12:02 e le 12:10 (prefissi ripetuti da 2935, 562, 1849 e 554 token) e quelli delle sessioni oneshot delle 14:11–14:13 vengono dai test A/B di MTP. Non sono traffico Hermes e restano fuori dalle conclusioni.
- La distribuzione delle lunghezze è **censurata a destra a circa 75K token**: Hermes compatta la conversazione al 75% di `context_length: 100000`, quindi il server non vede mai prompt più lunghi.

## Lunghezza dei prompt

| Grandezza | Valore | Fonte |
|---|---|---|
| Contesto servito | 100 000 token, su entrambi i modelli | `--ctx 100000`, header KV |
| Prompt medio per chiamata nella sessione Telegram principale | circa 49K token (19,9M token letti / 405 chiamate API) | `state.db` |
| Prefisso più lungo salvato, V4.1 | 92 113 token (8/12 13:30) | header KV |
| Prefisso più lungo salvato, Qwen4 | 75 085 token (10/12 14:08) | header KV |
| `context_length_exceeded` dal server | 0 | grep di `context_length_exceeded` e di "configured context size" nei log di Hermes |

## Compattazioni di Hermes (il limite reale)

Il server non ha mai rifiutato un prompt: il limite viene assorbito dal client. Ogni compattazione cambia il prefisso, e la richiesta dopo riparte con un prefill a freddo.

| Quando | Modello | Prima | Dopo | Esito |
|---|---|---|---|---|
| 8/12 06:59 → 07:16 | V4.1 | ~75–77K token, 151 messaggi | ~30K, 30 messaggi | 3 tentativi, uno in stallo per 300 s, poi riassunto deterministico di ripiego |
| 8/12 13:03 → 13:35 | V4.1 | ~82–92K, 88 messaggi | ~27K, 5 messaggi | 3 tentativi, uno in stallo per 300 s, poi ripiego |
| 10/12 12:38 | V4.1 | ~76K, 123 messaggi | ~24K, 70 messaggi | ripiego immediato |
| 10/12 12:43 | V4.1 | ~75K, 168 messaggi | ~24K, 57 messaggi | ripiego immediato |
| 10/12 14:08 | Qwen4 | ~75K, 407 messaggi | ~32K, 189 messaggi | ripiego immediato |

In totale 9 avvii, 5 compattazioni concluse, 2 stalli da 300 s. Su V4.1 i riassunti non sono mai riusciti: è sempre servito il ripiego deterministico. I file KV coincidono negli orari: prefissi da 73–92K salvati con `reason=evict` subito prima di ogni compattazione.

## Cache KV su disco

| | V4.1 (`kv/`) | Qwen4 (`kv-qwen4/`) |
|---|---|---|
| File | 34 | 62 (25 GB, budget 32 GB) |
| Byte per token del prefisso | circa 6,3 KB (quant 2) | circa 30 KB, più circa 60 MB fissi per lo stato ricorrente |
| File con `hits ≥ 1` | 8 / 34 | 7 / 62, quasi tutti checkpoint dei test |
| Motivo di salvataggio | soprattutto `evict`, poi `cold`, `continued` e `shutdown` | soprattutto `evict` |

Su V4.1 i prefissi lunghi (36–92K) non vengono quasi mai riusati: sono scritti all'eviction e poi la conversazione si compatta.

## Tempo di re-prefill (stima, non misura)

| Modello | Prefill misurato | Re-prefill di 75K token |
|---|---|---|
| V4.1 | circa 70 t/s (9/12, benchmark) | circa 18 min |
| Qwen4 | circa 2100 t/s a 8K, cache calda (9/12) | circa 36 s, limite inferiore: il t/s scende al crescere del contesto |

R0.2 misurerà la curva vera fino a 1M.

## Memoria

Con `--ctx 100000`, Qwen4 occupa 2,69 GiB di KV (2,10 grezza e 0,59 compressa) su un piano totale di 32,78 GiB (log di avvio). Il GB10 ha 128 GB unificati. **Oggi il contesto è limitato dalla configurazione, non dalla memoria.**

## Lettura per il gate GA

- Nessun prompt è mai stato rifiutato. Il limite concreto è la compattazione di Hermes a circa 75K token: perde la storia e, su V4.1, ha prodotto stalli da 300 s e riassunti di ripiego.
- Il rimedio più economico è alzare `--ctx` di Qwen4, perché la memoria basta per molto di più. Non serve una KV a memoria fissa. Va verificato solo il costo in decode e prefill a contesto lungo, ed è quello che misura R0.2.
- **Il gate GA resta aperto.** Il campione è troppo piccolo e senza log del server. Una decisione richiede R0.2 più qualche giorno di traffico reale con i log del server conservati.

## Da fare per chiudere R0.1 su dati veri

- **Fatto il 2026-12-16 alle 11:23 UTC:** `ds4srv-hermes` è stato ricreato con `--log-driver journald --log-opt tag=ds4srv-hermes`. Il journald del gx10 è persistente, con un limite di 1 GB. Per leggerli: `journalctl CONTAINER_NAME=ds4srv-hermes`. Lo script vecchio è in `start-server.sh.bak-2026-12-16`; le 55 righe del container precedente sono in `/mnt/data/hermes-work/ds4srv-hermes-2026-12-15.log`.
- Dopo una settimana di uso: estrarre le righe `live kv cache miss ... reason=` e le righe `prefill`, che danno direttamente i miss per causa e il tempo di re-prefill.
