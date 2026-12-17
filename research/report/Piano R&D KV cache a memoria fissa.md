# Piano R&D — KV cache a memoria fissa per DwarfStar 4

Data: 2026-12-14 · Revisione 2 · Stato: **chiuso il 2026-12-17** (esito in `experiments/REGISTRY.md`) · Esecuzione: dal PC di Patane con Claude CLI, prove sul GX10

Documenti di base (stessa cartella):
- `research/report/KV cache a memoria fissa.md`: report di sintesi della deep research.
- `research/report/notes/*.md`: sette note di dettaglio con le fonti.

Revisione 2: integra la review critica del 2026-12-14 (Fable 5.2, verificata sul codice) e la lettura diretta del paper SGF (arXiv 2612.17084v1). Copie complete in `LOG_Sviluppo/2026-12-14-review-piano-fixedkv.md` e `LOG_Sviluppo/2026-12-14-sgf-paper-vs-piano.md`, nella cartella di lavoro di Patane fuori dal repository.

Cosa cambia rispetto alla revisione 1:
- si misura il problema prima di risolverlo;
- i guadagni esatti vengono prima di quelli con perdita;
- il livello NVMe esatto diventa il candidato principale e l'eviction con perdita l'ultima risorsa;
- merge (L4/I7) e teoria T1 escono dal piano;
- modelli e gate corrispondono a quello che c'è davvero sul GX10;
- l'elenco degli elementi SGF da non implementare è rifatto sul testo del paper.

Legenda: **[V]** verificato nel codice locale · **[I]** inferenza o aritmetica · **[D]** dai documenti, non ricontrollato.

---

## 1. Obiettivo e punto di partenza

**Obiettivo.** Contesti lunghi usabili su DwarfStar 4 (ds4) senza perdere accuratezza e con velocità ai limiti dell'hardware. La KV cache deve occupare in RAM/GPU una quantità piccola e prevedibile. Il disco può crescere. Senza usare il metodo SGF (arXiv 2612.17084, patent pending).

**Cosa dicono la ricerca e il codice.**

1. **Nessun metodo pubblicato che non richiede training regge a memoria fissa oltre il retrieval di un singolo ago.** I metodi che reggono a 1M–4M tengono tutta la KV esatta da qualche parte. SGF dichiara il contrario su un modello da 2B, ma con numeri autodichiarati, senza ablation e con un prefill 25–35 volte più lento della KV piena.
2. **I modelli di ds4 non hanno una KV densa classica.** La cache è già compressa e sparsa per architettura, con un indexer appreso. Su V4.1 l'attention legge al massimo 512 righe di storia per layer, su Qwen4 al massimo 2.048 **[V]** (`ds4.c:671`, `868`).
3. **L'indexer però fa lo score di tutte le chiavi a ogni token** **[V]** (`ds4_deepseek41_cuda.cuh:601-695`, `ds4_qwen4_cuda.cuh:95-108`). Il decode cresce linearmente col contesto e il prefill quadraticamente. Le chiavi d'indice sono un pavimento di RAM: finché una riga può essere selezionata, la sua chiave deve stare in memoria.
4. **Sulla macchina reale la KV non è il vincolo entro il contesto addestrato:**

| | V4.1 Flash (`--ssd-streaming`) | Qwen4-35B-A3B Q4 |
|---|---|---|
| KV per token oggi | 6.400 B **[V]**, più circa 400 B di scratch che scala col contesto **[I]** | 28.880 B **[V]** |
| KV a 1M oggi | 6,4 GB | 28,9 GB |
| KV a 1M dopo interventi esatti **[I]** | circa 0,9 GB (packing FP4) | circa 23 GB (senza `ik_cache`) |
| Contesto massimo | 1.048.576, **cablato** in sei punti **[V]** (`ds4.c:41556`, `66132`, `67801`, `74926`, `77477`, `89633`) | nativo 1.048.576; oltre solo YaRN, che costa qualità **[V]** |
| Prefill di 1M token **[I]** | 3,7–4,5 ore (62–75 t/s) | 8 minuti nominali; stimati 20–30 minuti con il termine dell'indexer, da misurare |
| Cosa limita davvero | tempo di prefill, tetto a 1M | range posizionale e scansione dell'indexer; la RAM solo oltre circa 2M |

5. **Una KV con perdita non entrerà in ds4 upstream**: `AGENT.md` vieta varianti semantiche dietro flag e drift di KV o logit. Gli interventi esatti (packing, allocazione a crescita, livello NVMe esatto) sono invece proponibili upstream.

**La soluzione: una gerarchia esatta prima, con perdita solo se serve.**

| Livello | Cosa contiene | Dove | Crescita | Esatto |
|---|---|---|---|---|
| L0 | Formato compatto: codici FP4 impacchettati con le scale su V4.1; `ik_cache` di Qwen4 sostituita da un ring | GPU | lineare, circa 7x più piccola su V4.1 | sì |
| L0b | Allocazione KV a crescita, a blocchi su richiesta, con pool condiviso fra sessioni | GPU | proporzionale all'uso reale | sì |
| L3 | Righe KV esatte su NVMe; chiavi d'indice in RAM; la KV viva è una **cache** calda guidata dalle selezioni dell'indexer | disco + GPU | RAM fissa più il pavimento delle chiavi | sì |
| L2 | Log testuale completo della sessione, inclusi output dei tool, con indice lessicale; rientra come testo, lato server o proxy per Hermes | disco | circa 4 MB per 1M token | sì (testo) |
| L1 (condizionale) | Eviction a blocchi con perdita, fra un chunk di prefill e l'altro, con set protetto | GPU | fissa | no |

L1 si apre solo se L3 fallisce per I/O e solo per Qwen4 oltre 2M token (gate GD). Il merge di righe (ex L4) è escluso: vedi §8.

---

## 2. Assunzioni e risposte già note

| # | Assunzione | Stato |
|---|---|---|
| A1 | GX10/DGX Spark (128 GB) via SSH. Serve Hermes in produzione: `ds4-server` Qwen4-35B + MTP, `--ctx 100000`, circa 37 GB | Confermato. Da decidere se si può fermare di notte: cambia il tetto della baseline a KV piena (circa 2M con server acceso, circa 3M spento, su Qwen4) |
| A2 | Lavoro nel fork `Gotrek77/ds4`; branch di lavoro `fixedkv`, creato da `claude/fixed-kv-research` | Proposto |
| A3 | Solo CUDA (`make cuda-spark`); Metal e ROCm fuori perimetro | Confermato. Se L0 va upstream, va portato anche su Metal/ROCm |
| A4 | Workload reale: Hermes via `ds4-server` (API OpenAI), non `ds4-agent` | Confermato |
| A5 | Modelli: **Qwen4-35B-A3B** per quasi tutto; **V4.1 Flash** solo per il packing FP4 e per misure fino a circa 128K. GLM 5.3 Flash e V4 Flash non sono sulla macchina e non entrano nel piano | Confermato |
| A6 | Spazio libero sull'NVMe del GX10: 208 GB in `/mnt/data` (14/12) | Misurato. Vincola snapshot, tracce e tier L3 |
| A7 | Consulente brevettuale prima di qualunque consegna a clienti | Invariato |

**Domande ancora aperte per Patane:** obiettivo principale (contesti più lunghi, più sessioni, o decode più veloce a contesto lungo); finestre notturne sul GX10; L0 come PR upstream o solo nel fork.

**Target numerici.** Sono ipotesi da fissare dopo R0, non dati.

| Metrica | Target |
|---|---|
| Interventi esatti (L0, L0b, L3) | output bit-identico alla KV piena; nessuna regressione di t/s oltre il rumore misurato |
| Memoria KV V4.1 dopo L0 | entro il 10% del calcolo (circa 0,9 GB a 1M) |
| L3, decode a cache calda | ≥ 90% dei t/s della KV piena alla stessa lunghezza |
| L3, prefill a 1M | ≥ 70% dei t/s della KV piena |
| L1 (solo se aperto) | non inferiore alla KV piena di più di 3 punti (differenza appaiata, limite inferiore dell'intervallo al 95%) |

---

## 3. Modelli Claude per tipo di task

| Modello | ID | Ruolo |
|---|---|---|
| Fable 5.2 | `claude-fable-5-2` | Decisioni di design, disegno degli esperimenti, analisi ai gate, debug difficile dei kernel |
| Opus 5.5 | `claude-opus-5-5` | Implementazione C/CUDA nel fork, code review dei kernel, statistica |
| Sonnet 5.5 | `claude-sonnet-5-5` | Harness, simulatore di cache, analisi delle tracce, documentazione |
| Haiku 5.5 | `claude-haiku-5-5` | Lancio degli sweep, parsing di log e CSV, tabelle |

Niente apparato di subagent dedicati prima di R0: si usa la sessione Claude CLI con il campo `Model:` per task (skill `model-routing`).

---

## 4. Setup

```
ds4 (fork Gotrek77/ds4), branch fixedkv
├── research/
│   ├── report/                  # report, piano, note
│   ├── prior-art/REGISTER.md    # meccanismo → paper, data, commit, licenza (solo ciò che si usa)
│   └── decisions/               # ADR numerati (ADR-000: confine SGF)
├── harness/                     # Python + piccolo driver C su ds4_session_*
└── experiments/
    ├── REGISTRY.md
    └── NNN-slug/                # card.md scritta prima del run, config, risultati, analisi
```

Regole (da mettere nel `CLAUDE.md` del branch):
- feature spenta = output bit-identico alla baseline;
- niente C++;
- ogni esperimento ha una card scritta prima del run;
- seed di tuning separati da quelli di report;
- nessun numero entra in una decisione senza intervallo;
- nessuno degli elementi di §8.

---

## 5. Come si misura

**Prima l'esattezza e la velocità, poi la statistica.** Per L0, L0b e L3 bastano i test di bit-esattezza esistenti, `ds4-bench` (`kvcache_bytes`, t/s per lunghezza) e le misure di latenza dell'NVMe. La suite statistica serve solo se si apre L1.

1. **Harness sull'API C.** Il server non espone logprob **[V]**: `ds4_server.c` non contiene la stringa `logprob`. Un driver C su `ds4_session_*` dà logprob, KL, accordo top-1 e N domande per prefill. Per i run lunghi serve uno snapshot "solo frontiera", cioè lo stato ricorrente e i contatori, perché le righe prima del punto di fork sono immutabili. Oggi `ds4_session_rewind` su Qwen4 copre solo le posizioni degli snapshot MTP **[V]** (`ds4.c:91198-91226`).
2. **Contatori di selezione su GPU**, al posto delle tracce complete (16–22 KB per token **[I]**). Per ogni riga: numero di selezioni, ultima posizione, score massimo. Per ogni chunk di prefill: **dimensione dell'unione delle selezioni**. Si scaricano a checkpoint; tracce complete solo campionate. Si raccolgono anche sul traffico Hermes reale.
3. **Simulatore di cache** sui contatori e sulle tracce campionate: hit rate e letture NVMe per token in funzione del budget di cache calda. È un problema ben posto: misura una cache esatta, quindi non c'è controfattualità.
4. **Suite a haystack condiviso**, solo per L1: generatore sintetico (task RULER `niah_multikey_2/3`, `vt`, `cwe`, `fwe`, item senza sovrapposizione lessicale) più replay di sessioni Hermes reali. Le configurazioni con perdita non riusano lo snapshot, perché l'eviction avviene durante il prefill: il costo va messo a budget. BABILong, LongBench v2 e LongCodeBench solo per il rapporto finale.

**Statistica** (solo per L1): confronto appaiato per item contro la KV piena, bootstrap a cluster sugli haystack (20–30 per fascia), decoding greedy, margine di non inferiorità e regola di arresto nella card.

**Vincoli della macchina.**
- Con Hermes attivo, i t/s e le latenze NVMe non sono misurabili in modo pulito. L'accuratezza sì.
- Le misure di velocità vanno fatte in finestre con il server fermo.
- I processi di test girano con un limite di memoria, perché un OOM abbatterebbe Hermes.

---

## 6. Fasi e gate

```
R0 Misura del problema ──► GA
R1 Esatto e a basso costo (L0, L0b) ──► GB
R2 Località (contatori + simulatore) ──► GC
R3 Tier esatto NVMe con cache calda (L3), Qwen4 prima ──► GD
R4 (condizionale) L1 con perdita oltre 2M; posizioni oltre il range come linea separata
In parallelo a R3, se R0 lo giustifica: L2 testuale per Hermes; indice a due stadi
```

| Gate | Condizione per proseguire | Se fallisce |
|---|---|---|
| **GA** | Esiste un workload misurato che supera un limite concreto: sessioni Hermes oltre il contesto servito, oppure N sessioni × ctx che non entrano, oppure decode a contesto lungo sotto una soglia fissata | Il progetto si riduce a R1 e a L2. Si chiude lì |
| **GB** | Packing e `ik` passano i test di esattezza con output bit-identico. Memoria misurata con `ds4-bench` entro il 10% del calcolo. Nessuna regressione di t/s oltre il rumore | Si corregge o si abbandona il singolo intervento; R2 parte comunque |
| **GC** | Il simulatore, su tracce reali e con cache calda ≤ 64K token equivalenti, deve mostrare tre cose: hit rate ≥ 99% in decode; letture per token entro le IOPS misurate sull'NVMe; unione delle selezioni per chunk di prefill tale da tenere il throughput stimato ≥ 70% della KV piena a 1M. Le soglie vanno fissate con i dati di R0, prima di guardare i risultati | Niente tier esatto. R4 solo per Qwen4 oltre 2M, altrimenti stop |
| **GD** | Tier esatto: output bit-identico; decode a cache calda ≥ 90% della KV piena; prefill ≥ 70% a 1M; costo a freddo misurato e accettato | Si documenta il limite. R4 solo con un workload che lo richiede |

**Ciclo per ogni iterazione** (`experiments/NNN-slug/`):
1. ipotesi e card;
2. simulatore, se applicabile;
3. implementazione dietro opzione, con test bit-identico a feature spenta;
4. review del diff da parte di un agente che non conosce le conclusioni;
5. misure;
6. analisi;
7. decisione e aggiornamento di `REGISTRY.md`.

Si cambia una sola variabile per iterazione. Una linea si ferma dopo tre iterazioni senza miglioramento significativo.

---

## 7. Task

Costi in giorni di lavoro, indicativi.

### R0 — Misura del problema (circa 1 settimana)

| ID | Task | Modello | Costo | Completato quando |
|---|---|---|---|---|
| R0.1 | Dal server live: distribuzione delle lunghezze dei prompt Hermes, frequenza di `context_length_exceeded`, hit e miss della cache KV live e su disco con le loro cause, tempo di re-prefill | Sonnet 5.5 (analisi log), Haiku 5.5 (raccolta) | 0,5–1 | Tabella in `experiments/000-workload/` |
| R0.2 | Curva di scala a KV piena su Qwen4 con `ds4-bench` fino a 1M (finestra notturna): prefill e decode t/s contro contesto, `kvcache_bytes` | Haiku 5.5 | 1 | Quantificato il termine dell'indexer; fissato il riferimento di velocità |
| R0.3 | Leggere le PR upstream #1395 "FP8 KV cache" e #1397 "halve KV cache memory" | Sonnet 5.5 | 0,5 | Si sa se L0 esiste già o si sovrappone |
| R0.4 | ADR-000 confine SGF, basato sul testo del paper (§8); registro di prior art ridotto ai meccanismi usati | Fable 5.2 | 1 | Approvato da Patane; domande per il consulente elencate |
| R0.5 | Harness minimo sull'API C con logprob e snapshot di frontiera | Opus 5.5 | 3–5 | Gira su Qwen4 a 32K con KL e top-1 contro sé stesso = 0 |

### R1 — Interventi esatti (2–3 settimane)

| ID | Task | Modello | Costo | Completato quando |
|---|---|---|---|---|
| R1.1 | **Packing FP4 su V4.1**: codici FP4 più scale per righe compresse e chiavi d'indice al posto dello storage F32. Primo test: round trip bit-identico. Nota: F16 non va bene, perché FP4 con scale a potenza di due può uscire dal range **[V]** (`ds4_deepseek41_cuda.cuh:673`) | Opus 5.5, review Opus 5.5 | 5–8 | KV circa 7x più piccola; output bit-identico; candidabile upstream |
| R1.2 | **Qwen4: `ik_cache` ridotta a un ring** dopo il pooling del blocco. Prima va confermato che nessun altro percorso la legge (MTP, batched, save/load) **[I]**. Contropartita: è l'unica sorgente d'indice non ruotata | Opus 5.5 | 2–3 | −19% di KV, bit-identico |
| R1.3 | **Allocazione KV a crescita**: blocchi su richiesta, pool condiviso fra slot di `--batched-session` | Opus 5.5, design Fable 5.2 | 4–6 | N sessioni corte non pagano N × ctx; bit-identico |

### R2 — Località (1–2 settimane)

| ID | Task | Modello | Costo | Completato quando |
|---|---|---|---|---|
| R2.1 | Contatori di selezione per riga su GPU e unione per chunk di prefill (§5.2), con overhead misurato | Opus 5.5 | 3–4 | Dati raccolti su sessioni Hermes e su haystack sintetici fino a 1M (V4.1 fino a 128K) |
| R2.2 | Simulatore di cache: hit rate e letture NVMe per token contro budget; latenza di lettura casuale dell'NVMe misurata | Sonnet 5.5, analisi Fable 5.2 | 2–3 | Gate GC |

### R3 — Tier esatto (4–6 settimane)

| ID | Task | Modello | Costo | Completato quando |
|---|---|---|---|---|
| R3.1 | **L3 su Qwen4**: righe esatte su NVMe a blocchi, chiavi d'indice in RAM, cache calda guidata dai contatori, letture asincrone | Opus 5.5, disegno e debug Fable 5.2 | 15–25 | Gate GD |
| R3.2 | (parallelo, se GA lo giustifica) **Indice a due stadi** anticipato, su tutti i layer sorgente o con chiavi di blocco a un livello in più | Opus 5.5 | 5–10 | Decode e prefill più veloci a contesto lungo; proxy entro tolleranza |
| R3.3 | (parallelo) **L2 testuale per Hermes**: log completo lato server o proxy, con indice lessicale semplice (BM25, parole rare) esposto come tool | Sonnet 5.5, integrazione Opus 5.5 | 3–5 | Hermes recupera un fatto uscito dal contesto nel test di replay |
| R3.4 | L3 su V4.1, se R1.1 e GD lo rendono utile. Attenzione: l'NVMe è già conteso da `--ssd-streaming` e dalle tabelle Engram | Opus 5.5 | da stimare | — |

### R4 — Condizionale

| ID | Task | Condizione |
|---|---|---|
| R4.1 | L1 con perdita su Qwen4 oltre 2M: eviction a blocchi fra chunk, set protetto, baseline a pari memoria (testa-coda, summarize-and-compact) | Solo se GD fallisce per I/O e GA mostra un workload oltre 2M |
| R4.2 | Posizioni oltre il range addestrato: linea di ricerca separata, solo con schemi pubblicati (InfLLM, ReAttention, DCA, Self-Extend) | Solo con un workload che lo richiede |

**Tagliati rispetto alla revisione 1:**
- I7/L4 (merge con `log(count)`): su V4.1 la riga è K=V, ruotata e quantizzata FP4, quindi una media non è rappresentabile; è inoltre vicino a SGF (§8).
- T1, il bound d'errore: serviva solo a I7.
- I5 e I8 su GLM 5.3 Flash e V4 Flash, che non ci sono.
- F0.2 sulle formule di merging.
- Metà della suite.
- I sette subagent dedicati.

---

## 8. Confine con SGF e prior art

Non è un parere legale. Il paper (arXiv 2612.17084v1, SemGrav Inc., "patent pending") è stato letto per intero il 2026-12-14. Le rivendicazioni restano ignote: non è stato trovato alcun numero di domanda.

**Elementi di SGF che il progetto non implementa** (§ del paper tra parentesi):

1. Il record per entry fusa ("well"): centroide di chiave pre-rotazione, centroide di value, massa, posizione rappresentativa, contabilità di lettura e topic (§3.1).
2. Il merge globale della coppia a costo minimo, scelta per distanza fra centroidi pre-rotazione ovunque nel campo e non per adiacenza. Il costo include protezione dei well letti attivamente, merge dei pesanti per ultimi e separazione per topic (§3.1).
3. Il bias additivo sul logit di ogni entry fusa, che cresce con la sua massa (§3.1).
4. La manutenzione del campo senza eviction per recency (§3.1):
   - assorbimento con filtro dei token sink (punteggiatura, markup del template, token speciali);
   - zona "bridge" fra finestra e campo;
   - sostituzione dei well stantii;
   - rilascio di un well che monopolizza un head;
   - preferenza per il well giovane nel merge con uno vecchio;
   - codebook di topic online costruito dalle chiavi del modello.
5. Il frame di lettura fisso [0, A+S] (§3.2):
   - query fissata ad A+S;
   - banda dei well ordinata per età normalizzata;
   - spaziatura min-gap;
   - window e bridge riportati nel frame con rotazione composta dentro il grafo di decode.
6. Il layout di lettura a sei parti `[anchor][gist wells][recalled pool][bridge][window][current token]` (§3.1).
7. La memoria testuale con gate di scrittura (§3.3):
   - enunciati scelti anche per sorpresa del modello;
   - record con posizione vera, testo esatto del turno, span precedente e data;
   - versioni superate tenute come copie "retired" collegate;
   - paging RAM/disco dei record con voce d'indice in RAM.
8. Il recall a **cinque** segnali (§3.4): rarità delle parole nello store, attention del prompt sul candidato, link fra record, data, storia degli aggiornamenti. I candidati sono i record che condividono parole di contenuto col prompt.
9. La reidratazione (§3.4): ri-prefill di un record in un secondo contesto dietro il suo testo precedente originale, con KV ruotate nel frame e inserite in un pool valido per un solo turno.
10. Gli input lunghi (§3.5): split corpo/coda, store per documento, record riassuntivo di frequenza delle parole.
11. La combinazione di tutto questo (§3.6).

**Distanza dei livelli del piano da SGF:**
- **L0, L0b:** cambi di formato e allocazione, senza alcun elemento in comune.
- **L3:** righe esatte e selezione appresa dal modello stesso. Nessun merge, nessun centroide, nessuna reidratazione. SGF pagina testo, non KV.
- **L2:**
  - tiene tutto il testo senza gate di sorpresa e lo rimette nel prompt come testo, mentre SGF dichiara "nothing pasted into the prompt" e reidrata come KV;
  - l'indice resta lessicale semplice, con arte nota anteriore nella patch di Oskin (novembre 2026, MIT);
  - non si adottano la selezione a più segnali, le copie retired né lo split corpo/coda.
- **L1 (condizionale):**
  - elimina righe, mentre SGF dichiara "no recency-based eviction";
  - il set protetto ha arte nota nei sink di StreamingLLM (2023);
  - non si filtra la punteggiatura come fa SGF all'assorbimento.
- **R4.2:** solo schemi di posizione pubblicati, mai il frame a query fissata con banda per età.

**Prior art usata:**

| Meccanismo del piano | Prior art |
|---|---|
| Sink più finestra recente | StreamingLLM (2023, MIT) |
| Cache calda su storage esatto, selezione da segnali interni del modello | InfLLM (2024, MIT), EM-LLM (2024, MIT), patch Oskin (nov 2026, MIT) |
| Eviction a blocchi in prefill senza leggere l'attention (solo L1) | KeyDiff (2025), InfiniPot (2024), LaCache (2025, BSD-3) |
| Indice lessicale di parole rare | Patch Oskin (nov 2026, MIT) |
| Rimappatura posizionale (solo R4.2) | Self-Extend, DCA, InfLLM (2024), ReAttention (2024, MIT) |
| Testo come memoria a lungo termine per agenti | Observation masking, agenti a filesystem (2025) |

**Azioni:**
- ADR-000 (R0.4);
- registro di prior art limitato ai meccanismi usati;
- nessun codice senza licenza o con licenza non commerciale (ToMe, InfiniteHiP, repository senza LICENSE);
- nessun codice da reimplementazioni di SGF;
- niente del suo vocabolario (well, field, orbital, gist, bridge, anchor) in codice e documenti;
- pubblicare presto il proprio design in modo databile, con un commit pubblico sul fork;
- consulente prima di qualunque consegna a clienti.

---

## 9. Rischi

| Rischio | Segnale | Risposta |
|---|---|---|
| Il problema non esiste per il workload reale | R0.1: Hermes resta molto sotto il `--ctx` servito | Ci si ferma a R1 e L2 (gate GA) |
| Il round trip FP4 non è bit-identico | Test R1.1 rosso | Si studia dove si perde (scale, arrotondamento); altrimenti si abbandona R1.1 |
| Le selezioni non hanno località, soprattutto in prefill | R2: unione per chunk vicina alla storia intera | Niente L3; R4 solo per Qwen4 oltre 2M |
| Contesa NVMe fra tier KV, streaming degli esperti ed Engram su V4.1 | Latenze in coda nelle misure R2.2 | L3 prima su Qwen4, che non fa streaming degli esperti |
| Interazione con le nostre patch: DSpark batched, lookup drafting, loop adapter tengono snapshot di frontiera e copiano contatori di riga | Test di esattezza rossi con speculazione attiva | Ogni intervento esatto va provato anche con speculazione e loop |
| Formato dei checkpoint su disco (`--kv-disk-dir`) e ABI del payload | Sessioni salvate non ricaricabili | Nuova versione del formato, con ricostruzione per prefill dalle vecchie |
| OOM durante i run lunghi abbatte Hermes | — | Limite di memoria per i processi di test; run lunghi in finestre con il server fermo |
| Upstream lavora già sul formato (PR #1395, #1397) | R0.3 | Allinearsi o contribuire invece di duplicare |
| Upstream cambia in fretta | Conflitti a ogni rebase | Modifiche concentrate in pochi punti; rebase settimanale |

---

## 10. Ordine di esecuzione

1. R0.1 e R0.3 subito; R0.2 nella prima finestra notturna; R0.4 e R0.5 in parallelo.
2. Gate GA.
3. R1.1, R1.2, R1.3, poi gate GB. R2.1 può partire in parallelo a R1.
4. R2.2, poi gate GC.
5. R3.1, con R3.2 e R3.3 in parallelo se GA li giustifica, poi gate GD.
6. R4 solo se GD fallisce e un workload lo richiede.

**Deliverable utili anche se il progetto si ferma presto:**
- packing FP4 di V4.1, circa 7x di KV in meno, proponibile upstream;
- `ik_cache` ridotta su Qwen4;
- allocazione KV a crescita per il multi-sessione;
- harness sull'API C con logprob;
- statistiche di selezione dell'indexer, oggi non pubblicate per questi modelli;
- log testuale per Hermes.
