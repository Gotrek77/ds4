# Piano R&D — KV cache a memoria fissa per DwarfStar 4

Data: 2026-12-14 · Stato: bozza da approvare · Esecuzione: dal PC di Patane con Claude CLI

Documenti di base (stessa cartella):
- `research/report/KV cache a memoria fissa.md` — report di sintesi della deep research
- `research/report/notes/*.md` — sette note di dettaglio con le fonti

---

## 1. Obiettivo e punto di partenza

**Obiettivo.** Una KV cache che occupi in RAM/GPU una quantità fissa e piccola, qualunque sia la lunghezza del contesto, e che permetta a DwarfStar 4 (ds4) di lavorare su contesti di milioni di token mantenendo l'accuratezza delle risposte e la velocità ai limiti dell'hardware. Senza usare il metodo SGF (arXiv 2612.17084, patent pending).

**Cosa dice la ricerca, in quattro punti che determinano il piano.**

1. **Nessun metodo training-free pubblicato raggiunge l'obiettivo.** I metodi a budget fisso reggono solo il retrieval di un singolo ago (InfiniPot: pot 4K, stream fino a 512K). Quelli che reggono a 1M–4M tengono tutta la KV esatta da qualche parte. Oltre il 99,9% di compressione non c'è alcun risultato positivo senza training.
2. **I modelli di ds4 non hanno una KV densa classica.** La cache è già compressa e sparsa per architettura (6–35 KB per token), con un indexer appreso che legge al più 512–2.048 righe di storia per layer. Le tecniche pensate per l'attenzione standard (AsymKV, kvpress, ecc.) non si applicano così come sono.
3. **Su uno Spark la KV della singola sessione non è il collo di bottiglia entro 1M token** (DeepSeek V4 Flash: circa 13,8 GB a 1M). Il valore di una KV fissa sta altrove:
   - andare oltre il range posizionale addestrato (1M);
   - reggere più sessioni in parallelo (`--batched-session N` prealloca N stati a contesto pieno);
   - usare i modelli con KV più pesante (Qwen: 29–34 KB/token; GLM 5.2: 95 KB/token);
   - girare su macchine più piccole.
4. **Una KV lossy non entrerà in ds4 upstream.** Le regole di `AGENT.md` vietano varianti semantiche dietro flag e drift di KV/logit. Si lavora su un fork; le sole riduzioni lossless di formato sono proponibili upstream.

**La soluzione "naive" proposta: una gerarchia, non una compressione.** "Memoria fissa" si intende per RAM e GPU; il disco può crescere.

| Livello | Cosa contiene | Dove | Crescita |
|---|---|---|---|
| L0 | Formato compatto delle righe KV (F16/FP8 al posto di F32 su CUDA) | GPU | lineare, ma 2–4x più piccola |
| L1 | KV viva a budget assoluto: set protetto + righe scelte da una policy di eviction a blocchi | GPU | **fissa** |
| L2 | Log testuale completo della sessione (inclusi output dei tool) con indice lessicale; rientra come testo | disco | lineare, circa 4 MB per 1M token |
| L3 (condizionale) | Righe KV esatte evicted, rilette da NVMe quando l'indexer le seleziona | disco | lineare |
| L4 (condizionale) | Merge locale di righe adiacenti con bias `log(count)` | GPU | fissa |

L3 e L4 si aprono solo se le misure lo giustificano (§6, gate G3 e G4).

---

## 2. Decisioni e assunzioni da confermare prima di partire

| # | Assunzione usata nel piano | Se non vale |
|---|---|---|
| A1 | È disponibile un GX10/DGX Spark (128 GB) raggiungibile via SSH dal PC, dedicabile ai benchmark per sessioni di ore | Senza hardware GB10 la traccia implementativa non parte; resta eseguibile solo la traccia teorica |
| A2 | Il lavoro vive in un **nuovo repository privato**, fork di `antirez/ds4`, non in VulkanoOS | Va deciso dove tenere codice ed esperimenti |
| A3 | Backend target: solo CUDA (`make cuda-spark`). Metal e ROCm fuori perimetro | Ogni backend in più moltiplica i kernel da toccare |
| A4 | Workload principale: agente di coding a sessione lunga (`ds4-agent` / `ds4-server`) | Cambia la composizione dei benchmark (§5) |
| A5 | Modelli in ordine: Qwen4-35B-A3B (iterazione veloce), GLM 5.3 Flash (nessuna RoPE), poi DeepSeek V4 Flash | — |
| A6 | Un consulente brevettuale viene sentito prima di qualunque consegna a clienti | Il lavoro resta ricerca interna |

**Target numerici proposti.** Sono ipotesi da fissare dopo le baseline della fase F1, non dati.

| Metrica | Target |
|---|---|
| KV viva per sessione | budget assoluto B, costante da 64K a 4M token di contesto. Valori da esplorare: equivalente di 32K, 64K, 128K token di righe |
| Accuratezza entro 1M | non inferiore alla KV piena di più di 3 punti (differenza appaiata, limite inferiore dell'intervallo al 95%) |
| Accuratezza oltre 1M | nessun calo significativo da 1M a 4M, con regola fissata prima dei run |
| Confronto a pari memoria | migliore di troncamento testa-coda e di summarize-and-compact |
| Decode | ≥ 95% dei tok/s della KV piena |
| Prefill | ≥ 85% dei tok/s della KV piena |
| Multi-turn | nessun degrado dalla prima alla ventesima domanda sullo stesso contesto |

---

## 3. Modelli Claude per tipo di task

| Modello | ID | Ruolo nel piano |
|---|---|---|
| Fable 5.2 | `claude-fable-5-2` | Teoria (derivazioni, bound), decisioni di design, disegno degli esperimenti, analisi degli errori a fine iterazione, debug difficile dei kernel, review ai gate |
| Opus 5.5 | `claude-opus-5-5` | Implementazione C/CUDA nel fork, code review di ogni modifica ai kernel, statistica dell'harness |
| Sonnet 5.5 | `claude-sonnet-5-5` | Harness Python, generatori di benchmark, analisi delle tracce, verifica delle fonti primarie, documentazione |
| Haiku 5.5 | `claude-haiku-5-5` | Lancio degli sweep, parsing di log e CSV, tabelle riassuntive, controlli di licenza e formato |

Regola pratica: il modello più capace decide e verifica, quello intermedio scrive, il più piccolo esegue e riassume. Ogni task in §7 indica il suo modello.

---

## 4. Setup sul PC

### 4.1 Repository

```
ds4-fixedkv/                      # fork di antirez/ds4 (MIT), privato
├── (sorgenti ds4, branch `main` allineato a upstream)
├── CLAUDE.md                     # regole del progetto (vedi 4.2)
├── .claude/agents/               # subagent con modello fissato (vedi 4.3)
├── research/
│   ├── report/                   # report, piano e note di dettaglio (notes/)
│   ├── prior-art/REGISTER.md     # registro: meccanismo → paper, data, commit, licenza
│   ├── theory/                   # note T1..T4 con derivazioni
│   └── decisions/                # ADR numerati, uno per decisione di design
├── harness/                      # Python: generatori, runner, scorer, statistica
├── experiments/
│   ├── REGISTRY.md               # indice di tutte le iterazioni
│   └── NNN-slug/                 # card.md, config, risultati grezzi, analisi
└── traces/                       # tracce di selezione dell'indexer e sessioni agente
```

Branch: `main` segue upstream; `fixedkv` è il branch di lavoro; `upstream/*` per le sole patch lossless proponibili ad antirez.

### 4.2 `CLAUDE.md` del nuovo repository (contenuto minimo)

- Obiettivo e target di §2, link a questo piano.
- **Regole brevettuali:** costruire solo da prior art registrata in `research/prior-art/REGISTER.md`; non leggere né importare reimplementazioni di SGF; non usare il suo vocabolario; non implementare nessuno dei sette elementi elencati in §8.
- **Regole ds4:** niente C++, test di esattezza verdi con la feature spenta (output bit-identico alla baseline), nessuna modifica ai percorsi esistenti quando il budget non è impostato.
- **Regole sperimentali:** ogni esperimento ha una card scritta prima del run; i seed di tuning sono separati da quelli di report; nessun numero entra in una decisione senza intervallo di confidenza.
- Comandi di build, test e benchmark.

### 4.3 Subagent (`.claude/agents/*.md`)

| File | `model` | Compito |
|---|---|---|
| `theorist.md` | `fable` | Derivazioni e note in `research/theory/` |
| `architect.md` | `fable` | ADR, disegno degli esperimenti, analisi di fine iterazione |
| `kernel-dev.md` | `opus` | Modifiche a `ds4.c`, `ds4_cuda.cu`, `*.cuh` |
| `reviewer.md` | `opus` | Review indipendente del diff, senza vedere le conclusioni dell'autore |
| `harness-dev.md` | `sonnet` | Codice in `harness/`, analisi delle tracce |
| `source-checker.md` | `sonnet` | Lettura dei paper e compilazione del registro di prior art |
| `runner.md` | `haiku` | Lancio di sweep via SSH, raccolta e riassunto dei risultati |

Se gli alias non vengono accettati nel frontmatter, usare gli ID completi di §3.

### 4.4 Come si lancia un task

```bash
cd ds4-fixedkv
claude --model claude-fable-5-2          # sessione interattiva per task di teoria e decisione
claude --model claude-opus-5-5           # sessione di implementazione
# dentro la sessione: /model per cambiare, oppure delegare al subagent indicato dal task
```

Prompt tipo per ogni task: «Esegui il task `<ID>` del piano `research/report/Piano R&D KV cache a memoria fissa.md`. Leggi prima il piano, il CLAUDE.md e i file di input indicati. Fermati al criterio di completamento e scrivi l'esito nel file di output.»

---

## 5. Come si misura

**Tre livelli di misura, dal più economico al più costoso.**

1. **Replay offline delle tracce** (secondi). ds4 viene strumentato per registrare, a ogni token, quali righe l'indexer seleziona. Una policy di eviction si valuta in Python senza far girare il modello: quante delle righe che l'indexer avrebbe scelto sarebbero già state eliminate (*selection miss rate*). È la metrica del ciclo interno.
2. **Proxy contro la KV piena** (minuti). Stessi input, modello con KV piena e con KV limitata: divergenza KL e accordo top-1 sul token successivo, delta di NLL sugli span di risposta, errore relativo dell'output di attention per layer. Servono a scartare le configurazioni cattive, non a scegliere fra quelle vicine.
3. **Task** (ore). Suite a haystack condiviso: un contesto lungo con molti fatti indipendenti, un prefill, uno snapshot, N domande dallo snapshot. Misura anche il riuso multi-turn della cache.

**Composizione della suite di task.**

| Blocco | Cosa misura | Fonte |
|---|---|---|
| Retrieval multi-chiave con soli distrattori, variable tracking, aggregazione | I modi di fallimento noti delle cache lossy | Generatore RULER (Apache-2.0), task `niah_multikey_2/3`, `vt`, `cwe`, `fwe` |
| Aghi senza sovrapposizione lessicale con la domanda | Che il recupero non sia un semplice match di parole | Item originali, metodo NoLiMa (i dati NoLiMa non sono usabili commercialmente) |
| Contesti fino a 10M token | Scala | BABILong |
| Documenti e repository reali | Realismo | LongBench v2 (MIT), LongCodeBench |
| Replay di sessioni agente reali con domande-sonda | Il workload vero | Tracce proprie da `ds4-server --trace` |

**Statistica.** Confronto appaiato per item contro la KV piena; bootstrap a cluster sugli haystack (almeno 20–30 haystack distinti per fascia di lunghezza); decoding greedy; margine di non inferiorità e regola di arresto scritti nella card prima del run; seed di tuning separati da quelli del report finale.

**Baseline obbligatorie a pari memoria:** troncamento testa-coda; summarize-and-compact (quello che `ds4-agent` fa già); sink più finestra recente.

---

## 6. Fasi, gate e criteri di arresto

```
F0 Fondamenta ──► F1 Harness e baseline ──► G1
                         │
        ┌────────────────┴────────────────┐
   Traccia T (teoria)              Traccia I (implementazione)
   T1 T2 T3 T4  ◄── alimenta ──►   I0 I1 I2 ──► G2 ──► ciclo ricorsivo (§6.2) ──► G3 ──► I5 I6 I7 ──► G4 ──► I8
```

### 6.1 Gate

| Gate | Condizione per proseguire | Se fallisce |
|---|---|---|
| G1 | Baseline a KV piena misurate su tutti e tre i modelli; rumore run-to-run noto; harness validato | Non si procede: senza baseline nessun confronto è valido |
| G2 | Il replay offline mostra almeno una policy con selection miss rate basso a budget ≤ 128K token su tracce reali | La KV fissa pura non è praticabile su questi modelli: si passa direttamente a L2 + L3 (testo e KV esatta su disco) |
| G3 | L1 + L2 raggiungono i target di accuratezza entro 1M | Si aprono I6 (L3) e I7 (L4), in quest'ordine |
| G4 | Target raggiunti oltre 1M e in multi-turn | Si documenta il limite raggiunto e si decide se ridurre l'ambizione (es. 2M al posto di 4M) |

### 6.2 Ciclo ricorsivo (test → fix → enhancement)

Ogni iterazione è una cartella `experiments/NNN-slug/` e segue sempre gli stessi sette passi.

| Passo | Cosa si fa | Modello |
|---|---|---|
| 1. Ipotesi | Card con: ipotesi, modifica, metrica, soglia di successo, cosa si farà in caso di successo o fallimento | Fable 5.2 (`architect`) |
| 2. Replay offline | La modifica viene provata sulle tracce; se il miss rate non migliora, l'iterazione si chiude qui | Sonnet 5.5 (`harness-dev`) |
| 3. Implementazione | Modifica nel fork, dietro opzione, con test di esattezza a feature spenta | Opus 5.5 (`kernel-dev`) |
| 4. Review | Diff rivisto da un agente che non conosce le conclusioni dell'autore | Opus 5.5 (`reviewer`) |
| 5. Proxy e task | Sweep sul GX10: prima i proxy, poi i task solo per le configurazioni che passano | Haiku 5.5 (`runner`) |
| 6. Analisi degli errori | Per ogni item perso: la riga serviva ed era stata eliminata, oppure c'era e il modello non l'ha usata? | Fable 5.2 (`architect`) |
| 7. Decisione | Tenere, correggere o scartare; aggiornare `REGISTRY.md`; se emerge una domanda teorica, aprire una nota nella traccia T | Fable 5.2 (`architect`) |

**Regole del ciclo.**
- Una sola variabile cambiata per iterazione.
- Il passo 6 alimenta la teoria: ogni classe di errore ricorrente diventa una domanda per T1–T4, e ogni risultato teorico diventa una card.
- Arresto di una linea dopo tre iterazioni consecutive senza miglioramento significativo sulla metrica della card.
- Ogni cinque iterazioni: riesame con Fable 5.2 di tutto il registro, per decidere se cambiare direzione.

---

## 7. Task

### F0 — Fondamenta

| ID | Task | Modello | Output | Completato quando |
|---|---|---|---|---|
| F0.1 | Creare il fork, la struttura di §4, `CLAUDE.md` e i subagent | Sonnet 5.5 | Repository pronto | `make cuda-spark` e `make test` passano sul GX10 |
| F0.2 | **Verificare sulle fonti primarie** tutte le affermazioni marcate come non verificate nel report (arxiv.org era bloccato durante la ricerca): formule dei metodi di merging, InfiniPot, LaCache, KeyDiff, Oskin, benchmark di Bayreuth | Sonnet 5.5 (`source-checker`) | `research/prior-art/REGISTER.md` con paper, data, versione, licenza del codice | Ogni meccanismo che il piano intende usare ha una riga con fonte letta direttamente |
| F0.3 | Leggere le PR aperte di ds4 sul formato della KV (#1395, #1397) e lo stato di upstream | Sonnet 5.5 | Nota in `research/decisions/` | Si sa se L0 esiste già upstream |
| F0.4 | Registro di design e regole brevettuali; elenco dei sette elementi da non implementare (§8) | Fable 5.2 | `research/decisions/ADR-000-freedom-to-operate.md` | Approvato da Patane; domande per il consulente elencate |

### F1 — Harness e baseline

| ID | Task | Modello | Output | Completato quando |
|---|---|---|---|---|
| F1.1 | Runner contro `ds4-server` (API OpenAI-compatibile): prefill, snapshot, N domande, raccolta di logprob e tempi | Sonnet 5.5 | `harness/runner/` | Gira end-to-end su Qwen4-35B a 32K |
| F1.2 | Generatore a haystack condiviso con i blocchi di §5, inclusi gli item senza sovrapposizione lessicale | Sonnet 5.5 | `harness/gen/` | Genera contesti da 32K a 4M con seed fissati |
| F1.3 | Scorer e statistica: differenze appaiate, bootstrap a cluster, non inferiorità | Opus 5.5 | `harness/stats/` | Test unitari su dati sintetici con effetto noto |
| F1.4 | Misure di base: byte per token reali (`ds4-bench`), prefill/decode per lunghezza, rumore run-to-run, latenza di lettura casuale dell'NVMe | Haiku 5.5 (`runner`) | `experiments/000-baseline/` | Tabella per i tre modelli |
| F1.5 | Baseline a KV piena e baseline a pari memoria (testa-coda, summarize-and-compact) sulla suite | Haiku 5.5 lancia, Fable 5.2 valida | `experiments/001-baselines/` | Gate G1 |

### Traccia T — Teoria

Ogni nota contiene: enunciato, derivazione, previsione verificabile, esperimento che la verifica.

| ID | Domanda | Modello | Alimenta |
|---|---|---|---|
| T1 | **Bound d'errore.** Quanto cambia l'output di attention se un gruppo di righe viene eliminato o sostituito da una sola? Da riformulare per le tre geometrie reali: riga K=V condivisa fra 64–128 head (DeepSeek), latente MLA (GLM), GQA a blocchi da 4 token (Qwen) | Fable 5.2 (`theorist`) | Scelta dello score di eviction; I7 |
| T2 | **Cache limitata e indexer appreso.** Quale frazione delle righe viene mai selezionata dal top-k? Con quale località temporale? Lo score accumulato dell'indexer è uno stimatore valido dell'importanza futura con domande non ancora note? Collegamento con la teoria del caching (LRU/LFU, working set) | Fable 5.2 (`theorist`) | I2, policy di I3, fattibilità di I6 |
| T3 | **Posizioni oltre il range addestrato.** Costo della rimappatura per ogni famiglia: rotazione delta per chiavi già ruotate (DeepSeek, Qwen), rotazione in lettura (GLM 5.2), nessuna posizione (GLM 5.3 Flash) | Fable 5.2 (`theorist`) | I5 |
| T4 | **Modello della gerarchia.** Dato un budget di RAM, come dividerlo fra set protetto, righe trattenute e chiavi di indice? Quando conviene rileggere testo (L2) e quando KV esatta da disco (L3), in funzione delle velocità di prefill e di NVMe misurate | Fable 5.2 (`theorist`) | Dimensionamento di L1–L3 |

T2 parte subito dopo I1, perché ha bisogno delle tracce. T1 e T3 possono partire in parallelo a F1.

### Traccia I — Implementazione

| ID | Task | Modello | Completato quando |
|---|---|---|---|
| I0 | **L0, formato compatto.** Se non già upstream: righe compresse in F16 (poi FP8 dove il contenuto è già quantizzato) su CUDA | Opus 5.5 (`kernel-dev`), review Opus 5.5 | Logit entro la tolleranza dei test esistenti; memoria dimezzata; candidabile come PR upstream |
| I1 | **Strumentazione.** Opzione diagnostica che registra per ogni token e layer le righe selezionate dall'indexer e i loro score | Opus 5.5 (`kernel-dev`) | Tracce raccolte su sessioni agente reali e sulla suite, per i tre modelli; overhead misurato |
| I2 | **Replay offline.** Simulatore in Python di policy di eviction sulle tracce: recency, frequenza di selezione, score accumulato, diversità delle chiavi (stile KeyDiff), pattern a scala (stile LaCache), combinazioni | Sonnet 5.5 (`harness-dev`), analisi Fable 5.2 | Classifica delle policy per budget; gate G2 |
| I3 | **L1 su Qwen4-35B-A3B.** Indirezione slot→posizione, budget assoluto, eviction a blocchi fra un chunk di prefill e il successivo, set protetto (system prompt, finestra recente). Il prefill intra-chunk resta invariato | Opus 5.5 (`kernel-dev`), debug Fable 5.2 | Feature spenta: output bit-identico. Feature accesa: memoria costante verificata con `ds4-bench` fino a 4M |
| I4 | **L2, log testuale.** Log completo della sessione incluso l'output dei tool, indice lessicale (parole rare, BM25), strumento per l'agente che rilegge un intervallo come testo | Sonnet 5.5 (`harness-dev`) per l'indice, Opus 5.5 per l'integrazione in `ds4_agent.c` | L'agente recupera un fatto evicted da L1 tramite L2 nel test di replay |
| — | **Ciclo ricorsivo di §6.2** su L1 + L2, fino al gate G3 | vedi §6.2 | Gate G3 |
| I5 | **Posizioni oltre 1M.** Implementare lo schema scelto in T3, a partire da GLM 5.3 Flash (nessuna RoPE: controllo naturale) | Opus 5.5 (`kernel-dev`) | Stream a 4M senza degrado attribuibile alle posizioni rispetto al controllo |
| I6 | **L3, KV esatta su NVMe** (solo se G3 fallisce e T2 mostra località sufficiente). Righe evicted scritte a blocchi su disco, chiavi di indice compatte in RAM, rilettura asincrona quando selezionate | Opus 5.5 (`kernel-dev`), disegno Fable 5.2 | Decode entro il target con cache calda; costo a cache fredda misurato |
| I7 | **L4, merge locale** (solo se resta un gap misurato). Merge di righe adiacenti con bias `log(count)` limitato, secondo T1 | Opus 5.5 (`kernel-dev`) | Migliora L1 a pari budget con intervallo che esclude lo zero |
| I8 | **Porting e consolidamento.** GLM 5.3 Flash e DeepSeek V4 Flash (compressori non riavvolgibili: si toccano solo righe già emesse); `--batched-session`; documentazione | Opus 5.5, review finale Fable 5.2 | Gate G4 sui tre modelli; rapporto finale |

---

## 8. Confine con SGF e prior art

Non è un parere legale. Le rivendicazioni di SGF sono ignote: non è stato trovato alcun numero di domanda.

**Elementi che appaiono specifici di SGF e che il progetto non implementa:**
1. record unitario con centroide di chiave pre-rotazione, centroide di value, massa e posizione rappresentativa;
2. merge globale della coppia più vicina fra centroidi pre-rotazione;
3. frame di lettura fisso con mappa di età e spaziatura minima;
4. layout di lettura a sei parti;
5. enunciati testuali selezionati per sorpresa del modello, con recupero a quattro segnali;
6. reidratazione per ri-prefill in un secondo contesto verso un pool KV valido per un turno;
7. la combinazione di tutto questo.

**Su cosa si costruisce, con data di pubblicazione anteriore:**

| Meccanismo del piano | Prior art |
|---|---|
| Sink più finestra recente, posizioni interne alla cache | StreamingLLM (2023, MIT) |
| Budget assoluto con compattazione ripetuta | InfiniPot (2024), LaCache (2025, BSD-3) |
| Eviction a blocchi in prefill senza leggere l'attention | KeyDiff (2025) |
| Rimappatura delle posizioni entro il range addestrato | Self-Extend, DCA, InfLLM (2024), ReAttention (2024, MIT) |
| Indice lessicale di parole rare, rilettura di KV lontane | Patch Oskin per llama.cpp (nov 2026, MIT) |
| Bias `log(count)` per entry fuse (solo I7) | ToMe (2022, solo l'idea: codice CC-BY-NC), KeepKV, AsymKV (2025, Apache-2.0) |
| Testo come memoria a lungo termine per agenti | Observation masking, agenti a filesystem (2025) |

L2 differisce da SGF per costruzione: conserva tutto il testo senza selezione, e lo riporta come testo nel prompt, non come KV.

**Azioni:** registro di prior art (F0.2), ADR (F0.4), nessun codice senza licenza o con licenza non commerciale (ToMe, InfiniteHiP, repository senza file LICENSE), consulente prima di consegne a clienti.

---

## 9. Rischi

| Rischio | Segnale | Risposta |
|---|---|---|
| L'obiettivo pieno non è raggiungibile senza training | G2 o G3 falliscono | Il piano degrada in modo utile: L0 + L2 + L3 danno comunque RAM fissa con disco lineare |
| L'indexer seleziona righe senza località | T2: selezioni quasi uniformi sulla storia | L1 non può funzionare; si punta su L3 con letture a blocchi, oppure si riduce il target di contesto |
| Il prefill batch assume righe contigue | Test di esattezza rossi in I3 | Eviction solo fra chunk, mai dentro; è già la scelta di base |
| Upstream cambia in fretta (ds4 è beta) | Conflitti a ogni rebase | Modifiche concentrate in pochi punti; rebase settimanale; tracce e harness indipendenti dal codice |
| Overfitting sulla suite | Guadagni che spariscono sui seed di report | Seed separati, item originali, replay di sessioni reali come verifica finale |
| I proxy non predicono i task | Correlazione proxy-task bassa nei dati di F1.5 | I proxy restano solo filtro negativo; più peso al replay offline |
| Costo dei run a 1M–4M | Un prefill da 4M dura oltre un'ora sullo Spark | Haystack condivisi, snapshot riusati, lunghezze massime solo ai gate |

---

## 10. Ordine di esecuzione consigliato

1. F0.1, F0.3, F0.4 → poi F0.2 in background.
2. F1.1–F1.4, con T1 e T3 in parallelo.
3. F1.5 → gate G1.
4. I0 e I1 → T2 e I2 → gate G2.
5. I3 e I4 → ciclo ricorsivo → gate G3.
6. I5; se servono, I6 e poi I7 → gate G4.
7. I8 e rapporto finale.

Deliverable intermedi utili anche se il progetto si ferma prima: L0 (memoria dimezzata, proponibile upstream), l'harness di valutazione a contesto lungo per ds4, il log lossless per l'agente, e le statistiche di selezione dell'indexer, che oggi non risultano pubblicate per nessuno di questi modelli.
