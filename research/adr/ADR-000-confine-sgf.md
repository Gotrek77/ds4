# ADR-000 — Confine con SGF (SemGrav)

- **Stato:** proposta, in attesa di approvazione di Patanè.
- **Data:** 2026-12-16.
- **Non è un parere legale.** Le domande per il consulente sono in fondo.

## Contesto

SemGrav ha pubblicato SGF (arXiv 2612.17084v1, "patent pending"): una KV cache a memoria fissa per agenti, basata su entry fuse, frame di lettura fisso, memoria testuale e reidratazione. Il paper è stato letto per intero il 2026-12-14. Le rivendicazioni non si conoscono: non è stato trovato alcun numero di domanda, quindi non si conosce nemmeno la data di priorità. Il nostro piano R&D (`research/report/Piano R&D KV cache a memoria fissa.md`) affronta lo stesso problema. Prima di scrivere codice serve un confine scritto e databile.

L'elenco dei meccanismi di SGF, con i riferimenti al paragrafo del paper, è nel §8 del piano. Questo ADR non lo ripete: decide cosa farne.

## Decisione

1. **Non si implementa nessuno dei meccanismi da 1 a 11 del §8 del piano**, né da soli né combinati. In particolare:
   - nessun merge di righe KV;
   - nessun centroide e nessun bias sul logit dipendente dalla massa;
   - nessun frame di lettura a query fissata;
   - nessun gate di scrittura per sorpresa;
   - nessuna reidratazione di testo in KV;
   - nessun recall a più segnali.
2. **Ogni meccanismo che usiamo deve avere un'anteriorità pubblicata e datata, con licenza permissiva**, scritta nel registro qui sotto prima di scrivere il codice. Un meccanismo senza voce nel registro non si implementa.
3. **Si parte dai livelli esatti:**
   - L0 e L0b: formato e allocazione;
   - L3: tier esatto su NVMe con la selezione dell'indexer del modello stesso.

   Non contengono nessun elemento di SGF. L1, che elimina righe e quindi perde informazione, e R4.2, che rimappa le posizioni, restano condizionali e possono usare solo i meccanismi del registro.
4. **L2, la memoria testuale per Hermes:**
   - tiene tutto il testo, senza gate;
   - lo rimette nel prompt come testo;
   - usa un indice lessicale semplice (patch Oskin).

   Niente selezione a più segnali, niente copie "retired", niente split corpo/coda.
5. **Igiene:**
   - **codice:** nessuna riga da reimplementazioni di SGF né da repository senza LICENSE o con licenza non commerciale (ToMe CC-BY-NC, InfiniteHiP FSL, H2O, CaM, CacheGen, CacheBlend, LESS, InfiniPot-V);
   - **nomi:** nessun termine del vocabolario SGF (well, field, orbital, gist, bridge, anchor) in codice, commenti, nomi di opzioni e documenti di design. Fanno eccezione questo ADR e il §8 del piano, che servono a delimitarlo.
6. **Datazione:** questo ADR e il piano vanno pubblicati con un commit sul fork pubblico `Gotrek77/ds4` prima del primo commit di codice di R1. In questo modo il nostro design ha una data verificabile.
7. **Consulente:** nessuna consegna a clienti di una funzione del piano senza un parere sulle domande qui sotto.

## Registro di prior art (solo i meccanismi usati)

| Meccanismo | Livello del piano | Prior art | Licenza del codice | Data |
|---|---|---|---|---|
| Storage stretto esatto della KV (rappresentazione già arrotondata, caricamento dei formati vecchi) | L0 (R1.1) | antirez/ds4 PR #1397; KIVI per la quantizzazione per canale e per token | MIT, MIT | 2026-12, 2024 |
| Allocazione KV a blocchi su richiesta, pool condiviso fra sessioni | L0b (R1.3) | PagedAttention, vLLM | Apache-2.0 | 2023 |
| Indexer sparso appreso dal modello (top-k di blocchi) | L3 (selezione) | DeepSeek V3.2 e V4 (DSA), già nel modello e in ds4 | MIT (ds4) | 2025 |
| Cache calda di blocchi su storage esatto, selezione da segnali interni del modello | L3 | InfLLM; EM-LLM; patch Oskin (arXiv 2611.10141) | MIT, MIT, MIT | 2024, 2024, 2026-11 |
| Sink iniziali e finestra recente | L1 | StreamingLLM | MIT | 2023 |
| Eviction a blocchi in prefill senza leggere l'attention | L1 | KeyDiff (arXiv 2504.15364); InfiniPot (arXiv 2410.01518); LaCache | codice di riferimento in kvpress, Apache-2.0; nessun codice; BSD-3 | 2025, 2024, 2025 |
| Indice lessicale di parole rare sul testo della sessione | L2 | patch Oskin | MIT | 2026-11 |
| Testo come memoria a lungo termine, rimesso nel prompt | L2 | observation masking, agenti a filesystem | — | 2025 |
| Rimappatura posizionale oltre il range | R4.2 | Self-Extend; DCA (ChunkLlama); ReAttention | MIT, Apache-2.0, MIT | 2024, 2024, 2024 |

Fonti, licenze verificate e link: `research/report/notes/open_code_and_sgf_boundary.md`, sezione A1.

## Conseguenze

- Il piano perde l'unica strada di compressione con perdita sotto i 2M token che somiglia a SGF, cioè il merge. È una scelta voluta, e il merge era già stato escluso nella revisione del 14/12.
- Ogni nuova idea passa da questo registro: se non trova un'anteriorità datata e con licenza permissiva, non si fa.
- Le anteriorità del 2026 (patch Oskin) potrebbero essere successive alla data di priorità di SGF. Vanno trattate come più deboli finché la data non è nota.

## Domande per il consulente

1. **Priorità e copertura:** ricerca su Espacenet, Patentscope e USPTO per richiedente "SemGrav" e inventore "Curtis Siemens"; data di priorità; esistenza di una domanda EP, PCT o italiana. Serve un monitoraggio mensile.
2. **Anteriorità:** le voci del registro precedenti alla priorità bastano a coprire L3 e L1 così come sono definiti? Una rivendicazione su "KV a memoria fissa per agenti" potrebbe prendere L3 anche senza merge?
3. **Licenze e brevetti:** MIT e BSD non concedono brevetti. Che rischio c'è nell'implementare metodi pubblicati da università o aziende (InfLLM, KeyDiff/Qualcomm, LaCache) in un prodotto commerciale su dispositivo?
4. **Lettura del paper:** chi nel team può leggere il materiale SGF? Serve una politica di clean room, pur sapendo che contro un brevetto non vale l'invenzione indipendente?
5. **Notice del firmware:** quali notice di licenza devono esserci nell'immagine distribuita (Apache-2.0 richiede il NOTICE e la marcatura dei file modificati)?
6. **Datazione:** un commit pubblico su GitHub basta come prova di data per l'anteriorità, o serve altro (deposito, pubblicazione)?
