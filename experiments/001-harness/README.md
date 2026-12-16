# 001 — Harness di confronto dei logit (R0.5)

Data: 2026-12-16. Gate: **superato**.

## Uso

Ogni arm è un run di `ds4-bench` sullo stesso prompt, con decode teacher-forced e dump dei logit per passo:

```sh
DS4_BENCH_DECODE_LOGITS_HASH=1 DS4_BENCH_DECODE_LOGITS_DUMP=$OUT/a.bin \
  ./ds4-bench -m $MODEL --prompt-file $PROMPT \
    --ctx-start 32768 --ctx-max 32768 --gen-tokens 128 --teacher-forced-decode --csv $OUT/a.csv
python3 gguf-tools/quality-testing/compare_decode_logits.py $OUT/a.bin $OUT/b.bin --vocab 248320 [--require-identical]
```

- **Dimensioni:** ogni passo scrive un'intera riga di logit float32, cioè 0,99 MB per passo con il vocabolario di Qwen4 (248 320).
- **Accodamento:** il file di dump viene accodato, non sovrascritto. Va cancellato prima di ogni run, e con più frontiere contiene i passi di tutte.
- **Speculazione:** il dump è disattivato con la speculazione (DSpark o MTP nel bench).
- **Prima posizione:** il dump parte dalla distribuzione dopo il primo token forzato. La distribuzione della frontiera si ottiene con `--dump-frontier-logits-dir`.

## Gate: Qwen4 a 32K contro sé stesso

Build `wt-q4moe2` (72d6bae) sul gx10, con il server live acceso. Prompt `promessi_sposi` ripetuto 4 volte, 128 token forzati.

| Metrica | Valore |
|---|---|
| Passi bit-identici | 128 / 128 (anche gli hash FNV su stderr coincidono) |
| Top-1 | 100% |
| KL medio, p99, massimo | 0, 0, 0 |
| Controllo: +0,01 su 1000 logit di un passo | `identical_rows=127`, KL massimo 9,7e-6, exit 1 con `--require-identical` |
| Velocità | prefill 1944 t/s, decode 37 t/s |
