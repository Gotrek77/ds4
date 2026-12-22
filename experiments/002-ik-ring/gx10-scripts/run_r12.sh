#!/bin/bash
# R1.2 (fixed-KV plan): ik_cache ring gates on gx10. Stops the live ds4srv-hermes
# and always restarts it on exit. Arms: base (2eedede, payload v3), ring (ring on,
# payload v4), ringoff (same binary, DS4_QWEN4_IK_RING=0).
set -u
O=/mnt/data/ds4test/r12
BASE=/mnt/data/ds4test/wt-r12-base
RING=/mnt/data/ds4test/wt-r12
MODEL=/mnt/data/ds4/gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
PROMPT=/mnt/data/ds4test/r02/prompt_x4.txt
log() { echo "$(date -u +%FT%TZ) $*" >> $O/run.log; }
restart() { docker rm -f ds4-r12 > /dev/null 2>&1; log "restarting ds4srv-hermes"; /mnt/data/hermes-work/start-server.sh >> $O/run.log 2>&1; log "restart rc=$?"; }
run() {  # name workdir extra-env... -- ds4 args...
  local name=$1 wd=$2; shift 2
  local envs=()
  while [ "$1" != "--" ]; do envs+=(-e "$1"); shift; done; shift
  docker run --rm --name ds4-r12 --gpus all --ipc=host --network host --entrypoint= -u 1000:1000 -e HOME=/tmp \
    "${envs[@]}" --security-opt label=disable -v /mnt/data:/mnt/data -w $wd ds4-cuda:13.0.2 \
    timeout 2h "$@" > $O/$name.log 2>&1
  log "$name rc=$?"
}

log "start"
trap restart EXIT
docker stop -t 60 ds4srv-hermes >> $O/run.log 2>&1
log "live server stopped"

# Gate A: teacher-forced logits at frontiers 32769..262152 (rows % 4 = 1,2,3,0),
# restored from an in-memory payload snapshot after every frontier.
TF="--prompt-file $PROMPT --ctx-start 32769 --step-incr 32769 --ctx-max 262152 --gen-tokens 128 --teacher-forced-decode"
for arm in base ring ringoff; do
  wd=$RING; extra=(DS4_BENCH_FORCE_SNAPSHOT=1 DS4_BENCH_DECODE_LOGITS_HASH=1 DS4_BENCH_DECODE_LOGITS_DUMP=$O/tf_$arm.bin)
  [ $arm = base ] && wd=$BASE
  [ $arm = ringoff ] && extra+=(DS4_QWEN4_IK_RING=0)
  rm -f $O/tf_$arm.bin
  run tf_$arm $wd "${extra[@]}" -- ./ds4-bench -m $MODEL $TF --csv $O/tf_$arm.csv
done

# Gate B/C (server, built-in MTP on): greedy output of base, ring without a disk
# cache (B: MTP predictor caches), ring loading the base server's v3 file (C).
rm -rf $O/kv; mkdir -p $O/kv
python3 - $PROMPT $O/req.json <<'PY'
import json, sys
text = open(sys.argv[1], encoding="utf-8", errors="ignore").read()[:90000]
req = {"model": "qwen4", "temperature": 0, "max_tokens": 48,
       "messages": [{"role": "user", "content": text + "\n\nRiassumi in una frase il testo sopra."}]}
json.dump(req, open(sys.argv[2], "w"))
PY
srv() {  # name workdir [kv-dir]
  local kv=(); [ -n "${3:-}" ] && kv=(--kv-disk-dir $3 --kv-disk-space-mb 32768)
  docker run -d --name ds4-r12 --gpus all --ipc=host --network host --entrypoint= -u 1000:1000 -e HOME=/tmp \
    --security-opt label=disable -v /mnt/data:/mnt/data -w $2 ds4-cuda:13.0.2 \
    ./ds4-server -m $MODEL --host 127.0.0.1 --port 8011 --ctx 65536 --mtp "${kv[@]}" > /dev/null
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8011/v1/models > /dev/null && break; sleep 5; done
  curl -s -m 1200 http://127.0.0.1:8011/v1/chat/completions -H 'Content-Type: application/json' \
    -d @$O/req.json > $O/$1.json
  log "$1 request rc=$?"
  docker stop -t 120 ds4-r12 > /dev/null; docker logs ds4-r12 > $O/$1.log 2>&1; docker rm -f ds4-r12 > /dev/null
}
srv srv_base $BASE $O/kv
ls -la $O/kv >> $O/run.log
srv srv_ring_cold $RING
srv srv_ring $RING $O/kv
log "done"
