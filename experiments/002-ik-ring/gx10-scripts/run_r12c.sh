#!/bin/bash
# R1.2 gate C2: real v3 Hermes checkpoints with tokens % 4 != 0 load identically
# in the base server (full v3 ik) and the ring server (skip + tail rows).
set -u
O=/mnt/data/ds4test/r12/c2
BASE=/mnt/data/ds4test/wt-r12-base
RING=/mnt/data/ds4test/wt-r12
MODEL=/mnt/data/ds4/gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
SRC=/mnt/data/hermes-work/kv-qwen4
FILES="9c8da22069c7714309a260ea3f8018a4da000156 cf2338f9a1263b6f2f2a2182fe6e32cba4105597"
mkdir -p $O; : > $O/run.log
log() { echo "$(date -u +%FT%TZ) $*" >> $O/run.log; }
restart() { docker rm -f ds4-r12 > /dev/null 2>&1; log "restarting ds4srv-hermes"; /mnt/data/hermes-work/start-server.sh >> $O/run.log 2>&1; log "restart rc=$?"; }
log start
trap restart EXIT
docker stop -t 60 ds4srv-hermes >> $O/run.log 2>&1
for arm in base ring; do
  wd=$BASE; [ $arm = ring ] && wd=$RING
  for f in $FILES; do
    kv=$O/kv_${arm}_$f; rm -rf $kv; mkdir -p $kv; cp $SRC/$f.kv $kv/   # private copy: a hit rewrites the header
    python3 - $kv/$f.kv $O/req_$f.json <<'PY'
import json, struct, sys
b = open(sys.argv[1], "rb").read()
tb = struct.unpack_from("<I", b, 48)[0]
text = b[52:52 + tb].decode("utf-8")
json.dump({"prompt": text + "\n", "temperature": 0, "max_tokens": 32}, open(sys.argv[2], "w"))
PY
    docker run -d --name ds4-r12 --gpus all --ipc=host --network host --entrypoint= -u 1000:1000 -e HOME=/tmp \
      --security-opt label=disable -v /mnt/data:/mnt/data -w $wd ds4-cuda:13.0.2 \
      ./ds4-server -m $MODEL --host 127.0.0.1 --port 8011 --ctx 100000 --mtp \
      --kv-disk-dir $kv --kv-disk-space-mb 32768 > /dev/null
    for i in $(seq 1 120); do curl -sf http://127.0.0.1:8011/v1/models > /dev/null && break; sleep 5; done
    curl -s -m 600 http://127.0.0.1:8011/v1/completions -H 'Content-Type: application/json' \
      -d @$O/req_$f.json > $O/${arm}_$f.json
    log "$arm $f rc=$?"
    docker stop -t 120 ds4-r12 > /dev/null; docker logs ds4-r12 > $O/${arm}_$f.log 2>&1; docker rm -f ds4-r12 > /dev/null
  done
done
log done
