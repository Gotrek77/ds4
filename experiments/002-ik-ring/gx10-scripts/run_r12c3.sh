#!/bin/bash
# R1.2 gate C3: a v3 checkpoint with tokens % 4 = 3 (base server, trim 1, no align)
# loads identically in the base server (full ik) and the ring server (skip + tail).
set -u
O=/mnt/data/ds4test/r12/c3
BASE=/mnt/data/ds4test/wt-r12-base
RING=/mnt/data/ds4test/wt-r12
MODEL=/mnt/data/ds4/gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
REQ=/mnt/data/ds4test/r12/req.json
mkdir -p $O; : > $O/run.log
log() { echo "$(date -u +%FT%TZ) $*" >> $O/run.log; }
restart() { docker rm -f ds4-r12 > /dev/null 2>&1; log "restarting ds4srv-hermes"; /mnt/data/hermes-work/start-server.sh >> $O/run.log 2>&1; log "restart rc=$?"; }
srv() {  # name workdir kv-dir
  docker run -d --name ds4-r12 --gpus all --ipc=host --network host --entrypoint= -u 1000:1000 -e HOME=/tmp \
    --security-opt label=disable -v /mnt/data:/mnt/data -w $2 ds4-cuda:13.0.2 \
    ./ds4-server -m $MODEL --host 127.0.0.1 --port 8011 --ctx 65536 --mtp --kv-disk-dir $3 --kv-disk-space-mb 32768 \
    --kv-cache-boundary-trim-tokens 1 --kv-cache-boundary-align-tokens 0 > /dev/null
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8011/v1/models > /dev/null && break; sleep 5; done
  curl -s -m 1200 http://127.0.0.1:8011/v1/chat/completions -H 'Content-Type: application/json' -d @$REQ > $O/$1.json
  log "$1 rc=$?"
  docker stop -t 120 ds4-r12 > /dev/null; docker logs ds4-r12 > $O/$1.log 2>&1; docker rm -f ds4-r12 > /dev/null
}
log start
trap restart EXIT
docker stop -t 60 ds4srv-hermes >> $O/run.log 2>&1
rm -rf $O/kv0; mkdir -p $O/kv0
srv write $BASE $O/kv0
# keep only the cold checkpoint (shorter than the prompt, so it can hit)
for f in $O/kv0/*.kv; do python3 -c "import struct,sys; b=open(sys.argv[1],'rb').read(48); print(sys.argv[1], struct.unpack_from('<I',b,8)[0], b[5])" $f; done >> $O/run.log
for arm in base ring; do
  rm -rf $O/kv_$arm; mkdir -p $O/kv_$arm
  for f in $O/kv0/*.kv; do [ "$(python3 -c "import sys; print(open(sys.argv[1],'rb').read(6)[5])" $f)" = 1 ] && cp $f $O/kv_$arm/; done
  wd=$BASE; [ $arm = ring ] && wd=$RING
  srv hit_$arm $wd $O/kv_$arm
done
log done
