#!/bin/sh
# Whole-process VRAM (nvidia-smi, 100 ms polling) and timings, one process per configuration, with the runtime image.
# Usage: eval/run-vram.sh IMAGE MODEL_DIR GPU
IMAGE=${1:-ideogram-serve:0.1.0}; MODEL=${2:-$HOME/models/ideogram-4.6-dev}; GPU=${3:-0}
cd "$(dirname "$0")/.."
OUT=results/vram-$(date +%Y%m%d-%H%M)
mkdir -p $OUT
P="A vintage travel poster of a lighthouse on a rocky coast at sunset, with the words \"COASTAL DREAMS\" in bold art deco letters"
for CFG in "stream 512x512" "stream 1024x1024" "stream 1536x1536" "gpu 512x512" "gpu 1024x1024"; do
  set -- $CFG
  NAME=$1-$2
  nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits -lms 100 -i $GPU > $OUT/vram-$NAME.csv &
  POLL=$!
  docker run --rm --gpus "\"device=$GPU\"" -v "$MODEL:/models/ideogram-4.6-dev:ro" -v "$PWD/$OUT:/out" $IMAGE \
    bench --memory $1 --sizes $2 --runs 2 --seed 1 --prompt "$P" --log /out/bench.jsonl --out-dir /out >/dev/null 2>&1
  kill $POLL
  echo "$NAME peak MiB: $(cut -d, -f3 $OUT/vram-$NAME.csv | sort -n | tail -1)" | tee -a $OUT/peaks.txt
done
echo done $OUT
