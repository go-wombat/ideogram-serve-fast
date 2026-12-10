#!/bin/sh
# Whole-process VRAM (nvidia-smi, 100 ms polling) and timings for each memory mode, one process per configuration,
# with the image docker/compose.yaml builds. Results in results/vram-<date>/.
# Usage: [MODES="minimal fast"] eval/run-vram.sh [IMAGE] [MODEL_DIR] [GPU]
IMAGE=${1:-wombat/ideogram-serve-fast:current}; MODEL=${2:-$HOME/models/ideogram-4.6-dev}; GPU=${3:-0}
cd "$(dirname "$0")/.."
OUT=results/vram-$(date +%Y%m%d-%H%M)
mkdir -p $OUT
P="A vintage travel poster of a lighthouse on a rocky coast at sunset, with the words \"COASTAL DREAMS\" in bold art deco letters"
for MODE in ${MODES:-minimal balanced fast}; do
  for SIZE in 512x512 1024x1024 2048x2048; do
    NAME=$MODE-$SIZE
    nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits -lms 100 -i $GPU > $OUT/vram-$NAME.csv &
    POLL=$!
    docker run --rm --gpus "\"device=$GPU\"" -v "$MODEL:/models/ideogram-4.6-dev:ro" -v "$PWD/$OUT:/out" \
      -e IDEOGRAM_MEMORY=$MODE $IMAGE \
      bench --sizes $SIZE --runs 2 --seed 1 --prompt "$P" --log /out/bench.jsonl --out-dir /out >/dev/null 2>$OUT/log-$NAME.txt
    kill $POLL
    echo "$NAME peak MiB: $(cut -d, -f3 $OUT/vram-$NAME.csv | sort -n | tail -1)" | tee -a $OUT/peaks.txt
  done
done
echo done $OUT
