#!/bin/sh
# FP8 vs BF16 transformer, same prompts and seed, 1024x1024, GPU 0. Results in results/quality-<date>/.
set -e
cd "$(dirname "$0")/.."
MODEL=${MODEL:-$HOME/models/ideogram-4.6-dev}
DEV=${DEV:-ideo-dev}
OUT=results/quality-$(date +%Y%m%d-%H%M)
mkdir -p $OUT
cp eval/prompts.txt $OUT/
docker run --rm -v "$PWD:/src" -v ideo-cargo:/usr/local/cargo/registry -w /src $DEV cargo build --release 2>&1 | tail -1
for DIT in fp8 bf16; do
  nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits -lms 200 -i 0 > $OUT/vram-$DIT.csv &
  POLL=$!
  docker run --rm --gpus "\"device=0\"" -v "$PWD:/src" -v "$MODEL:/models/ideogram-4.6-dev:ro" -w /src $DEV \
    ./target/release/ideogram-serve bench --precision $DIT --prompts eval/prompts.txt --sizes 1024x1024 --runs 1 --seed 1 \
    --log $OUT/bench.jsonl --out-dir $OUT 2>&1 | grep -v "^==\|^$\|CUDA Version\|Copyright\|license\|NVIDIA Deep\|By pulling\|A copy of\|governed\|terms and"
  kill $POLL
  echo "$DIT peak MiB: $(sort -t, -k3 -n $OUT/vram-$DIT.csv | tail -1)"
done
for P in 0 1 2 3 4 5; do
  docker run --rm -v "$PWD:/src" -w /src $DEV ./target/release/ideogram-serve compare \
    --a $OUT/fp8-stream-p$P-1024x1024-seed1-run0.png --b $OUT/bf16-stream-p$P-1024x1024-seed1-run0.png 2>/dev/null | grep psnr >> $OUT/compare.jsonl
done
cat $OUT/compare.jsonl
echo done $OUT
