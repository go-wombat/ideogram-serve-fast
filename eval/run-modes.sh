#!/bin/sh
# Memory modes, text encoder precision, second GPU. FP8 transformer unless noted. Results in results/modes-<date>/.
cd "$(dirname "$0")/.."
MODEL=${MODEL:-$HOME/models/ideogram-4.6-dev}
DEV=${DEV:-ideo-dev}
OUT=results/modes-$(date +%Y%m%d-%H%M)
mkdir -p $OUT
F="^==\|^$\|CUDA Version\|Copyright\|license\|NVIDIA Deep\|By pulling\|A copy of\|governed\|terms and"
P="A vintage travel poster of a lighthouse on a rocky coast at sunset, with the words \"COASTAL DREAMS\" in bold art deco letters"
run() { # name gpu args...
  NAME=$1; GPU=$2; shift 2
  nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits -lms 200 -i $GPU > $OUT/vram-$NAME.csv &
  POLL=$!
  docker run --rm --gpus "\"device=$GPU\"" -v "$PWD:/src" -v "$MODEL:/models/ideogram-4.6-dev:ro" -w /src $DEV \
    ./target/release/ideogram-serve bench --prompt "$P" --runs 2 --seed 1 --log $OUT/bench.jsonl --out-dir $OUT/$NAME "$@" 2>&1 | grep -v "$F" | cut -c1-200
  kill $POLL
  echo "$NAME peak MiB: $(sort -t, -k3 -n $OUT/vram-$NAME.csv | tail -1)"
}
mkdir -p $OUT/minimal $OUT/fast $OUT/textfp8 $OUT/gpu1
run minimal 0 --memory minimal --sizes 512x512,1024x1024,1536x1536
run fast 0 --memory fast --sizes 512x512,1024x1024,1536x1536
run textfp8 0 --memory minimal --text-precision fp8 --sizes 1024x1024
run gpu1 1 --memory minimal --sizes 1024x1024
docker run --rm -v "$PWD:/src" -w /src $DEV ./target/release/ideogram-serve compare \
  --a $OUT/minimal/Fp8-ram34-p0-1024x1024-seed1-run0.png --b $OUT/textfp8/Fp8-ram34-p0-1024x1024-seed1-run0.png 2>/dev/null | grep psnr | tee $OUT/compare-textfp8.json
echo done $OUT
