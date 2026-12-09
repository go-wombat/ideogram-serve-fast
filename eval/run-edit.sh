#!/bin/sh
# Edit mode: reference image + instruction, FP8 transformer streamed, GPU 0. Results in results/edit-<date>/.
cd "$(dirname "$0")/.."
MODEL=${MODEL:-$HOME/models/ideogram-4.6-dev}
DEV=${DEV:-ideo-dev}
OUT=results/edit-$(date +%Y%m%d-%H%M)
mkdir -p $OUT
# The reference to edit: a 1024x1024 image (default: the fox from a run-quality.sh run).
REF=${REF:-$(ls results/quality-*/fp8-stream-p3-1024x1024-seed1-run0.png | tail -1)}
cp $REF $OUT/reference.png
F="^==\|^$\|CUDA Version\|Copyright\|license\|NVIDIA Deep\|By pulling\|A copy of\|governed\|terms and"
docker run --rm -v "$PWD:/src" -v ideo-cargo:/usr/local/cargo/registry -w /src $DEV cargo build --release 2>&1 | tail -1
docker run --rm --gpus "\"device=0\"" -v "$PWD:/src" -w /src $DEV ./target/release/ideogram-serve selftest 2>&1 | grep -v "$F" > $OUT/selftest.txt
tail -1 $OUT/selftest.txt
i=0
while IFS= read -r P; do
  i=$((i+1))
  nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits -lms 200 -i 0 > $OUT/vram-edit$i.csv &
  POLL=$!
  echo "edit$i: $P"
  docker run --rm --gpus "\"device=0\"" -v "$PWD:/src" -v "$MODEL:/models/ideogram-4.6-dev:ro" -w /src $DEV \
    ./target/release/ideogram-serve generate --ref $OUT/reference.png --prompt "$P" --seed 1 --out $OUT/edit$i.png 2>&1 | grep -v "$F"
  kill $POLL
  echo "edit$i peak MiB: $(sort -t, -k3 -n $OUT/vram-edit$i.csv | tail -1)"
done <<'PROMPTS'
Make it night time: a dark blue sky with a full moon and stars behind the tree
Replace the fox with a white arctic hare, keep everything else the same
PROMPTS
echo done $OUT
