#!/bin/sh
# Edits through the HTTP API: structured instruction caption and plain instructions naming "image 1".
cd "$(dirname "$0")/.."
MODEL=${MODEL:-$HOME/models/ideogram-4.6-dev}
DEV=${DEV:-ideo-dev}
OUT=results/edit-api-$(date +%Y%m%d-%H%M)
mkdir -p $OUT
REF=${REF:-$(ls results/quality-*/fp8-stream-p3-1024x1024-seed1-run0.png | tail -1)}
cp "$REF" $OUT/reference.png
docker rm -f ideo-serve >/dev/null 2>&1
docker run -d --name ideo-serve --gpus "\"device=0\"" -p 127.0.0.1:8090:8080 -v "$PWD:/src" \
  -v "$MODEL:/models/ideogram-4.6-dev:ro" -w /src $DEV ./target/release/ideogram-serve serve >/dev/null
until curl -sf localhost:8090/health >/dev/null; do sleep 2; done
echo "server up: $(curl -s localhost:8090/health)"
base64 -w0 $OUT/reference.png > $OUT/reference.b64
req() { # name snapback prompt
  jq -n --arg p "$3" --rawfile img $OUT/reference.b64 --argjson sb $2 '{prompt: $p, images: [$img], seed: 1, snapback: $sb}' > $OUT/$1.json
  curl -s -D $OUT/$1.headers -o $OUT/$1.png -H 'content-type: application/json' --data @$OUT/$1.json localhost:8090/generate
  echo "$1: http $(head -1 $OUT/$1.headers | cut -d' ' -f2), $(grep -i x-generation-ms $OUT/$1.headers | tr -d '\r')"
  rm $OUT/$1.json
}
NIGHT='{"instruction_caption":{"high_level_instruction":"The same sleeping red fox from image 1 under the same snowy pine tree, but at night","content_change_instructions":[{"type":"background_variation","desc":"Replace the white background behind the pine trees from image 1 with a dark navy night sky full of small white stars and a large full moon at the top-left."}],"content_that_stay_the_same":[{"type":"character_reference:character_same","desc":"The red fox from image 1, curled up asleep in the center of the frame with its bushy white-tipped tail."},{"type":"object_reference:object_same","desc":"The tall snow-covered pine tree from image 1 behind the fox, and the smaller blue pines on both sides."}],"style_change_instructions":[{"type":"color_palette","desc":"From the bright daylight whites and pale blues of image 1 to cool moonlit blues."}],"style_that_stay_the_same":[{"type":"style_reference","desc":"The loose watercolor illustration style of image 1."}]}}'
req night-json true "$NIGHT"
req hare-raw false "Turn the red fox from image 1 into a white arctic hare curled up asleep in the same pose, keeping the snowy pine trees and the watercolor style of image 1"
req hare-snap true "Turn the red fox from image 1 into a white arctic hare curled up asleep in the same pose, keeping the snowy pine trees and the watercolor style of image 1"
req winter-text true "Add the words \"WINTER DREAMS\" in large dark green hand-lettered watercolor letters across the top of image 1"
docker logs ideo-serve 2>&1 | grep -v "^==\|^$\|CUDA Version\|Copyright\|license\|NVIDIA Deep\|By pulling\|A copy of\|governed\|terms and" > $OUT/server.log
rm $OUT/reference.b64
docker rm -f ideo-serve >/dev/null
cat $OUT/server.log
echo done $OUT
