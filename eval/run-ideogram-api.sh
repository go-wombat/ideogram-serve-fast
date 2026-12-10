#!/usr/bin/env bash
# Checks the Ideogram 4.6 API of a running server: POST /v2/image/generate/ideogram-4-6 (JSON and multipart,
# num_images, the default 2K size, edits, masks, async), POST /v2/image/precise-edit/ideogram-4-6,
# GET /v2/generations/{id}, the image URLs, dry_run, error statuses and, with an API key, 401 without it and 429
# past IDEOGRAM_MAX_QUEUE.
#
#   eval/run-ideogram-api.sh URL PHOTO.png MASK.png [API_KEY]
#
# MASK.png: PHOTO's size, black where the edit may change it, white elsewhere.
# Writes every response body and the downloaded images to results/ideogram-api-<time>/.
set -uo pipefail
URL=${1:-http://localhost:8080}
PHOTO=${2:?usage: $0 URL PHOTO.png MASK.png [API_KEY]}
MASK=${3:?usage: $0 URL PHOTO.png MASK.png [API_KEY]}
KEY=${4:-}
cd "$(dirname "$0")/.."
OUT=results/ideogram-api-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
API=$URL/v2/image/generate/ideogram-4-6
AUTH=()
[ -n "$KEY" ] && AUTH=(-H "Api-Key: $KEY")

# call NAME CURL-ARGS...: body to OUT/NAME.json; logs the status, the time and the start of the body.
call() {
    local name=$1
    shift
    local s
    s=$(curl -sS -o "$OUT/$name.json" -w '%{http_code} %{time_total}s' "${AUTH[@]}" "$@")
    echo "$name: $s $(head -c 400 "$OUT/$name.json")" | tee -a "$OUT/log.txt"
}
# fetch NAME: downloads every data[].url of OUT/NAME.json.
fetch() {
    local i=0 u
    for u in $(jq -r '.data[]?.url // empty' "$OUT/$1.json"); do
        curl -sS -o "$OUT/$1-$i.${u##*.}" "$u"
        echo "  $u -> $OUT/$1-$i.${u##*.} ($(stat -c %s "$OUT/$1-$i.${u##*.}") bytes)" | tee -a "$OUT/log.txt"
        i=$((i + 1))
    done
}

curl -sS "$URL/health" | tee "$OUT/health.json" | tee -a "$OUT/log.txt"
echo | tee -a "$OUT/log.txt"

call t2i-json -X POST "$API" -H 'Content-Type: application/json' \
    -d '{"prompt": "A ceramic coffee mug on a wooden table in morning light", "size": "512x512", "num_images": 2, "seed": 7}'
fetch t2i-json
call t2i-form -X POST "$API" --form-string 'prompt=A red fox in fresh snow, wildlife photo' \
    --form-string size=1024x1024 --form-string seed=3
fetch t2i-form
call t2i-portrait -X POST "$API" --form-string 'prompt=A poster that says "OPEN LATE" in neon letters' \
    --form-string size=768x1344 --form-string seed=11
fetch t2i-portrait
call edit -X POST "$API" --form-string 'prompt=Make it night, with a full moon in the sky' -F "images=@$PHOTO" \
    --form-string seed=1 --form-string size=source
fetch edit
call edit-mask -X POST "$API" --form-string 'prompt=Make it night, with a full moon in the sky' -F "images=@$PHOTO" \
    -F "mask=@$MASK" --form-string seed=1
fetch edit-mask
# The body goes through a file: a base64 image is too long for a command line.
printf '{"prompt": "Turn it into a pencil sketch", "size": "source", "seed": 2, "images": ["%s"]}' \
    "$(base64 -w0 "$PHOTO")" >"$OUT/edit-json-request.json"
call edit-json -X POST "$API" -H 'Content-Type: application/json' --data-binary "@$OUT/edit-json-request.json"
rm "$OUT/edit-json-request.json"
fetch edit-json

call t2i-auto -X POST "$API" --form-string 'prompt=A wide mountain valley at sunrise, landscape photo' --form-string seed=4
fetch t2i-auto

EDIT=$URL/v2/image/precise-edit/ideogram-4-6
call precise-mask -X POST "$EDIT" --form-string 'prompt=Make it night, with a full moon in the sky' -F "image=@$PHOTO" \
    -F "mask=@$MASK" --form-string seed=1
fetch precise-mask
call precise-window -X POST "$EDIT" --form-string 'prompt=Put a red scarf on the fox' -F "image=@$PHOTO" \
    --form-string context_window=128,384,768,640 --form-string seed=1
fetch precise-window
call precise-whole -X POST "$EDIT" --form-string 'prompt=Turn it into a pencil sketch' -F "image=@$PHOTO" \
    -F "reference_images=@$PHOTO" --form-string quality=low --form-string seed=2
fetch precise-whole

call async -X POST "$API" -H 'Content-Type: application/json' \
    -d '{"prompt": "A lighthouse at dusk, oil painting", "size": "512x512", "async": true, "seed": 5}'
GID=$(jq -r .generation_id "$OUT/async.json")
for _ in $(seq 120); do
    [ "$(curl -sS "${AUTH[@]}" "$URL/v2/generations/$GID" | jq -r .status)" = pending ] || break
    sleep 1
done
call async-result "$URL/v2/generations/$GID"
fetch async-result

call dry-run -X POST "$API?dry_run=true" --form-string 'prompt=anything' --form-string num_images=3
call err-no-prompt -X POST "$API" --form-string seed=1
call err-magic-on -X POST "$API" --form-string prompt=x --form-string magic_prompt=on
call err-size -X POST "$API" --form-string prompt=x --form-string size=500x500
call err-source -X POST "$API" --form-string prompt=x --form-string size=source
call err-mask-size -X POST "$API" --form-string prompt=x -F "images=@$PHOTO" -F "mask=@$MASK" --form-string size=1024x1024
call err-generation "$URL/v2/generations/unknown"
call err-edit-no-image -X POST "$EDIT" --form-string prompt=x
call err-window -X POST "$EDIT" --form-string prompt=x -F "image=@$PHOTO" --form-string context_window=0,0,5000,100
call err-quality -X POST "$API" --form-string prompt=x --form-string quality=ultra
call err-seed -X POST "$API" --form-string prompt=x --form-string seed=-1
call err-path "$URL/v1/ideogram-v4/generate"

if [ -n "$KEY" ]; then
    s=$(curl -sS -o "$OUT/err-no-key.json" -w '%{http_code}' -X POST "$API" --form-string prompt=x)
    echo "err-no-key: $s $(cat "$OUT/err-no-key.json")" | tee -a "$OUT/log.txt"
fi
# Two requests at once: both 200 when the queue has room, one 429 with --max-queue 1.
for n in 1 2; do
    curl -sS -o "$OUT/queue-$n.json" -w "queue-$n: %{http_code} %{time_total}s\n" "${AUTH[@]}" -X POST "$API" \
        --form-string 'prompt=A paper boat on a puddle' --form-string size=512x512 >>"$OUT/queue.txt" &
    sleep 0.3
done
wait
cat "$OUT/queue.txt" | tee -a "$OUT/log.txt"
echo "records: $OUT"
