![ideogram-serve-fast · Rust + CUDA · 1024² in 8.5 seconds · In 1.7 GiB of VRAM](docs/banner.png)

A fast Rust and CUDA inference server for [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)
on NVIDIA GPUs from Ampere to Blackwell.

Text to image and image editing. One Docker image. No Python or PyTorch required.

**1024×1024 in 8.5 s on a 16 GB card, [6.7 s on two](#two-gpus) and 3.1 s on an RTX 5090.
[Up to 31× less VRAM.](#gpu-memory)**

![Four 1024×1024 images from ideogram-serve-fast: a travel poster, a chalkboard menu, a watercolor fox and a product shot](docs/samples.jpg)

## Speed

On an RTX 5060 Ti 16 GB with 12 steps, per image, in each [memory mode](#memory-modes):

| Mode | 512×512 | 1024×1024 | 2048×2048 |
| --- | :---: | :---: | :---: |
| `auto` (the default) | **2.6 s** | **8.5 s** | **44.1 s** |
| `fast` | 3.0 s | 9.0 s | 44.0 s |
| `balanced` | 5.3 s | 9.0 s | 44.1 s |
| `minimal` | 9.3 s | 9.6 s | 44.1 s |

Each 254 MB transformer layer crosses PCIe in 20 ms while the previous one computes: for 100 ms at 2048×2048, where
streaming costs nothing, and for 18 ms at 1024×1024, where `minimal` waits a little. One step takes 0.63 s at
1024×1024. An edit of a 1024×1024 image takes 12.0 s.

On a 16 GB card `auto` keeps the transformer on the GPU, like `fast`, and fills the spare VRAM with 13 of the text
encoder's 36 layers, uploaded while the transformer computes. The prompt then takes 0.69 s instead of 1.08 s; a
larger request takes that memory back first.

## GPU memory

Whole-process VRAM as `nvidia-smi` reports it: `auto` lends the spare memory to the text encoder, so it fills the card.

| Mode | 512×512 | 1024×1024 | 2048×2048 |
| --- | :---: | :---: | :---: |
| `auto` (the default) | 14,582 MiB | 15,178 MiB | 14,902 MiB |
| `fast` | 9,356 MiB | 9,998 MiB | 13,792 MiB |
| `balanced` | 5,208 MiB | 5,850 MiB | 9,644 MiB |
| `minimal` | **1,060 MiB** | **1,702 MiB** | **5,496 MiB** |

Ideogram's reference pipeline moves all 33,397 MiB of its BF16 weights to the GPU before it starts, and its FP8 and
NF4 versions are sized for a 24 GB card. ideogram-serve-fast needs **31× less VRAM** than those weights alone at
512×512 and **19.6× less** at 1024×1024.

The weights wait in pinned RAM instead: 13.9 GB for the text encoder and 9.2 GB for the FP8 transformer. Pass
`IDEOGRAM_TEXT_PRECISION=fp8` to halve the text encoder to 7 GB.

## Two GPUs

With two GPUs the server uses both for every request; there is nothing to set. Each holds the FP8 transformer and
computes a share of every image, and they swap attention keys and values at every layer. The image is the same as
on one GPU, byte for byte.

Two RTX 5060 Ti, the second in a PCIe 4.0 x4 slot, `auto`, one request at a time:

| | 512×512 | 1024×1024 | 2048×2048 | Edit, 1024×1024, first request |
| --- | :---: | :---: | :---: | :---: |
| One GPU | 2.6 s | 8.5 s | 43.4 s | 11.8 s |
| Two GPUs | **2.2 s** | **6.7 s** | **29.9 s** | **9.6 s** |

The server decides at start and says what it chose in its log:

- The card with the fastest link to RAM leads: it also runs the text encoder, which streams from RAM, and the VAE.
- Each card computes the share of the rows it finishes in the same time as the other: by multiprocessors, and fewer
  for the card on the slower link, since both cards' copies cross it (64% and 36% at 1024×1024 on the pair above).
- A second card that cannot help stays out, with one line saying why: not an sm_120 card (RTX 50, RTX PRO Blackwell),
  a link under 5 GB/s (an x4 PCIe 3.0 or x1 slot, where the copies would cost what it saves), under half the lead's
  multiprocessors, too little free memory, or `balanced` and `minimal`, which keep the transformer in RAM.
- When another program has taken the second card's memory, a request it has no room for runs on the lead alone.

Two settings change it:

- `IDEOGRAM_GPU=0` gives the container one card (numbered as `nvidia-smi` shows them), for example to keep the other
  free.
- `IDEOGRAM_MULTI_GPU=parallel` runs one request per card instead, for many users at once: two requests run side by
  side, each about as fast as on one card, but one request alone is no faster. On the pair above two 1024×1024
  requests at once finish in 9.4 s, against 13.4 s one after the other with the split. Each card keeps its own text
  encoder in RAM, 14 GB more per card.

GeForce cards have no peer access, so the keys and values travel through RAM. The x4 slot carries 4.9 GB/s each way
when both directions are busy, which holds the pair above to 1.27× at 1024×1024 and 1.45× at 2048×2048;
two cards on the CPU's own lanes should do better, but that is not measured. The text encoder on the second card
instead was tried and left out: faster only at 512×512, and it does not fit beside the split on 16 GB cards.

## Compared with the reference pipelines

Ideogram 4.6 dev's own Python pipelines, installed and run as its model card shows, next to ideogram-serve-fast on
the same rented cards. 12 steps, the same prompt and seed, per image after a warm-up, and VRAM for the whole GPU as
`nvidia-smi` reports it. The 80 GB cards run the official `ideogram4` pipeline with the whole model on the GPU. It
does not fit the RTX 5090 or 4090, so they run the Diffusers pipeline with `enable_model_cpu_offload()`.

| GPU | Pipeline | 1024×1024 | 2048×2048 | VRAM, 1024×1024 | VRAM, 2048×2048 |
| --- | --- | :---: | :---: | :---: | :---: |
| RTX 5090 32 GB | Diffusers, CPU offload | 48.1 s | 89.6 s | 21,727 MiB | 32,098 MiB |
| | ideogram-serve-fast `auto` | **3.1 s** | **19.8 s** | 22,670 MiB | 27,554 MiB |
| | ideogram-serve-fast `minimal` | 4.4 s | 20.4 s | **1,536 MiB** | **5,962 MiB** |
| RTX 4090 24 GB | Diffusers, CPU offload | 39.6 s | out of memory | 21,036 MiB | |
| | ideogram-serve-fast `auto` | **7.5 s** | **38.1 s** | 18,516 MiB | 22,312 MiB |
| | ideogram-serve-fast `minimal` | 8.6 s | 38.3 s | **1,950 MiB** | **5,744 MiB** |
| H100 SXM 80 GB | official `ideogram4` | 3.2 s | 28.4 s | 39,893 MiB | 56,635 MiB |
| | ideogram-serve-fast `auto` | **2.3 s** | **16.0 s** | 31,945 MiB | 35,739 MiB |
| | ideogram-serve-fast `minimal` | 4.1 s | 16.3 s | **2,079 MiB** | **5,873 MiB** |
| A100 SXM 80 GB | official `ideogram4` | 7.1 s | 54.5 s | 39,681 MiB | 56,989 MiB |
| | ideogram-serve-fast `auto` | **5.2 s** | 33.7 s | 31,313 MiB | 35,649 MiB |
| | ideogram-serve-fast `minimal` | 9.1 s | **32.5 s** | **1,979 MiB** | **5,773 MiB** |

On the RTX 5090 that is 15× faster at 1024×1024 in about the same memory, or 11× faster in 14× less. On the H100,
`minimal` needs 2 GB where the official pipeline needs 39 GB, and at 2048×2048 it is also faster. The RTX 5090 runs
the FP8 transformer and the other three BF16; every card drew the same image in `auto` and `minimal`. Measured on
RunPod on 2026-12-10 with driver 595.112, torch 2.14.1+cu130, diffusers from main and transformers 5.27.0. The
RTX 5090 rows predate the MXFP8 GEMMs and 8-bit attention, which made the RTX 5060 Ti 1.6× faster at 1024×1024 and
2× at 2048×2048; the other three cards do not use them.

## Quality

The FP8 transformer keeps a scale for every weight row and for every token, and runs attention in 8 bits: INT8 with a
scale per token for QK^T, FP8 with a scale per 32 keys for P·V. With the same seed it draws the same picture and the
same lettering as BF16; small details move the way they do between neighboring seeds. The 8-bit attention changes
the transformer's output about as much as reordering the BF16 attention's sums does, and less than the FP8 weights.
Pass `IDEOGRAM_PRECISION=bf16` for the full-precision transformer, at 1.81 s a step instead of 0.63 s.

![The same prompt and seed with the FP8 transformer (left) and BF16 (right)](docs/fp8-vs-bf16.jpg)

## Image editing

Pass one or more reference images with an instruction. The output takes the first reference's size, and pixels the
edit leaves alone are restored from it. Structured
[instruction captions](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#prompting-with-reference-images)
work best.

![A watercolor fox (left), edited to a night sky with a moon (middle) and with the words "WINTER DREAMS" added (right)](docs/edit.jpg)

## Supported hardware

| NVIDIA GPUs | Transformer | Tested on |
| --- | --- | --- |
| GeForce RTX 50 series, RTX PRO Blackwell (sm_120) | FP8, 8-bit attention | RTX 5060 Ti 16 GB, RTX 5090 |
| Data center Blackwell (sm_100) | BF16 | not yet |
| Hopper (sm_90) | BF16 | H100 SXM |
| Ada (sm_89) | BF16 | RTX 4090 |
| Ampere (sm_80, sm_86) | BF16 | A100 SXM |

Turing and older are not supported. Linux, Docker with NVIDIA GPU support and a driver compatible with CUDA 13.

RAM holds the weights that do not stay on the GPU, pinned. `auto` pins 14.4 GB on the 16 GB and 24 GB cards above and
0.5 GB on the RTX 5090 and the 80 GB cards. `minimal` pins 23 GB with the FP8 transformer and 31.7 GB with BF16. Leave
room for the system on top.

## Quick start

Accept the license on the [model page](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), then download the
weights with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and start the server with
Docker Compose. The first start builds the image.

```sh
git clone https://github.com/go-wombat/ideogram-serve-fast && cd ideogram-serve-fast
hf download ideogram-ai/Ideogram-4.6-dev --exclude 'magic_prompt_lora/*' --local-dir models/ideogram-4.6-dev
docker compose -f docker/compose.yaml up -d --build
```

Call it the way you call [Ideogram's API](https://developer.ideogram.ai/api-reference/images/generate/ideogram-4-6):

```sh
curl -s http://127.0.0.1:8080/v2/image/generate/ideogram-4-6 \
  -F 'prompt=A vintage travel poster of a lighthouse at sunset with the words "COASTAL DREAMS" in bold letters' \
  -F size=1024x1024 -F seed=1
```

```json
{"generation_kind": "sampling", "generation_id": "-yAw7YrqlTchij2hT2ZZYQ", "seed": 1, "data": [{"prompt": "A vintage travel poster…",
 "resolution": "1024x1024", "is_image_safe": true, "seed": 1, "url": "http://127.0.0.1:8080/api/images/ephemeral/QO70FbBbrD-78Ldg0SU9Tg.png"}]}
```

Edit a picture:

```sh
curl -s http://127.0.0.1:8080/v2/image/generate/ideogram-4-6 \
  -F 'prompt=Make it night time, with a full moon over the trees' -F images=@photo.png -F size=source
```

Or change only the black area of a mask, and keep the rest of the picture as it was:

```sh
curl -s http://127.0.0.1:8080/v2/image/precise-edit/ideogram-4-6 \
  -F 'prompt=Put a red scarf on the fox' -F image=@photo.png -F mask=@mask.png
```

Or skip the server and write a file:

```sh
docker compose -f docker/compose.yaml run --rm -v "$PWD:/work" -w /work ideogram \
  generate --prompt "A watercolor fox asleep under a snowy pine" --out fox.png
```

## API

The endpoints follow Ideogram's hosted API for 4.6: same paths, fields, defaults, limits, responses, errors and
`Api-Key` header. Existing clients only change the base URL.

| Endpoint | Description |
| --- | --- |
| `POST /v2/image/generate/ideogram-4-6` | Text to image, or an edit of up to 5 `images` with an optional `mask`. Multipart form, or JSON with base64 images. |
| `POST /v2/image/precise-edit/ideogram-4-6` | Edit one `image` inside a `mask` or a `context_window`, with up to 4 `reference_images`. The output keeps the input's size. |
| `GET /v2/generations/{generation_id}` | Status and result of an `async` request. |
| `GET /api/images/ephemeral/{id}.png` | The files the `url` fields point to. The newest 512 MiB stay in memory. |
| `GET /health` | Status and active settings. |

How the fields map onto the open model:

| Field | Here |
| --- | --- |
| `quality` | Sampling steps: `very_low` 6, `low` 8, `medium` 12 (default, the model's own preset), `high` 20. |
| `size` | `auto` is 2K: 2048×2048, or the first image's aspect ratio at that area. `auto_4k`, `source` and `WIDTHxHEIGHT` in multiples of 32 work as documented. |
| `num_images` | 1 to 8, seeds `seed`, `seed + 1`, … The prompt and images are encoded once for all of them. |
| `async`, `?dry_run=true` | As documented. A dry run returns a `price_quote` of 0. |
| `magic_prompt` | `auto` and `off` use the prompt as written; `on` answers 400 for now. |
| `background` | `auto` or `opaque`. The model draws no transparency. |
| `enable_copyright_detection`, `webhook_url` | Not available: `true` or a URL answers 400. |

The server runs one request at a time, or one per GPU with `IDEOGRAM_MULTI_GPU=parallel`. Past `--max-queue` waiting
requests it answers 429 with `reject_reason: inflight_limit` and `Retry-After`. A mask is applied to the output: the
model does not see it yet, so a change can stop sharply at its edge.

## Options

Set options as `IDEOGRAM_*` variables in a `.env` file next to the compose file (or in the shell), or as flags after
the command. `GET /health` shows the active ones.

| Variable | Flag | Default | What it does |
| --- | --- | --- | --- |
| `IDEOGRAM_MEMORY` | `--memory` | `auto` | Where the weights live; see [Memory modes](#memory-modes). |
| `IDEOGRAM_RAM_LAYERS` | `--ram-layers` | the mode's | Transformer layers kept in RAM, 0 to 34, instead of the mode's number. |
| `IDEOGRAM_VRAM_MIB` | `--vram-mib` | free memory | GPU memory `auto` may plan for, to leave room for other programs. |
| `IDEOGRAM_PRECISION` | `--precision` | `auto` | Transformer weights: `fp8` on RTX 50 and RTX PRO Blackwell, `bf16` elsewhere. |
| `IDEOGRAM_TEXT_PRECISION` | `--text-precision` | `bf16` | Text encoder weights, `bf16` or `fp8` (Blackwell, half the RAM). |
| `IDEOGRAM_API_KEY` | `--api-key` | none | Require this `Api-Key` header. |
| `IDEOGRAM_PUBLIC_URL` | `--public-url` | the request's host | Base of the returned image URLs, for servers behind a proxy. |
| `IDEOGRAM_MAX_QUEUE` | `--max-queue` | `16` | Requests waiting or running before 429. |
| `IDEOGRAM_KEEP_IMAGES_MIB` | `--keep-images-mib` | `512` | Memory for the generated images behind the `url` fields. |
| `IDEOGRAM_GPU` | | `all` | GPUs the container gets: `all`, or numbers as `nvidia-smi` shows them (`0`, `0,1`). |
| `IDEOGRAM_MULTI_GPU` | `--multi-gpu` | `split` | With two GPUs: `split` computes every image on both, `parallel` runs one request per GPU, `off` uses one ([Two GPUs](#two-gpus)). |
| `IDEOGRAM_DEVICE` | `--device` | the fastest link | The lead GPU, numbered among the container's GPUs. |
| `IDEOGRAM_MODEL` | `--model` | `ideogram-4.6-dev` | Checkpoint folder under `models/` (the flag takes a path). |

### Memory modes

| Mode | Text encoder | Transformer |
| --- | --- | --- |
| `gpu` | GPU | GPU |
| `fast` | RAM | GPU |
| `balanced` | RAM | half the layers in RAM |
| `minimal` | RAM | RAM |
| `auto` | the fastest mode that fits, with room for a 2048×2048 request; spare VRAM keeps text encoder layers between requests | |

Weights in RAM are pinned and stream to the GPU while the previous layer computes. Every mode draws the same image.

Other commands: `generate`, `bench` (timings and memory as JSON lines), `selftest` (kernel checks, no model needed) and
`kbench` (times each operation of one transformer block). `help` prints them all.

## How it works

- **Rust + CUDA.** Reads the published safetensors and `tokenizer.json` directly. No Python, no PyTorch.
- **FP8 transformer.** Weights and activations in FP8 with a scale for every row and token, on CUTLASS Blackwell
  kernels that use the block-scaled MXFP8 instruction at twice the plain FP8 rate: about 180 TFLOPS on the RTX 5060
  Ti. Other GPUs run the transformer in BF16 through cuBLASLt.
- **8-bit attention.** With the FP8 transformer, QK^T runs in INT8 and P·V in FP8 on the same 4× faster tensor cores
  (140 TFLOPS against 44 for BF16), with the QK norm and RoPE fused into the quantization.
- **Two GPUs.** Every block works row by row except attention, so each GPU runs a share of the rows; each quantizes
  its rows' keys and values as one GPU would, packs them and copies them to the other through pinned RAM in chunks.
  The shares even out the cards' speeds and links: the card on the slower link gets fewer rows, since both cards'
  copies cross it.
- **Weight streaming.** The text encoder and transformer layers stay in pinned RAM and stream into two GPU slots
  while the previous layer computes. In `auto`, text encoder layers also wait in spare VRAM between requests,
  uploaded while the transformer computes.
- **Precomputed conditioning.** The timestep embeddings and all 408 AdaLN modulations are computed once per size on
  the CPU, so 727 MB of weights never reach the GPU.
- **One phase at a time.** The text encoder, the transformer and the VAE each free their memory before the next
  starts.
- **Own kernels.** FlashAttention for the transformer and text encoder, CUTLASS convolutions for the VAE, and the
  edit snapback in Rust.

## License

The code is under the [Apache License 2.0](LICENSE). The Ideogram 4.6 dev checkpoint is not part of this repository;
Ideogram licenses it under the
[Ideogram 4.6 Non-Commercial License](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), which allows
non-commercial use and commercial use below US$1M in annual revenue. Offering the model to others as an API needs a
separate agreement with Ideogram. This project is not affiliated with Ideogram. See [NOTICE](NOTICE).
