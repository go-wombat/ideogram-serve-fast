![ideogram-serve-fast · Rust + CUDA · 1024² in 14 seconds · In 1.7 GiB of VRAM](docs/banner.png)

A fast Rust and CUDA inference server for [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)
on NVIDIA Blackwell GPUs.

Text to image and image editing. One Docker image. No Python or PyTorch required.

**1024×1024 in 14.3 s on a 16 GB card. [Up to 31× less VRAM.](#gpu-memory)**

![Four 1024×1024 images from ideogram-serve-fast: a travel poster, a chalkboard menu, a watercolor fox and a product shot](docs/samples.jpg)

## Speed

On an RTX 5060 Ti 16 GB with 12 steps:

| | 512×512 | 1024×1024 | 1536×1536 |
| --- | :---: | :---: | :---: |
| Layers streamed from RAM (default) | 9.4 s | **14.3 s** | 39.0 s |
| Layers kept on the GPU (`--memory gpu`) | **4.1 s** | 14.3 s | 39.0 s |
| Edit with one reference image | — | 19.4 s | — |

From 1024×1024 up, streaming the transformer costs nothing: each 254 MB layer crosses PCIe in 20 ms while the
previous one computes for 31 ms. One step takes 1.07 s at 1024×1024.

## GPU memory

Whole-process VRAM as `nvidia-smi` reports it:

| | 512×512 | 1024×1024 | 1536×1536 |
| --- | :---: | :---: | :---: |
| Layers streamed from RAM (default) | **1,056 MiB** | **1,698 MiB** | 3,306 MiB |
| Layers kept on the GPU (`--memory gpu`) | 9,338 MiB | 9,980 MiB | 11,588 MiB |

Ideogram's reference pipeline moves all 33,397 MiB of its BF16 weights to the GPU before it starts, and its FP8 and
NF4 versions are sized for a 24 GB card. ideogram-serve-fast needs **31× less VRAM** than those weights alone at
512×512 and **19.7× less** at 1024×1024.

The weights wait in pinned RAM instead: 13.9 GB for the text encoder and 9.2 GB for the FP8 transformer. Pass
`--text fp8` to halve the text encoder to 7 GB.

## Quality

The FP8 transformer keeps a scale for every weight row and for every token. With the same seed it draws the same
picture and the same lettering as BF16; small details move the way they do between neighboring seeds. Pass
`--dit bf16` for the full-precision transformer, at 1.81 s a step instead of 1.07 s.

![The same prompt and seed with the FP8 transformer (left) and BF16 (right)](docs/fp8-vs-bf16.jpg)

## Image editing

Pass one or more reference images with an instruction. The output takes the first reference's size, and pixels the
edit leaves alone are restored from it. Structured
[instruction captions](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#prompting-with-reference-images)
work best.

![A watercolor fox (left), edited to a night sky with a moon (middle) and with the words "WINTER DREAMS" added (right)](docs/edit.jpg)

## Supported hardware

| Hardware | Support |
| --- | :---: |
| NVIDIA GeForce RTX 50 series | ✅ |
| NVIDIA RTX PRO Blackwell workstation GPUs | ✅ |
| Data center Blackwell, Hopper, Ada and older | Not yet |

Linux, Docker with NVIDIA GPU support and a driver compatible with CUDA 13. The default needs 32 GB of RAM: 23 GB of
pinned weights plus the system. Measured on an RTX 5060 Ti 16 GB.

## Quick start

Accept the license on the [model page](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), then download the
weights with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and build the image once.

```sh
hf download ideogram-ai/Ideogram-4.6-dev --exclude 'magic_prompt_lora/*' --local-dir models/ideogram-4.6-dev
docker build -t ideogram-serve-fast .
```

Start the server on localhost:

```sh
docker run --rm --gpus all -p 127.0.0.1:8080:8080 \
  -v "$PWD/models/ideogram-4.6-dev:/models/ideogram-4.6-dev:ro" \
  ideogram-serve-fast
```

In another terminal:

```sh
curl -s http://127.0.0.1:8080/generate -H 'Content-Type: application/json' -d '{
  "prompt": "A vintage travel poster of a lighthouse at sunset with the words \"COASTAL DREAMS\" in bold letters",
  "width": 1024, "height": 1024, "seed": 1
}' -o poster.png
```

Edit a picture:

```sh
printf '{"prompt": "Make it night time, with a full moon over the trees", "images": ["%s"]}' \
  "$(base64 < photo.png | tr -d '\n')" > edit.json
curl -s http://127.0.0.1:8080/generate -H 'Content-Type: application/json' --data-binary @edit.json -o night.png
```

Or skip the server and write a file:

```sh
docker run --rm --gpus all -v "$PWD/models/ideogram-4.6-dev:/models/ideogram-4.6-dev:ro" -v "$PWD:/work" -w /work \
  ideogram-serve-fast generate --prompt "A watercolor fox asleep under a snowy pine" --out fox.png
```

## API

| Endpoint | Description |
| --- | --- |
| `POST /generate` | Generate or edit an image |
| `GET /health` | Server status |

| Field | Default | What it does |
| --- | --- | --- |
| `prompt` | required | Text, or an Ideogram JSON caption. |
| `width`, `height` | `1024`, or the first reference's size | Multiples of 16. Sides 256 to 8192, at most 4096×4096 pixels, aspect up to 6:1. |
| `seed` | `0` | Same seed, same image. |
| `steps` | `12` | Sampling steps, 1 to 100. |
| `images` | none | Reference images as base64 PNG, JPEG or WebP, plain or as data URLs. |
| `snapback` | `true` | Restore the pixels an edit did not change from the first reference. |
| `format` | `png` | `png`, `jpeg` or `webp`. |
| `response` | `image` | `image` returns the file with an `X-Generation-Ms` header. `json` returns it as base64 with timings. |

The server runs one request at a time and queues the rest.

## Options

Pass a command and flags after the Docker image name. The default command is `serve`.

| Flag | Default | What it does |
| --- | --- | --- |
| `--memory` | `stream` | `stream` keeps transformer layers in pinned RAM and streams them. `gpu` keeps them on the GPU: faster below 1024×1024, about 8 GiB more VRAM. |
| `--dit` | `fp8` | Transformer precision, `fp8` or `bf16`. |
| `--text` | `bf16` | Text encoder weights, `bf16` or `fp8`. |
| `--device` | `0` | GPU index. |
| `--listen` | `0.0.0.0:8080` | Address for `serve`. |
| `--model` | `/models/ideogram-4.6-dev` | Checkpoint directory. |

Other commands: `generate`, `bench` (timings and memory as JSON lines), `selftest` (kernel checks, no model needed) and
`kbench` (times each operation of one transformer block). `help` prints them all.

## How it works

- **Rust + CUDA.** Reads the published safetensors and `tokenizer.json` directly. No Python, no PyTorch.
- **FP8 transformer.** Weights and activations in FP8 with a scale for every row and token, on CUTLASS Blackwell
  kernels at about 100 TFLOPS on the RTX 5060 Ti.
- **Weight streaming.** The text encoder and transformer layers stay in pinned RAM and stream into two GPU slots
  while the previous layer computes.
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
