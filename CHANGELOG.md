# Changelog

## Unreleased

- **2× faster on RTX 50 and RTX PRO Blackwell.** The FP8 GEMMs run on the block-scaled MXFP8 instruction, which
  GeForce Blackwell executes at twice the rate of plain FP8 (178–181 TFLOPS instead of 97–103 on an RTX 5060 Ti, same
  results bit for bit). The transformer's attention runs on 8-bit tensor cores, INT8 QK^T and FP8 P·V with the QK norm
  and RoPE fused in: 140 TFLOPS instead of 44, without extra memory. 1024×1024 takes 9.0 s instead of 14.3 s,
  2048×2048 44.0 s instead of 88.4 s, an edit 12.0 s instead of 18.6 s. `selftest` checks the 8-bit attention
  against the BF16 one; `kbench` times it.
- **Spare VRAM for the text encoder in `auto`.** With the transformer on the GPU, `auto` uploads text encoder layers
  into spare VRAM while the transformer computes and keeps them between requests: on a 16 GB card 13 of the 36
  layers, so the prompt takes 0.69 s instead of 1.08 s and 1024×1024 8.5 s instead of 9.0 s. A larger request takes
  the memory back first, and running out of memory with layers cached drops them and runs the request again.
  `--vram-mib` caps it; `fast`, `balanced` and `minimal` keep their footprints. Images are unchanged.
- **Two GPUs, automatically.** With two GPUs every image is computed on both: each holds the FP8 transformer,
  computes a share of the rows and sends the other its quantized keys and values at every layer, packed and through
  pinned RAM (GeForce cards have no peer access). The image is the same as on one GPU, byte for byte; `selftest`
  checks the split attention. The card with the fastest link to RAM leads (it also runs the text encoder and the
  VAE), rows are shared so both cards finish together (fewer for the card on the slower link), and a card that
  cannot help stays out with one line in the log: not sm_120, a link under 5 GB/s, under half the lead's
  multiprocessors, too little free memory, or `balanced` and `minimal`. A request the second card has no room for
  runs on the lead alone. On two RTX 5060 Ti, the second in a PCIe 4.0 x4
  slot: 1024×1024 6.7 s instead of 8.5 s, 2048×2048 29.9 s instead of 43.4 s. `IDEOGRAM_MULTI_GPU=parallel`
  (`--multi-gpu`) runs one request per GPU instead, for many users at once; `off` uses one. Compose gives the container
  every GPU (`IDEOGRAM_GPU`, default `all`), numbered as `nvidia-smi` numbers them; `--device` names the lead.
- **Fix: `auto` running out of memory at 2048×2048** after smaller requests in the same process (the request then ran
  again, twice as long). The text encoder cache counted the engine's live buffers but not the blocks the stream-ordered
  allocator keeps until the next synchronization; it now counts those too and the pool is trimmed between requests.
- **Ideogram's API map for 4.6.** `POST /v2/image/generate/ideogram-4-6` and `POST /v2/image/precise-edit/ideogram-4-6`
  take the hosted API's fields, defaults and limits and answer in its format, errors included. `async` requests poll
  `GET /v2/generations/{id}`; image URLs live at `/api/images/ephemeral/{id}.png`; `?dry_run=true` returns a price
  quote. Optional `Api-Key` check, and 429 with `reject_reason: inflight_limit` past `--max-queue`. The extensions
  of the first version (`POST /generate`, the `steps`, `format` and `snapback` fields) are gone.
- **Memory modes**: `--memory auto|gpu|fast|balanced|minimal`, plus `--ram-layers N` and `--vram-mib N`. `auto`, the
  default, keeps as many weights on the GPU as fit next to what a 2048×2048 request needs. Every mode draws the same
  image.
- Every option is also an `IDEOGRAM_*` environment variable. `docker/compose.yaml` builds the image and starts the
  server. `--precision` and `--text-precision` replace `--dit` and `--text`.
- **Ampere to Blackwell**: kernels for sm_80, 86, 89, 90, 100 and 120. The FP8 transformer runs on RTX 50 and RTX PRO
  Blackwell GPUs, BF16 on the others. Tested on an RTX 5090, RTX 4090, H100 SXM and A100 SXM against the model card's
  Python pipelines: 3.1 s for 1024×1024 on the RTX 5090 where Diffusers with CPU offload takes 48.1 s, and 2.3 s on
  the H100 where the official pipeline takes 3.2 s. `selftest` skips the FP8 GEMM checks on GPUs before SM120, where
  they stopped the run.
- VAE convolutions run in bands of rows, so 2048×2048 and larger images decode; they stopped with CUTLASS status 1004
  before.
- `num_images` up to 8 with the prompt encoded once; masks keep the white area of the first image;
  `generate --num-images N`.
- `eval/run-ideogram-api.sh` checks every endpoint and error status, `eval/run-vram.sh` every memory mode.

## 0.1.0 — 2026-12-09

First release, as run on an RTX 5060 Ti 16 GB.

- Ideogram 4.6 dev in **Rust and CUDA**: the Qwen3-VL text encoder, the 34-layer transformer and the Flux2 VAE. No
  Python or PyTorch.
- 1024×1024 in **14.3 s with 1,698 MiB of VRAM**. The text encoder and transformer layers stream from pinned RAM while
  the previous layer computes.
- FP8 transformer by default (a scale per weight row and per token, CUTLASS kernels at about 100 TFLOPS); BF16 with
  `--dit bf16`. FP8 text encoder weights with `--text fp8`.
- Image editing with reference images, sized to the first reference, with snapback of unchanged pixels.
- HTTP server (`POST /generate`, `GET /health`), PNG, JPEG and WebP output, and a runtime Docker image.
- `selftest` checks the kernels against CPU references; `bench` and `kbench` record timings and memory.
