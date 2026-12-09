# Changelog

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
