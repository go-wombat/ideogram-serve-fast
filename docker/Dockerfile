# Images:
#   docker compose -f docker/compose.yaml up -d --build      builds this image and starts the server
#   docker build -f docker/Dockerfile -t ideogram-serve-fast .                     the runtime image alone
#   docker build -f docker/Dockerfile --target dev -t ideo-dev .   toolchain only (CUDA devel, Rust, CUTLASS)
ARG CUDA=13.5.0

FROM rust:1.100.1-bookworm AS rust

FROM nvidia/cuda:${CUDA}-devel-ubuntu24.04 AS dev
COPY --from=rust /usr/local/rustup /usr/local/rustup
COPY --from=rust /usr/local/cargo /usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:${PATH} \
    NVIDIA_DISABLE_REQUIRE=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ca-certificates pkg-config \
    && rm -rf /var/lib/apt/lists/*
ENV CUTLASS=/opt/cutlass
ADD https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v4.9.0 /tmp/cutlass.tar.gz
RUN echo '9d64fe4f29d02b040ee43907b20710e2951c75a9e42c0353fff3428d160ed3a5  /tmp/cutlass.tar.gz' | sha256sum -c - \
    && mkdir -p "$CUTLASS" && tar -xzf /tmp/cutlass.tar.gz --strip-components=1 -C "$CUTLASS" && rm /tmp/cutlass.tar.gz
WORKDIR /src

FROM dev AS build
COPY Cargo.toml Cargo.lock build.rs ./
COPY cuda ./cuda
COPY src ./src
RUN --mount=type=cache,target=/usr/local/cargo/registry cargo build --release --locked \
    && cp target/release/ideogram-serve /usr/local/bin/

FROM nvidia/cuda:${CUDA}-runtime-ubuntu24.04
ENV NVIDIA_DISABLE_REQUIRE=1
COPY --from=build /usr/local/bin/ideogram-serve /usr/local/bin/ideogram-serve
EXPOSE 8080
ENTRYPOINT ["ideogram-serve"]
CMD ["serve"]
