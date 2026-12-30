# ==============================================================================
# Multi-stage Docker build: EchoAI v1.3 (100% Pure Rust + AVX2/FMA + Pre-Gzip)
# ==============================================================================
FROM rust:1-bookworm AS builder
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY apps/web_ui ./apps/web_ui
COPY assets/voices_v3_turbo.json ./assets/voices_v3_turbo.json
COPY rust-studio ./rust-studio

WORKDIR /src/rust-studio
# Enable AVX2 + FMA + BMI2 for modern x86_64 / Intel Xeon CPUs.
# Override with --build-arg RUST_TARGET_CPU=x86-64 for older CPUs without AVX2.
ARG RUST_TARGET_CPU=haswell
RUN RUSTFLAGS="-C target-cpu=${RUST_TARGET_CPU}" cargo build --release

FROM ubuntu:24.04
ARG ORT_VERSION=1.24.4
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libstdc++6 libssl3 \
    && mkdir -p /app \
    && curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz" \
       | tar -xz --strip-components=2 -C /app "onnxruntime-linux-x64-${ORT_VERSION}/lib/libonnxruntime.so.${ORT_VERSION}" \
    && ln -sf "/app/libonnxruntime.so.${ORT_VERSION}" /app/libonnxruntime.so \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1002 app

WORKDIR /app
COPY --from=builder /src/rust-studio/target/release/echoai /app/echoai

ENV HOST=0.0.0.0 \
    PORT=7860 \
    VIENEU_HOME=/home/app/.vieneu \
    ORT_DYLIB_PATH=/app/libonnxruntime.so \
    VIENEU_AUTOLOAD=1 \
    VIENEU_THREADS=6 \
    VIENEU_ACOUSTIC_THREADS=2 \
    VIENEU_CODEC_THREADS=6 \
    VIENEU_SPIN=1 \
    RUST_LOG=info

RUN mkdir -p /home/app/.vieneu && chown -R app:app /home/app /app
USER app
EXPOSE 7860
CMD ["/app/echoai"]
