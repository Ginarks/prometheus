# Multi-stage Dockerfile for isolated, reproducible Prometheus-RS execution
# Safe default: non-root user + workspace mount `/workspace` without host root access.

FROM rust:1.86-bookworm AS builder
WORKDIR /src
RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config cmake build-essential libsqlite3-dev \
 && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock ./
COPY .cargo ./.cargo
COPY crates ./crates

RUN cargo build --release -p prom-cli

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git ripgrep bubblewrap poppler-utils unzip curl \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -u 1000 -s /bin/bash prom

COPY --from=builder /src/target/release/prom /usr/local/bin/prom

USER prom
WORKDIR /workspace
ENV HOME=/home/prom \
    PROM_DATA_DIR=/home/prom/.local/share/prometheus \
    TERM=xterm-256color

VOLUME ["/workspace", "/home/prom/.local/share/prometheus"]
ENTRYPOINT ["/usr/local/bin/prom"]
CMD ["live", "--mode", "online"]
