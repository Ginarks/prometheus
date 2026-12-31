#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX_BIN="${HOME}/.local/bin"
DATA_DIR="${PROM_DATA_DIR:-${XDG_DATA_HOME:-${HOME}/.local/share}/prometheus}"

echo "[prometheus-rs] Installing from ${REPO_DIR}"
mkdir -p "${PREFIX_BIN}" "${DATA_DIR}" "${HOME}/.config/prometheus"

if ! command -v cargo >/dev/null 2>&1; then
  echo "ERROR: cargo / rustup not found. Install Rust via https://rustup.rs first." >&2
  exit 1
fi

echo "[1/3] Building release binary (`prom`)..."
if cargo build --manifest-path "${REPO_DIR}/Cargo.toml" --offline --release -p prom-cli 2>/dev/null; then
  echo "Built cleanly in offline mode."
else
  cargo build --manifest-path "${REPO_DIR}/Cargo.toml" --release -p prom-cli
fi

BIN="${REPO_DIR}/target/release/prom"
ln -sf "${BIN}" "${PREFIX_BIN}/prom"
echo "[2/3] Symlinked ${PREFIX_BIN}/prom -> ${BIN}"

if command -v "${PREFIX_BIN}/prom" >/dev/null 2>&1; then
  echo "[3/3] Environment check:"
else
  echo "[3/3] Add '${PREFIX_BIN}' to your PATH. Environment check:"
fi
"${BIN}" --version
"${BIN}" bench-harness

echo ""
echo "Optional runtime capabilities detected on this host:"
for tool in llama-server bwrap docker podman nvidia-smi rocm-smi vulkaninfo whisper-cli pdftotext; do
  if command -v "${tool}" >/dev/null 2>&1; then
    echo "  [ok] ${tool}"
  else
    echo "  [--] ${tool} (optional)"
  fi
done
echo "Done! Launch with: prom (or docker compose run --rm prom-safe)"
