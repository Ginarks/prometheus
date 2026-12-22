#!/usr/bin/env bash
# One-line installer for Prometheus (`gin`): bootstraps platform deps, clones/updates,
# and runs ./scripts/setup.sh.
# Desktop usage:
#   curl -fsSL https://raw.githubusercontent.com/Ginarks/prometheus/main/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/Ginarks/prometheus/main/install.sh | bash -s -- --whisper
# Termux/Android usage (also fine via the same curl line):
#   pkg install -y curl && curl -fsSL https://raw.githubusercontent.com/Ginarks/prometheus/main/install.sh | bash
set -euo pipefail

REPO_URL="${PROMETHEUS_REPO:-https://github.com/Ginarks/prometheus.git}"

is_termux() {
  [ -n "${TERMUX_VERSION:-}" ] || [ -d "/data/data/com.termux/files/usr" ] \
    || case "${PREFIX:-}" in *com.termux*) true ;; *) false ;; esac
}

if is_termux; then
  INSTALL_DIR="${PROMETHEUS_HOME:-$HOME/.local/share/prometheus}"
  echo "== Termux/Android detected — installing platform packages =="
  # clang/cmake for compiling wheels, python for the venv, rust for tokenizers,
  # openssl-tool for /vault crypto fallback, termux-api + ffmpeg for /voice mic pipeline.
  pkg update -y >/dev/null 2>&1 || true
  pkg install -y git python clang cmake make binutils rust openssl-tool termux-api ffmpeg libffi \
    || { echo "error: pkg install failed. Run 'pkg update && pkg upgrade' then retry." >&2; exit 1; }
  # Rust-backed builds (tokenizers/pydantic-core) need this on aarch64.
  export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
  export ANDROID_API_LEVEL="${ANDROID_API_LEVEL:-24}"
  # Termux disallows --no-build-isolation fast path less reliably; keep default.
else
  INSTALL_DIR="${PROMETHEUS_HOME:-$HOME/.local/share/prometheus}"
fi

if ! command -v git >/dev/null 2>&1; then
  echo "error: git is required. Install git first." >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  if is_termux; then
    echo "error: python3 missing after pkg install. Run 'pkg install -y python' and retry." >&2
  else
    echo "error: python3 is required. Install Python 3.11+ first." >&2
  fi
  exit 1
fi

if [ -d "$INSTALL_DIR/.git" ]; then
  echo "Updating existing installation in $INSTALL_DIR ..."
  git -C "$INSTALL_DIR" pull --ff-only || true
elif [ -e "$INSTALL_DIR" ] && [ -n "$(ls -A "$INSTALL_DIR" 2>/dev/null || true)" ]; then
  echo "Using existing directory $INSTALL_DIR ..."
else
  echo "Cloning Prometheus into $INSTALL_DIR ..."
  mkdir -p "$(dirname "$INSTALL_DIR")"
  git clone --depth 1 "$REPO_URL" "$INSTALL_DIR"
fi

exec "$INSTALL_DIR/scripts/setup.sh" "$@"
