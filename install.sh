#!/usr/bin/env bash
# One-line installer for Prometheus (`gin`): clones/updates and runs ./scripts/setup.sh.
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/Ginarks/prometheus/main/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/Ginarks/prometheus/main/install.sh | bash -s -- --whisper
set -euo pipefail

REPO_URL="${PROMETHEUS_REPO:-https://github.com/Ginarks/prometheus.git}"
INSTALL_DIR="${PROMETHEUS_HOME:-$HOME/.local/share/prometheus}"

if ! command -v git >/dev/null 2>&1; then
  echo "error: git is required. Install git first." >&2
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
