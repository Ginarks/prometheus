#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

is_termux() {
  [ -n "${TERMUX_VERSION:-}" ] || [ -d "/data/data/com.termux/files/usr" ] \
    || case "${PREFIX:-}" in *com.termux*) true ;; *) false ;; esac
}

INIT_ARGS=()
RUN_ONLINE=0
RUN_WHISPER=0
RUN_MODELS=0
RUN_VAULT=0
for arg in "$@"; do
  case "$arg" in
    --configure|--defaults|--auto|--refresh) INIT_ARGS+=("$arg") ;;
    --models) RUN_MODELS=1 ;;
    --online) RUN_ONLINE=1 ;;
    --whisper) RUN_WHISPER=1 ;;
    --vault) RUN_VAULT=1 ;;
    --all) RUN_MODELS=1; RUN_ONLINE=1; RUN_WHISPER=1; RUN_VAULT=1 ;;
    -h|--help)
      echo "Usage: ./scripts/setup.sh [--auto | --configure | --defaults | --refresh] [--models] [--whisper] [--online] [--vault] [--all]"
      echo "  (default)    Zero-prompt setup + auto-detect local models/servers/2D/3D"
      echo "  --configure  Run interactive .env customization wizard"
      echo "  --defaults   Skip auto-detect and copy .env.example if .env is missing"
      echo "  --refresh    Re-scan and update discovered endpoints/models in .env"
      echo "  --models     Auto-select & download best local GGUF for this GPU/RAM"
      echo "  --whisper    Also download Whisper ggml-base.bin (~142MB) for /voice"
      echo "  --online     Also run interactive VPN-guarded remote API wizard"
      echo "  --vault      Also run guided E2EE memory vault & Git sync wizard"
      echo "  --all        Enable --models, --whisper, --online, and --vault"
      exit 0
      ;;
  esac
done
if [ "${#INIT_ARGS[@]}" -eq 0 ]; then
  INIT_ARGS=("--auto")
fi

PYTHON_BIN="${PYTHON:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "error: '$PYTHON_BIN' not found. Install Python 3.11+ first." >&2
  exit 1
fi

"$PYTHON_BIN" -c '
import sys
if sys.version_info < (3, 11):
    raise SystemExit(f"error: Python 3.11+ required, found {sys.version.split()[0]}")
print(f"Using Python {sys.version.split()[0]}")
'

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment in $ROOT_DIR/.venv ..."
  "$PYTHON_BIN" -m venv .venv
fi

VENV_PY="$ROOT_DIR/.venv/bin/python"
"$VENV_PY" -m pip install --upgrade pip >/dev/null
if ! "$VENV_PY" -m pip install --no-build-isolation -e . >/dev/null 2>&1; then
  "$VENV_PY" -m pip install -e . || "$VENV_PY" -m pip install --no-deps -e . || true
  "$VENV_PY" -m pip install "rich>=13.0" || true
fi

# cryptography is REQUIRED to read AES-256-GCM vaults (the default format).
# Install it unconditionally so a succeeded editable install can't leave it missing.
if is_termux; then
  "$VENV_PY" -m pip install --only-binary=:all: "cryptography>=42.0" >/dev/null 2>&1 \
    || "$VENV_PY" -m pip install --no-build-isolation "cryptography>=42.0" \
    || echo "WARNING: cryptography failed to install — AES-256-GCM vaults will be unreadable. On Termux run: pkg install rust clang && retry."
else
  "$VENV_PY" -m pip install --no-build-isolation "cryptography>=42.0" \
    || "$VENV_PY" -m pip install "cryptography>=42.0" \
    || echo "WARNING: cryptography failed to install — AES-256-GCM vaults will be unreadable."
fi

"$VENV_PY" "$ROOT_DIR/scripts/init_env.py" "${INIT_ARGS[@]}"

if [ "$RUN_MODELS" -eq 1 ]; then
  echo ""
  "$VENV_PY" "$ROOT_DIR/cli.py" --setup-models || true
fi
if [ "$RUN_WHISPER" -eq 1 ]; then
  echo ""
  "$VENV_PY" "$ROOT_DIR/cli.py" --setup-whisper || true
fi
if [ "$RUN_ONLINE" -eq 1 ]; then
  echo ""
  "$VENV_PY" "$ROOT_DIR/cli.py" --setup-online || true
fi
if [ "$RUN_VAULT" -eq 1 ]; then
  echo ""
  "$VENV_PY" "$ROOT_DIR/cli.py" --setup-vault || true
fi

echo ""
echo "Detected local runtimes:"
if command -v llama-server >/dev/null 2>&1; then
  echo "  - llama-server: $(command -v llama-server)"
else
  echo "  - llama-server: not on PATH (set GIN_LLM_CMD in .env or start an external server)"
fi
if command -v ollama >/dev/null 2>&1; then
  echo "  - ollama: $(command -v ollama) (external URL example: GIN_LLM_URL=http://127.0.0.1:11434)"
fi

IS_TERMUX=0
if is_termux; then
  IS_TERMUX=1
  BIN_DIR="${PREFIX:-/data/data/com.termux/files/usr}/bin"
  # Best-effort: don't hard-fail if offline.
  if command -v pkg >/dev/null 2>&1; then
    echo "Termux/Android detected — ensuring termux-api + ffmpeg (best-effort) ..."
    pkg install -y termux-api ffmpeg >/dev/null 2>&1 \
      || echo "  note: could not install termux-api/ffmpeg (offline?). Run: pkg install termux-api ffmpeg"
    if [ "$RUN_ONLINE" -eq 1 ] && ! command -v tor >/dev/null 2>&1; then
      pkg install -y tor >/dev/null 2>&1 \
        || echo "  note: could not install optional tor. Run: pkg install tor"
    fi
  fi
else
  BIN_DIR="$HOME/.local/bin"
fi
mkdir -p "$BIN_DIR"
for cmd_name in gin prometheus; do
  cat > "$BIN_DIR/$cmd_name" <<EOF
#!/usr/bin/env sh
exec "$VENV_PY" "$ROOT_DIR/cli.py" "\$@"
EOF
  chmod +x "$BIN_DIR/$cmd_name"
done

echo ""
echo "Installed shortcuts: $BIN_DIR/gin , $BIN_DIR/prometheus"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "Add to your shell profile (~/.bashrc or ~/.zshrc): export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac

echo ""
"$VENV_PY" "$ROOT_DIR/cli.py" --doctor || true

if [ "$IS_TERMUX" -eq 1 ]; then
  echo ""
  echo "=== Termux quick start ==="
  echo "  Run a local CPU-only model (auto-picks a phone-sized GGUF, ~1-3 GB):"
  echo "    $ROOT_DIR/.venv/bin/python $ROOT_DIR/cli.py --setup-models"
  echo "    $ROOT_DIR/.venv/bin/python $ROOT_DIR/cli.py --setup-models --serve   # launch llama-server on :8080"
  echo "  Or skip the phone GPU/RAM entirely and use a remote API:"
  echo "    $ROOT_DIR/.venv/bin/python $ROOT_DIR/cli.py --setup-online"
  echo "  /voice on Termux uses termux-microphone-record + ffmpeg + Whisper (bypasses"
  echo "  termux-speech-to-text, which crashes com.termux.api 0.54.1 on Android 17)."
  echo "  Install Termux:API from the same source as Termux, allow Microphone, and set"
  echo "  Battery to Unrestricted. Optional Tor guard: pkg install tor"
  echo "  Then just type: gin"
else
  echo ""
  echo "Setup complete! Launch from any directory with: gin   (or: prometheus)"
fi
