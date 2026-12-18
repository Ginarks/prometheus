#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

INIT_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --configure|--defaults) INIT_ARGS+=("$arg") ;;
    -h|--help)
      echo "Usage: ./scripts/setup.sh [--configure | --defaults]"
      echo "  --configure  Run interactive .env customization wizard"
      echo "  --defaults   Skip prompts and copy .env.example if .env is missing"
      exit 0
      ;;
  esac
done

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
  "$VENV_PY" -m pip install -e . || "$VENV_PY" -m pip install "rich>=13.0"
fi

"$VENV_PY" "$ROOT_DIR/scripts/init_env.py" "${INIT_ARGS[@]}"

echo ""
echo "Detected local runtimes:"
if command -v llama-server >/dev/null 2>&1; then
  echo "  - llama-server: $(command -v llama-server)"
else
  echo "  - llama-server: not on PATH (set GIN_LLAMA_CMD in .env or start an external server)"
fi
if command -v ollama >/dev/null 2>&1; then
  echo "  - ollama: $(command -v ollama) (external URL example: GIN_LLAMA_SERVER_URL=http://127.0.0.1:11434)"
fi

BIN_DIR="$HOME/.local/bin"
mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/gin" <<EOF
#!/usr/bin/env sh
exec "$VENV_PY" "$ROOT_DIR/cli.py" "\$@"
EOF
chmod +x "$BIN_DIR/gin"

echo ""
echo "Installed shortcut: $BIN_DIR/gin"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "Add to your shell profile (~/.bashrc or ~/.zshrc): export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac

echo "Setup complete! Launch gintools from any directory with:"
echo "  gin"
echo "Or with options:"
echo "  gin --autonomy cautious --worktree"
