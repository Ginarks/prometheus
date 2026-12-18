#!/usr/bin/env python3
"""Interactive or default .env initializer shared by scripts/setup.sh and scripts/setup.ps1."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]


def parse_env_values(raw_text: str) -> dict[str, str]:
    """Read active KEY=VALUE pairs from an env file string."""
    vals: dict[str, str] = {}
    for line in (raw_text or "").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        vals[k.strip()] = v.strip()
    return vals


def upsert_env_text(raw_text: str, updates: dict[str, str]) -> str:
    """Update or uncomment KEY=VALUE lines while preserving unrelated comments and keys."""
    lines = (raw_text or "").splitlines()
    applied: set[str] = set()
    out: list[str] = []

    for line in lines:
        s = line.strip()
        matched_key = None
        for key in updates:
            if re.match(rf"^(?:#\s*)?{re.escape(key)}\s*=", s):
                matched_key = key
                break
        if matched_key is not None and matched_key not in applied:
            out.append(f"{matched_key}={updates[matched_key]}")
            applied.add(matched_key)
        else:
            out.append(line)

    missing = [k for k in updates if k not in applied]
    if missing:
        if out and out[-1].strip():
            out.append("")
        out.append("# Custom settings added by init_env")
        for key in missing:
            out.append(f"{key}={updates[key]}")

    return "\n".join(out).rstrip() + "\n"


def _ask(label: str, default: str) -> str:
    prompt = f"  {label} [{default}]: " if default else f"  {label}: "
    raw = input(prompt).strip()
    return raw if raw else default


def run_wizard(env_path: Path, example_path: Path, *, configure: bool = False, defaults: bool = False) -> None:
    created = False
    if not env_path.is_file():
        if example_path.is_file():
            shutil.copy2(example_path, env_path)
            created = True
            print(f"Created {env_path} from {example_path.name}.")
        else:
            env_path.write_text("", encoding="utf-8")
            created = True

    if defaults or (not configure and not created) or (not configure and not sys.stdin.isatty()):
        if not created:
            print("Keeping existing .env untouched (pass --configure to customize).")
        return

    if not sys.stdin.isatty():
        print("Non-interactive terminal; leaving .env unchanged.")
        return

    if created and not configure:
        ans = input("Customize agent name, defaults, and local model URL now? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("Using defaults from .env.example.")
            return

    current_raw = env_path.read_text(encoding="utf-8", errors="replace")
    cur = parse_env_values(current_raw)

    print("\n--- gintools Setup Wizard (press Enter to keep [default]) ---")
    agent_name = _ask("Agent name", cur.get("GIN_AGENT_NAME", "prometheus"))
    prompt_lbl = _ask("Prompt label", cur.get("GIN_PROMPT", "gin"))
    autonomy = _ask("Default autonomy (cautious/autonomous/unleashed)", cur.get("GIN_DEFAULT_AUTONOMY", "cautious")).lower()
    if autonomy not in ("cautious", "autonomous", "unleashed"):
        autonomy = "cautious"

    srv_url = _ask(
        "Local server URL (e.g. :8080 llama-server, :11434 Ollama)",
        cur.get("GIN_LLAMA_SERVER_URL", "http://127.0.0.1:8080"),
    )
    llama_cmd = _ask(
        "Managed llama-server command (blank = adopt running server URL)",
        cur.get("GIN_LLAMA_CMD", ""),
    )
    ctx_val = _ask("Context length (GIN_LLAMA_CTX)", cur.get("GIN_LLAMA_CTX", "8192"))
    prefer_dev = _ask(
        "Compute/VRAM preference (default/gpu/balanced/cpu/cpu-only)",
        cur.get("GIN_PREFER_DEVICE", "default"),
    ).lower()
    if prefer_dev not in ("default", "gpu", "balanced", "cpu", "cpu-only"):
        prefer_dev = "default"
    spec_mode = _ask(
        "Speculative n-gram decoding (default/ngram/ngram-strict/off)",
        cur.get("GIN_SPEC_MODE", "default"),
    ).lower()
    if spec_mode not in ("default", "ngram", "ngram-strict", "ngram-cache", "ngram-simple", "off"):
        spec_mode = "default"
    auto_test = _ask(
        "Run affected unit tests automatically after edits (0/1)",
        cur.get("GIN_AUTO_TEST", "0"),
    ).lower()
    auto_test_val = "1" if auto_test in ("1", "y", "yes", "true", "on") else "0"
    max_subturns = _ask("Max subturns per step", cur.get("GIN_MAX_SUBTURNS", "10"))
    tor_mode = _ask("Tor routing mode (auto/required/off)", cur.get("GIN_WEB_TOR", "auto")).lower()
    if tor_mode not in ("auto", "required", "off"):
        tor_mode = "auto"
    persona = _ask("Optional custom system persona instruction", cur.get("GIN_PERSONA", ""))

    updates: dict[str, str] = {
        "GIN_AGENT_NAME": agent_name,
        "GIN_PROMPT": prompt_lbl,
        "GIN_DEFAULT_AUTONOMY": autonomy,
        "GIN_LLAMA_SERVER_URL": srv_url,
        "GIN_LLAMA_CTX": ctx_val,
        "GIN_PREFER_DEVICE": prefer_dev,
        "GIN_SPEC_MODE": spec_mode,
        "GIN_AUTO_TEST": auto_test_val,
        "GIN_MAX_SUBTURNS": max_subturns,
        "GIN_WEB_TOR": tor_mode,
    }
    if llama_cmd:
        updates["GIN_LLAMA_CMD"] = llama_cmd
    if persona:
        updates["GIN_PERSONA"] = persona

    env_path.write_text(upsert_env_text(current_raw, updates), encoding="utf-8")
    print(f"Saved configuration to {env_path}. Run `python3 scripts/doctor.py` to verify setup.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Initialize or configure .env for gintools")
    parser.add_argument("--configure", action="store_true", help="Run interactive configuration wizard")
    parser.add_argument("--defaults", action="store_true", help="Copy defaults silently without prompting")
    parser.add_argument("--env", default=str(ROOT_DIR / ".env"), help="Target .env file path")
    parser.add_argument("--example", default=str(ROOT_DIR / ".env.example"), help="Template .env.example path")
    args = parser.parse_args(argv)
    run_wizard(Path(args.env), Path(args.example), configure=args.configure, defaults=args.defaults)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
