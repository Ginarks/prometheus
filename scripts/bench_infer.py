#!/usr/bin/env python3
"""Repeatable release inference benchmark suite for prom-infer on local GGUF models."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROM_BIN = ROOT / "target" / "release" / "prom"
DEFAULT_MODELS = {
    "qwen4": Path("/home/ginarks/models/catalog/xl/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS-00001-of-00002.gguf"),
    "qwen3": Path("/home/ginarks/models/catalog/xs/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
    "mistral": Path("/home/ginarks/models/catalog/xl/Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE-00001-of-00002.gguf"),
}
CODE_UNIT = 'fn main() { let mut acc = 0u64; for i in 0..100 { acc += i * 3 + 1; } println!("{}", acc); }\n'
SHORT_PROMPT = "Write a fast Rust helper function to stream stdout without extra allocations."
METRICS_RE = re.compile(
    r"prompt=(\d+)t\s+gen=(\d+)t\s+\|\s+prefill=([0-9.]+)ms\s+\|\s+decode=([0-9.]+)ms\s+\(([0-9.]+)\s+tok/s\)"
)


def run_case(gguf: Path, label: str, prompt: str, max_tokens: int, profile: bool) -> None:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home())}
    if profile:
        env["PROM_PROFILE"] = "1"
    proc = subprocess.run(
        [str(PROM_BIN), "infer-run", "--gguf", str(gguf), "--prompt", prompt, "--max-tokens", str(max_tokens)],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(f"  {label:12s} FAILED (rc={proc.returncode}): {proc.stderr.strip().splitlines()[-1:]}")
        return
    m = METRICS_RE.search(proc.stdout)
    if not m:
        print(f"  {label:12s} (no metrics line)")
        return
    pt, gt, pre, dec, tps = m.groups()
    pt_tps = (int(pt) * 1000.0 / float(pre)) if float(pre) > 0 else 0.0
    print(f"  {label:12s} prompt={pt:>4s}t  gen={gt:>3s}t  prefill={pre:>8s}ms ({pt_tps:6.1f} tok/s)  decode={dec:>8s}ms ({tps} tok/s)")


def run_tier_eval(targets: list[str], max_tokens: int, profile: bool) -> None:
    print("\n=== Tier Eval: Code / Structured JSON ===")
    json_prompt = (
        "Output ONLY a valid JSON object (no markdown) with keys \"tool\" and \"path\" "
        "to inspect /etc/hosts using read_file."
    )
    for key in targets:
        gguf = DEFAULT_MODELS[key]
        if not gguf.exists():
            continue
        env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home())}
        if profile:
            env["PROM_PROFILE"] = "1"
        proc = subprocess.run(
            [str(PROM_BIN), "infer-run", "--gguf", str(gguf), "--prompt", json_prompt, "--max-tokens", str(max_tokens)],
            env=env,
            capture_output=True,
            text=True,
        )
        m = METRICS_RE.search(proc.stdout)
        tps = m.group(5) if m else "?"
        body = proc.stdout.split("\n> ", 1)[-1]
        if body.startswith(json_prompt):
            body = body[len(json_prompt):]
        body = body.strip().replace("\n", " ")[:110]
        print(f"  {key:8s} rc={proc.returncode} decode={tps:>6s} tok/s | {body}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark prom-infer release binary across prompt lengths")
    ap.add_argument("--model", choices=["qwen4", "qwen3", "mistral", "all"], default="qwen4")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--build", action="store_true", help="Rebuild release prom-cli before running")
    ap.add_argument("--profile", action="store_true", help="Enable PROM_PROFILE=1 stderr diagnostics")
    ap.add_argument("--tiers", action="store_true", help="Run cross-model JSON/tool tier comparison")
    args = ap.parse_args()

    if args.build or not PROM_BIN.exists():
        rc = subprocess.run(
            ["cargo", "build", "--manifest-path", str(ROOT / "Cargo.toml"), "--offline", "--release", "-p", "prom-cli"],
            check=False,
        ).returncode
        if rc != 0:
            return rc

    targets = ["qwen4", "qwen3", "mistral"] if args.model == "all" else [args.model]
    for key in targets:
        gguf = DEFAULT_MODELS[key]
        if not gguf.exists():
            print(f"[{key}] skipped (missing {gguf})")
            continue
        print(f"[{key}] {gguf.name}")
        if key == "qwen4":
            cases = [
                ("short13", SHORT_PROMPT),
                ("ctx123", CODE_UNIT * 3),
                ("ctx656", CODE_UNIT * 16),
                ("ctx984", CODE_UNIT * 24),
            ]
        else:
            cases = [("short13", SHORT_PROMPT)]
        for label, prompt in cases:
            run_case(gguf, label, prompt, args.max_tokens, args.profile)
    if args.tiers:
        run_tier_eval(targets, args.max_tokens, args.profile)
    return 0


if __name__ == "__main__":
    sys.exit(main())
