#!/usr/bin/env python3
"""Guided zero-friction wizard for setting up the E2EE Prometheus Vault & multi-device sync."""

from __future__ import annotations

import argparse
import getpass
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.settings import DEFAULT_SETTINGS_PATH, load_settings, save_settings, update_settings
from core.state import BASE_DIR, DATA_DIR
from engine.vault import (
    VAULT_FILENAME,
    cache_vault_passphrase,
    load_cached_passphrase,
    normalize_vault_key_cache,
    seal_local_vault,
    sync_remote_vault,
)
from scripts.init_env import upsert_env_text


def _prompt(text: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        ans = input(f"{text}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        return default
    return ans or default


def _prompt_secret(text: str) -> str:
    env_pw = os.environ.get("GIN_VAULT_PASSPHRASE", "").strip()
    if env_pw:
        return env_pw
    try:
        return getpass.getpass(f"{text}: ").strip()
    except (EOFError, KeyboardInterrupt):
        return ""


def _gh_authenticated_user() -> str:
    gh_bin = shutil.which("gh")
    if not gh_bin:
        return ""
    try:
        st = subprocess.run([gh_bin, "auth", "status"], capture_output=True, text=True, timeout=6.0)
        if st.returncode != 0:
            return ""
        who = subprocess.run([gh_bin, "api", "user", "--jq", ".login"], capture_output=True, text=True, timeout=6.0)
        if who.returncode == 0:
            return (who.stdout or "").strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def ensure_vault_ssh_key(
    *,
    ssh_dir: Path | None = None,
    git_host: str = "github.com",
    alias: str = "gin-vault",
) -> tuple[Path, str, bool]:
    """Generate dedicated vault ed25519 key (if missing) and add idempotent Host stanza in SSH config."""
    eff_ssh = ssh_dir or (Path.home() / ".ssh")
    eff_ssh.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(eff_ssh, 0o700)
    except OSError:
        pass

    priv = eff_ssh / "id_ed25519_gin_vault"
    pub = eff_ssh / "id_ed25519_gin_vault.pub"
    if not priv.is_file() or not pub.is_file():
        keygen = shutil.which("ssh-keygen")
        if not keygen:
            raise RuntimeError("ssh-keygen not found in PATH")
        proc = subprocess.run(
            [keygen, "-t", "ed25519", "-N", "", "-C", "prometheus-e2ee-vault", "-f", str(priv)],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        if proc.returncode != 0 or not pub.is_file():
            raise RuntimeError(f"ssh-keygen failed: {(proc.stderr or proc.stdout).strip()[:160]}")
        try:
            os.chmod(priv, 0o600)
            os.chmod(pub, 0o644)
        except OSError:
            pass

    cfg_p = eff_ssh / "config"
    existing_cfg = cfg_p.read_text(encoding="utf-8", errors="replace") if cfg_p.is_file() else ""
    added_stanza = False
    if not re.search(rf"(?m)^\s*Host\s+{re.escape(alias)}\s*$", existing_cfg):
        stanza = (
            f"\nHost {alias}\n"
            f"  HostName {git_host}\n"
            f"  User git\n"
            f"  IdentityFile {priv}\n"
            f"  IdentitiesOnly yes\n"
        )
        new_cfg = (existing_cfg.rstrip() + "\n" + stanza.lstrip("\n")) if existing_cfg.strip() else stanza.lstrip("\n")
        cfg_p.write_text(new_cfg, encoding="utf-8")
        try:
            os.chmod(cfg_p, 0o600)
        except OSError:
            pass
        added_stanza = True

    return priv, pub.read_text(encoding="utf-8", errors="replace").strip(), added_stanza


def _setup_git_remote_interactive() -> str:
    gh_user = _gh_authenticated_user()
    if gh_user:
        print(f"\n  [✓] GitHub CLI (`gh`) signed in as: {gh_user}")
        repo_name = _prompt("  Private GitHub vault repo name (owner/name or name)", f"{gh_user}/gin-vault")
        slug = repo_name if "/" in repo_name else f"{gh_user}/{repo_name}"
        gh_bin = shutil.which("gh") or "gh"
        view = subprocess.run([gh_bin, "repo", "view", slug], capture_output=True, text=True, timeout=10.0)
        if view.returncode != 0:
            create_ans = _prompt(f"  Create new PRIVATE GitHub repo '{slug}' now? (Y/n)", "y").lower()
            if create_ans in ("y", "yes"):
                cr = subprocess.run([gh_bin, "repo", "create", slug, "--private"], capture_output=True, text=True, timeout=20.0)
                if cr.returncode == 0:
                    print(f"  [✓] Created private repo: https://github.com/{slug}")
                else:
                    print(f"  [!] gh repo create note: {(cr.stderr or cr.stdout).strip()[:160]}")
        use_deploy = _prompt("  Configure isolated SSH deploy key (`~/.ssh/id_ed25519_gin_vault`)? (Y/n)", "y").lower()
        if use_deploy in ("y", "yes"):
            try:
                _priv, pub_txt, _added = ensure_vault_ssh_key()
                dk = subprocess.run(
                    [gh_bin, "repo", "deploy-key", "add", str(Path.home() / ".ssh" / "id_ed25519_gin_vault.pub"), "--repo", slug, "--title", "prometheus-vault", "--allow-write"],
                    capture_output=True,
                    text=True,
                    timeout=12.0,
                )
                if dk.returncode == 0:
                    print("  [✓] Added write-enabled deploy key automatically!")
                else:
                    print(f"  [·] Deploy key note: {(dk.stderr or dk.stdout).strip()[:140]}")
                    print(f"      Public key: {pub_txt}")
                return f"git:git@gin-vault:{slug}.git"
            except Exception as exc:
                print(f"  [!] SSH key setup note: {exc}")
        return f"git:https://github.com/{slug}.git"

    print("\n  Git Vault Options (without `gh` CLI):")
    print("    1. Generate isolated SSH key (`~/.ssh/id_ed25519_gin_vault`) + paste repo `owner/repo`")
    print("    2. Paste any existing Git repo URL (HTTPS or `git@...`)")
    sub = _prompt("  Choose (1/2)", "1")
    if sub == "1":
        git_host = _prompt("  Git host", "github.com")
        slug = _prompt("  Private repository (`owner/repo`, e.g. you/gin-vault)", "")
        if slug:
            priv, pub_txt, _added = ensure_vault_ssh_key(git_host=git_host)
            print("\n  Add this Deploy Key in your private repo (Settings -> Deploy keys -> Add + Allow write access):")
            print(f"    {pub_txt}")
            print(f"  (Keep {priv} backed up in KeePassXC to replicate easily on your next machine.)")
            _prompt("  Press Enter once added (or Enter to finish later)", "")
            return f"git:git@gin-vault:{slug}.git"
    url = _prompt("  Git remote URL (e.g. https://github.com/you/gin-vault.git)", "").strip()
    return f"git:{url}" if url and not url.startswith("git:") else url


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Guided setup for Prometheus E2EE Vault & cross-machine sync")
    parser.add_argument("--data-dir", default="", help="Override data directory (default: data/)")
    parser.add_argument("--settings-path", default="", help="Override settings.json path")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir).expanduser() if args.data_dir else DATA_DIR
    settings_path = Path(args.settings_path).expanduser() if args.settings_path else DEFAULT_SETTINGS_PATH
    cur_settings = load_settings(settings_path)
    env_path = BASE_DIR / ".env"

    print("=== Prometheus E2EE Vault & Sync Setup ===")
    print("  Encrypts memory.db, notes, sessions & settings locally (scrypt + AES-256-GCM).")
    print("  Your passphrase never leaves this machine; remote hosts only store opaque ciphertext.\n")

    print("  Choose remote backup/sync transport:")
    print("    1. Private Git repo (recommended, $0/mo, keeps commit history)")
    print("    2. Local / Syncthing / USB folder (`dir:...`)")
    print("    3. Home PC / VPS over SFTP (`sftp:user@host:/dir`)")
    print("    4. Local E2EE vault only (no remote sync yet)")
    choice = _prompt("  Choice (1-4)", "1")

    remote_spec = str(cur_settings.get("vault_remote") or "")
    if choice == "1":
        remote_spec = _setup_git_remote_interactive()
    elif choice == "2":
        d_path = _prompt("  Sync directory path", str(Path.home() / "Sync" / "prometheus-vault"))
        remote_spec = f"dir:{d_path}" if d_path else ""
    elif choice == "3":
        s_path = _prompt("  SFTP target (`user@host:/path/to/vault`)", "")
        remote_spec = f"sftp:{s_path}" if s_path and not s_path.startswith(("sftp:", "ssh:")) else s_path
    elif choice == "4":
        remote_spec = ""

    cache_mode = normalize_vault_key_cache(
        _prompt("  Key cache mode (`boot` = Linux keyring wiped on reboot | `session` | `off`)", str(cur_settings.get("vault_key_cache") or "boot"))
    )
    auto_sync = False
    if remote_spec:
        ans_auto = _prompt("  Auto pull-merge on launch and push on `/quit`? (Y/n)", "y").lower()
        auto_sync = ans_auto in ("y", "yes")

    pw = load_cached_passphrase(data_dir=data_dir, mode=cache_mode)
    if not pw:
        pw1 = _prompt_secret("\n  Vault passphrase (create new or enter existing to pull & merge)")
        if not pw1:
            print("  [vault] cancelled (empty passphrase).")
            return 1
        if not (data_dir / VAULT_FILENAME).is_file():
            pw2 = _prompt_secret("  Confirm passphrase")
            if pw1 != pw2:
                print("  [vault] passphrases did not match.")
                return 1
        pw = pw1

    seal_local_vault(pw, data_dir=data_dir, wipe_plaintext=False)
    cache_lbl = cache_vault_passphrase(pw, data_dir=data_dir, mode=cache_mode)

    cur_settings["vault_enabled"] = True
    cur_settings["vault_key_cache"] = cache_mode
    cur_settings["vault_remote"] = remote_spec
    cur_settings["vault_auto_sync"] = auto_sync
    update_settings(
        settings_path,
        {
            "vault_enabled": True,
            "vault_key_cache": cache_mode,
            "vault_remote": remote_spec,
            "vault_auto_sync": auto_sync,
        },
    )

    env_updates = {"GIN_VAULT_KEY_CACHE": cache_mode}
    if remote_spec:
        env_updates["GIN_VAULT_REMOTE"] = remote_spec
    env_path.parent.mkdir(parents=True, exist_ok=True)
    raw_env = env_path.read_text(encoding="utf-8", errors="replace") if env_path.is_file() else ""
    env_path.write_text(upsert_env_text(raw_env, env_updates), encoding="utf-8")
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass

    print(f"  [✓] Local E2EE vault sealed ({data_dir / VAULT_FILENAME}) | key_cache={cache_lbl}")
    if remote_spec:
        ok_s, msg_s = sync_remote_vault(
            remote_spec,
            pw,
            data_dir=data_dir,
            require_vpn=str(cur_settings.get("require_vpn") or "mullvad"),
        )
        print(f"  [{'✓' if ok_s else '!'}] Initial sync: {msg_s}")

    print("\n  Tip: Run `/vault sync` anytime, or `/vault lock` to wipe plaintext on disk before traveling.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
