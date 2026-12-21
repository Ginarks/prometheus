"""Zero-knowledge E2EE local + remote vault, per-boot Linux keyctl cache, and additive union sync."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import hmac
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import struct
import subprocess
import tempfile
import urllib.error
import urllib.request
from typing import Any

from core.state import DATA_DIR

VALID_VAULT_KEY_CACHE: tuple[str, ...] = ("boot", "session", "off")
VAULT_MAGIC = b"GINVLT01"
VAULT_FILENAME = "vault.enc"
_SCRYPT_N = 32768
_SCRYPT_R = 8
_SCRYPT_P = 1

_SESSION_KEY_CACHE: dict[str, str] = {}


def normalize_vault_key_cache(value: str | None) -> str:
    norm = (value or "boot").strip().lower()
    if norm in ("keyring", "per-boot", "per_boot", "1", "true", "on"):
        return "boot"
    if norm in ("ram", "memory", "proc"):
        return "session"
    if norm in ("none", "0", "false", "disabled", "never"):
        return "off"
    return norm if norm in VALID_VAULT_KEY_CACHE else "boot"


def _vault_scope_id(data_dir: Path) -> str:
    return hashlib.sha256(str(data_dir.resolve()).encode("utf-8")).hexdigest()[:12]


def _keyctl_desc(data_dir: Path) -> str:
    return f"gin_vault:{_vault_scope_id(data_dir)}"


def _derive_keys(passphrase: str, salt: bytes, *, n: int = _SCRYPT_N, r: int = _SCRYPT_R, p: int = _SCRYPT_P) -> tuple[bytes, bytes]:
    if not passphrase:
        raise ValueError("vault passphrase must not be empty")
    need_mem = max(64 * 1024 * 1024, 256 * max(1, int(n)) * max(1, int(r)))
    dk = hashlib.scrypt(passphrase.encode("utf-8"), salt=salt, n=n, r=r, p=p, maxmem=need_mem, dklen=64)
    return dk[:32], dk[32:64]


def _has_cryptography_aesgcm() -> bool:
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: F401
        # Test import is not enough on this platform, must test instantiation
        AESGCM(b"\x00" * 32)
        return True
    except (ImportError, RuntimeError, Exception):
        return False


def _has_pycryptodomex_aesgcm() -> bool:
    try:
        from Cryptodome.Cipher import AES  # noqa: F401
        return True
    except ImportError:
        return False


def encrypt_vault_bytes(plaintext: bytes, passphrase: str) -> bytes:
    """Encrypt `plaintext` with scrypt + AEAD (`AES-256-GCM` or Encrypt-then-MAC OpenSSL CTR fallback)."""
    salt = os.urandom(16)
    enc_key, mac_key = _derive_keys(passphrase, salt)
    compressed = gzip.compress(plaintext, compresslevel=6)

    if _has_cryptography_aesgcm():
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        iv = os.urandom(12)
        aad = VAULT_MAGIC + salt + iv
        ct = AESGCM(enc_key).encrypt(iv, compressed, aad)
    elif _has_pycryptodomex_aesgcm():
        from Cryptodome.Cipher import AES
        iv = os.urandom(12)
        aad = VAULT_MAGIC + salt + iv
        cipher = AES.new(enc_key, AES.MODE_GCM, nonce=iv)
        cipher.update(aad)
        ct = cipher.encrypt(compressed) + cipher.digest()
    else:
        # Fallback to OpenSSL CTR
        openssl_bin = shutil.which("openssl")
        if not openssl_bin:
            raise RuntimeError("install `cryptography` or `pycryptodomex` for vault encryption")
        iv = os.urandom(16)
        proc = subprocess.run(
            [openssl_bin, "enc", "-aes-256-ctr", "-K", enc_key.hex(), "-iv", iv.hex(), "-nosalt"],
            input=compressed,
            capture_output=True,
            timeout=30,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"openssl encryption failed: {(proc.stderr or b'').decode('utf-8', 'replace')[:120]}")
        ct = proc.stdout
        mac = hmac.new(mac_key, VAULT_MAGIC + salt + iv + ct, hashlib.sha256).digest()
        hdr = {
            "v": 1,
            "kdf": "scrypt",
            "n": _SCRYPT_N,
            "r": _SCRYPT_R,
            "p": _SCRYPT_P,
            "salt": base64.b64encode(salt).decode("ascii"),
            "alg": "openssl-aes256ctr-hmac",
            "iv": base64.b64encode(iv).decode("ascii"),
            "tag": base64.b64encode(mac).decode("ascii"),
        }
        hdr_b = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
        return VAULT_MAGIC + struct.pack(">I", len(hdr_b)) + hdr_b + ct

    # Common header for AES-GCM providers
    hdr = {
        "v": 1,
        "kdf": "scrypt",
        "n": _SCRYPT_N,
        "r": _SCRYPT_R,
        "p": _SCRYPT_P,
        "salt": base64.b64encode(salt).decode("ascii"),
        "alg": "aes-256-gcm",
        "iv": base64.b64encode(iv).decode("ascii"),
    }
    hdr_b = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return VAULT_MAGIC + struct.pack(">I", len(hdr_b)) + hdr_b + ct

    openssl_bin = shutil.which("openssl")
    if not openssl_bin:
        raise RuntimeError("install `cryptography` (recommended) or `openssl` CLI for vault encryption")

    iv = os.urandom(16)
    proc = subprocess.run(
        [openssl_bin, "enc", "-aes-256-ctr", "-K", enc_key.hex(), "-iv", iv.hex(), "-nosalt"],
        input=compressed,
        capture_output=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"openssl encryption failed: {(proc.stderr or b'').decode('utf-8', 'replace')[:120]}")
    ct = proc.stdout
    mac = hmac.new(mac_key, VAULT_MAGIC + salt + iv + ct, hashlib.sha256).digest()
    hdr = {
        "v": 1,
        "kdf": "scrypt",
        "n": _SCRYPT_N,
        "r": _SCRYPT_R,
        "p": _SCRYPT_P,
        "salt": base64.b64encode(salt).decode("ascii"),
        "alg": "openssl-aes256ctr-hmac",
        "iv": base64.b64encode(iv).decode("ascii"),
        "tag": base64.b64encode(mac).decode("ascii"),
    }
    hdr_b = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return VAULT_MAGIC + struct.pack(">I", len(hdr_b)) + hdr_b + ct


def decrypt_vault_bytes(blob: bytes, passphrase: str) -> bytes:
    """Authenticate and decrypt a `GINVLT01` vault blob; raises `ValueError` on wrong passphrase or tampering."""
    if len(blob) < len(VAULT_MAGIC) + 4 or blob[: len(VAULT_MAGIC)] != VAULT_MAGIC:
        raise ValueError("invalid vault header magic")
    hdr_len = struct.unpack(">I", blob[len(VAULT_MAGIC) : len(VAULT_MAGIC) + 4])[0]
    hdr_end = len(VAULT_MAGIC) + 4 + hdr_len
    if hdr_len <= 0 or hdr_end > len(blob):
        raise ValueError("corrupted vault header length")
    try:
        hdr = json.loads(blob[len(VAULT_MAGIC) + 4 : hdr_end].decode("utf-8"))
        salt = base64.b64decode(hdr["salt"])
        iv = base64.b64decode(hdr["iv"])
        n = int(hdr.get("n", _SCRYPT_N))
        r = int(hdr.get("r", _SCRYPT_R))
        p = int(hdr.get("p", _SCRYPT_P))
    except Exception as exc:
        raise ValueError(f"malformed vault metadata: {exc}") from exc

    ct = blob[hdr_end:]
    enc_key, mac_key = _derive_keys(passphrase, salt, n=n, r=r, p=p)
    alg = str(hdr.get("alg") or "")

    if alg == "aes-256-gcm":
        aad = VAULT_MAGIC + salt + iv
        if _has_cryptography_aesgcm():
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            try:
                compressed = AESGCM(enc_key).decrypt(iv, ct, aad)
            except Exception as exc:
                raise ValueError("wrong passphrase or corrupted/tampered vault") from exc
        elif _has_pycryptodomex_aesgcm():
            from Cryptodome.Cipher import AES
            try:
                # PyCryptodomex expects tag separately. ciphertext is ct[:-16], tag is ct[-16:]
                cipher = AES.new(enc_key, AES.MODE_GCM, nonce=iv)
                cipher.update(aad)
                compressed = cipher.decrypt_and_verify(ct[:-16], ct[-16:])
            except Exception as exc:
                raise ValueError("wrong passphrase or corrupted/tampered vault") from exc
        else:
            raise RuntimeError("this vault uses AES-256-GCM — install `cryptography` or `pycryptodomex`")
        return gzip.decompress(compressed)

    if alg == "openssl-aes256ctr-hmac":
        openssl_bin = shutil.which("openssl")
        if not openssl_bin:
            raise RuntimeError("openssl CLI missing for legacy vault decryption")
        try:
            expected_mac = base64.b64decode(hdr["tag"])
        except Exception as exc:
            raise ValueError("missing MAC tag") from exc
        actual_mac = hmac.new(mac_key, VAULT_MAGIC + salt + iv + ct, hashlib.sha256).digest()
        if not hmac.compare_digest(expected_mac, actual_mac):
            raise ValueError("wrong passphrase or corrupted/tampered vault")
        proc = subprocess.run(
            [openssl_bin, "enc", "-d", "-aes-256-ctr", "-K", enc_key.hex(), "-iv", iv.hex(), "-nosalt"],
            input=ct,
            capture_output=True,
            timeout=30,
        )
        if proc.returncode != 0:
            raise ValueError("openssl decryption failed")
        return gzip.decompress(proc.stdout)

    raise ValueError(f"unsupported vault cipher algorithm: {alg}")


def cache_vault_passphrase(passphrase: str, *, data_dir: Path = DATA_DIR, mode: str = "boot") -> str:
    """Cache unlocked passphrase in process RAM and (when `boot`) Linux kernel `@u` user keyring via stdin."""
    eff = normalize_vault_key_cache(mode)
    scope = _vault_scope_id(data_dir)
    if eff == "off":
        clear_cached_passphrase(data_dir=data_dir)
        return "off"
    _SESSION_KEY_CACHE[scope] = passphrase
    if eff == "boot":
        keyctl_bin = shutil.which("keyctl")
        if keyctl_bin:
            desc = _keyctl_desc(data_dir)
            try:
                proc = subprocess.run(
                    [keyctl_bin, "padd", "user", desc, "@u"],
                    input=passphrase.encode("utf-8"),
                    capture_output=True,
                    timeout=3.0,
                )
                if proc.returncode == 0:
                    return "boot (kernel keyring @u)"
            except (OSError, subprocess.TimeoutExpired):
                pass
    return "session (RAM)"


def load_cached_passphrase(*, data_dir: Path = DATA_DIR, mode: str = "boot") -> str:
    """Load cached vault passphrase from RAM or Linux kernel `@u` keyring when permitted."""
    eff = normalize_vault_key_cache(mode)
    if eff == "off":
        return ""
    scope = _vault_scope_id(data_dir)
    in_ram = _SESSION_KEY_CACHE.get(scope, "")
    if in_ram:
        return in_ram
    if eff == "boot":
        keyctl_bin = shutil.which("keyctl")
        if keyctl_bin:
            desc = _keyctl_desc(data_dir)
            try:
                req = subprocess.run(
                    [keyctl_bin, "request", "user", desc, "@u"],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
                if req.returncode == 0 and req.stdout.strip().isdigit():
                    pipe = subprocess.run(
                        [keyctl_bin, "pipe", req.stdout.strip()],
                        capture_output=True,
                        timeout=3.0,
                    )
                    if pipe.returncode == 0 and pipe.stdout:
                        secret = pipe.stdout.decode("utf-8", errors="strict")
                        _SESSION_KEY_CACHE[scope] = secret
                        return secret
            except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError):
                pass
    return ""


def clear_cached_passphrase(*, data_dir: Path = DATA_DIR) -> None:
    """Wipe cached passphrase from process RAM and Linux kernel `@u` user keyring."""
    scope = _vault_scope_id(data_dir)
    _SESSION_KEY_CACHE.pop(scope, None)
    keyctl_bin = shutil.which("keyctl")
    if keyctl_bin:
        desc = _keyctl_desc(data_dir)
        try:
            req = subprocess.run(
                [keyctl_bin, "request", "user", desc, "@u"],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if req.returncode == 0 and req.stdout.strip().isdigit():
                subprocess.run([keyctl_bin, "unlink", req.stdout.strip(), "@u"], capture_output=True, timeout=3.0)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _open_notes_db(notes_db_path: Path) -> sqlite3.Connection:
    notes_db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(notes_db_path), timeout=10.0)
    already = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='notes'").fetchone()
    if already:
        return conn
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            slug TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            path TEXT NOT NULL,
            body TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
            slug,
            title,
            body,
            content='notes',
            content_rowid='id'
        );

        CREATE TRIGGER IF NOT EXISTS notes_ai AFTER INSERT ON notes BEGIN
            INSERT INTO notes_fts(rowid, slug, title, body)
            VALUES (new.id, new.slug, new.title, new.body);
        END;

        CREATE TRIGGER IF NOT EXISTS notes_ad AFTER DELETE ON notes BEGIN
            INSERT INTO notes_fts(notes_fts, rowid, slug, title, body)
            VALUES ('delete', old.id, old.slug, old.title, old.body);
        END;

        CREATE TRIGGER IF NOT EXISTS notes_au AFTER UPDATE ON notes BEGIN
            INSERT INTO notes_fts(notes_fts, rowid, slug, title, body)
            VALUES ('delete', old.id, old.slug, old.title, old.body);
            INSERT INTO notes_fts(rowid, slug, title, body)
            VALUES (new.id, new.slug, new.title, new.body);
        END;
        """
    )
    return conn


def export_vault_payload(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Snapshot memories, tool patterns, notes DB + markdown files, sessions, memory.md, and settings."""
    memories: list[dict[str, Any]] = []
    tool_patterns: list[dict[str, Any]] = []
    mem_db = data_dir / "memory.db"
    if mem_db.is_file():
        conn = sqlite3.connect(str(mem_db), timeout=10.0)
        try:
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "memories" in tbls:
                for kind, scope, key_text, content, chash, updated_at in conn.execute(
                    "SELECT kind, scope, key_text, content, content_hash, updated_at FROM memories"
                ):
                    memories.append(
                        {
                            "kind": str(kind or "fact"),
                            "scope": str(scope or "global"),
                            "key_text": str(key_text or ""),
                            "content": str(content or ""),
                            "content_hash": str(chash or ""),
                            "updated_at": str(updated_at or ""),
                        }
                    )
            if "tool_patterns" in tbls:
                for tool, outcome, sig, created_at, cnt in conn.execute(
                    "SELECT tool, outcome, signature, created_at, count FROM tool_patterns"
                ):
                    tool_patterns.append(
                        {
                            "tool": str(tool or ""),
                            "outcome": str(outcome or ""),
                            "signature": str(sig or ""),
                            "created_at": str(created_at or ""),
                            "count": int(cnt or 1),
                        }
                    )
        finally:
            conn.close()

    notes_rows: list[dict[str, Any]] = []
    notes_db = data_dir / "notes.db"
    if notes_db.is_file():
        conn = sqlite3.connect(str(notes_db), timeout=10.0)
        try:
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "notes" in tbls:
                for slug, title, path_s, body, updated_at in conn.execute(
                    "SELECT slug, title, path, body, updated_at FROM notes"
                ):
                    notes_rows.append(
                        {
                            "slug": str(slug or ""),
                            "title": str(title or ""),
                            "path": str(path_s or ""),
                            "body": str(body or ""),
                            "updated_at": str(updated_at or ""),
                        }
                    )
        finally:
            conn.close()

    note_files: dict[str, str] = {}
    notes_dir = data_dir / "notes"
    if notes_dir.is_dir():
        for p in sorted(notes_dir.glob("*.md")):
            if p.is_file():
                note_files[p.name] = p.read_text(encoding="utf-8", errors="replace")

    sessions: dict[str, Any] = {}
    sess_dir = data_dir / "sessions"
    if sess_dir.is_dir():
        for p in sorted(sess_dir.glob("*.json")):
            if p.is_file():
                try:
                    sessions[p.name] = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    pass

    memory_md = ""
    mem_md_p = data_dir / "memory.md"
    if mem_md_p.is_file():
        memory_md = mem_md_p.read_text(encoding="utf-8", errors="replace")

    settings_obj: dict[str, Any] = {}
    set_p = data_dir / "settings.json"
    if set_p.is_file():
        try:
            raw_s = json.loads(set_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(raw_s, dict):
                settings_obj = raw_s
        except Exception:
            pass

    return {
        "v": 1,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": socket.gethostname(),
        "memories": memories,
        "tool_patterns": tool_patterns,
        "notes_rows": notes_rows,
        "note_files": note_files,
        "sessions": sessions,
        "memory_md": memory_md,
        "settings": settings_obj,
    }


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:8]


def _merge_text_lines(local_txt: str, remote_txt: str) -> str:
    if not remote_txt.strip():
        return local_txt
    if not local_txt.strip():
        return remote_txt
    if remote_txt.strip() == local_txt.strip():
        return local_txt
    local_lines = set(local_txt.splitlines())
    extras = [ln for ln in remote_txt.splitlines() if ln.strip() and ln not in local_lines]
    if not extras:
        return local_txt
    sep = "\n" if local_txt.endswith("\n") else "\n\n"
    return local_txt + sep + "\n".join(extras) + "\n"


def merge_vault_payloads(local_p: dict[str, Any], remote_p: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """Additive, non-destructive union merge across local and remote vault snapshots."""
    stats = {"memories_added": 0, "notes_added": 0, "sessions_added": 0, "conflicts_preserved": 0}

    # 1. Memories by content_hash
    mem_map: dict[str, dict[str, Any]] = {}
    for row in local_p.get("memories") or []:
        h = str(row.get("content_hash") or hashlib.sha256(str(row.get("content") or "").encode()).hexdigest())
        mem_map[h] = {**row, "content_hash": h}
    for row in remote_p.get("memories") or []:
        h = str(row.get("content_hash") or hashlib.sha256(str(row.get("content") or "").encode()).hexdigest())
        if h not in mem_map:
            mem_map[h] = {**row, "content_hash": h}
            stats["memories_added"] += 1
        elif str(row.get("updated_at") or "") > str(mem_map[h].get("updated_at") or ""):
            mem_map[h] = {**row, "content_hash": h}

    # 2. Tool patterns by (tool, outcome, signature)
    pat_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in (local_p.get("tool_patterns") or []) + (remote_p.get("tool_patterns") or []):
        key = (str(row.get("tool") or ""), str(row.get("outcome") or ""), str(row.get("signature") or ""))
        cur = pat_map.get(key)
        if cur is None:
            pat_map[key] = dict(row)
        else:
            cur["count"] = max(int(cur.get("count") or 1), int(row.get("count") or 1))
            if str(row.get("created_at") or "") > str(cur.get("created_at") or ""):
                cur["created_at"] = row["created_at"]

    # 3. Notes DB rows by slug (preserve diverging versions cleanly as conflict slugs)
    note_row_map: dict[str, dict[str, Any]] = {
        str(r.get("slug") or ""): dict(r)
        for r in (local_p.get("notes_rows") or [])
        if str(r.get("slug") or "")
    }
    for r in remote_p.get("notes_rows") or []:
        slug = str(r.get("slug") or "")
        if not slug:
            continue
        if slug not in note_row_map:
            note_row_map[slug] = dict(r)
            stats["notes_added"] += 1
            continue
        cur = note_row_map[slug]
        if str(cur.get("body") or "") != str(r.get("body") or ""):
            newer_remote = str(r.get("updated_at") or "") > str(cur.get("updated_at") or "")
            winner, loser = (dict(r), cur) if newer_remote else (cur, dict(r))
            note_row_map[slug] = winner
            c_slug = f"{slug}--conflict-{_short_hash(str(loser.get('body') or ''))}"
            if c_slug not in note_row_map:
                loser_copy = dict(loser)
                loser_copy["slug"] = c_slug
                loser_copy["title"] = f"{loser.get('title') or slug} (synced copy)"
                note_row_map[c_slug] = loser_copy
                stats["conflicts_preserved"] += 1

    # 4. Markdown note files by filename
    note_files: dict[str, str] = {k: str(v) for k, v in (local_p.get("note_files") or {}).items()}
    for fname, body in (remote_p.get("note_files") or {}).items():
        if fname not in note_files:
            note_files[fname] = str(body)
        elif note_files[fname] != str(body):
            stem, ext = os.path.splitext(fname)
            c_name = f"{stem}.conflict-{_short_hash(str(body))}{ext or '.md'}"
            if c_name not in note_files:
                note_files[c_name] = str(body)
                stats["conflicts_preserved"] += 1

    # 5. Chat sessions by filename (preserve diverged branches without losing turns)
    sessions: dict[str, Any] = dict(local_p.get("sessions") or {})
    for fname, s_obj in (remote_p.get("sessions") or {}).items():
        if fname not in sessions:
            sessions[fname] = s_obj
            stats["sessions_added"] += 1
        elif json.dumps(sessions[fname], sort_keys=True) != json.dumps(s_obj, sort_keys=True):
            l_msgs = len((sessions[fname].get("messages") or []) if isinstance(sessions[fname], dict) else [])
            r_msgs = len((s_obj.get("messages") or []) if isinstance(s_obj, dict) else [])
            l_ts = str((sessions[fname].get("updated_at") or "") if isinstance(sessions[fname], dict) else "")
            r_ts = str((s_obj.get("updated_at") or "") if isinstance(s_obj, dict) else "")
            winner, loser = (s_obj, sessions[fname]) if (r_msgs, r_ts) > (l_msgs, l_ts) else (sessions[fname], s_obj)
            sessions[fname] = winner
            stem, ext = os.path.splitext(fname)
            c_name = f"{stem}.conflict-{_short_hash(json.dumps(loser, sort_keys=True))}{ext or '.json'}"
            if c_name not in sessions:
                sessions[c_name] = loser
                stats["conflicts_preserved"] += 1

    merged_settings = dict(remote_p.get("settings") or {})
    merged_settings.update(local_p.get("settings") or {})

    merged = {
        "v": 1,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": socket.gethostname(),
        "memories": sorted(mem_map.values(), key=lambda x: str(x.get("updated_at") or "")),
        "tool_patterns": list(pat_map.values()),
        "notes_rows": list(note_row_map.values()),
        "note_files": note_files,
        "sessions": sessions,
        "memory_md": _merge_text_lines(str(local_p.get("memory_md") or ""), str(remote_p.get("memory_md") or "")),
        "settings": merged_settings,
    }
    return merged, stats


def _write_rolling_backup(data_dir: Path) -> Path | None:
    """Create a rolling pre-merge snapshot under `data/backups/`, keeping latest 5."""
    has_data = any((data_dir / name).exists() for name in ("memory.db", "notes.db", "sessions", "notes"))
    if not has_data:
        return None
    backups_dir = data_dir / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    snap_p = backups_dir / f"pre_sync_{ts}.json.gz"
    snap_bytes = gzip.compress(json.dumps(export_vault_payload(data_dir), separators=(",", ":")).encode("utf-8"))
    snap_p.write_bytes(snap_bytes)
    try:
        os.chmod(snap_p, 0o600)
    except OSError:
        pass
    existing = sorted(backups_dir.glob("pre_sync_*.json.gz"))
    for old in existing[:-5]:
        old.unlink(missing_ok=True)
    return snap_p


def apply_vault_payload(payload: dict[str, Any], data_dir: Path = DATA_DIR, *, make_backup: bool = True) -> Path | None:
    """Write a decrypted/merged vault payload atomically into local `data_dir`."""
    from engine.memory_ops import _open_memory_db

    data_dir.mkdir(parents=True, exist_ok=True)
    backup_p = _write_rolling_backup(data_dir) if make_backup else None

    mem_db = data_dir / "memory.db"
    conn = _open_memory_db(mem_db)
    try:
        for row in payload.get("memories") or []:
            content = str(row.get("content") or "").strip()
            if not content:
                continue
            chash = str(row.get("content_hash") or hashlib.sha256(content.encode("utf-8")).hexdigest())
            conn.execute(
                """
                INSERT INTO memories(kind, scope, key_text, content, content_hash, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(content_hash) DO UPDATE SET
                    updated_at = MAX(memories.updated_at, excluded.updated_at)
                """,
                (
                    str(row.get("kind") or "fact"),
                    str(row.get("scope") or "global"),
                    str(row.get("key_text") or ""),
                    content,
                    chash,
                    str(row.get("updated_at") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")),
                ),
            )
        existing_pats = {
            (r[0], r[1], r[2]): r[3]
            for r in conn.execute("SELECT tool, outcome, signature, count FROM tool_patterns")
        }
        for pat in payload.get("tool_patterns") or []:
            key = (str(pat.get("tool") or ""), str(pat.get("outcome") or ""), str(pat.get("signature") or ""))
            if not key[0]:
                continue
            cnt = int(pat.get("count") or 1)
            if key not in existing_pats:
                conn.execute(
                    "INSERT INTO tool_patterns(tool, outcome, signature, created_at, count) VALUES (?, ?, ?, ?, ?)",
                    (key[0], key[1], key[2], str(pat.get("created_at") or ""), cnt),
                )
            elif cnt > int(existing_pats[key] or 0):
                conn.execute(
                    "UPDATE tool_patterns SET count = ? WHERE tool = ? AND outcome = ? AND signature = ?",
                    (cnt, key[0], key[1], key[2]),
                )
        conn.commit()
    finally:
        conn.close()

    notes_db = data_dir / "notes.db"
    n_rows = payload.get("notes_rows") or []
    if n_rows or notes_db.exists():
        n_conn = _open_notes_db(notes_db)
        try:
            for nr in n_rows:
                slug = str(nr.get("slug") or "").strip()
                if not slug:
                    continue
                n_conn.execute(
                    """
                    INSERT INTO notes(slug, title, path, body, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(slug) DO UPDATE SET
                        title = excluded.title,
                        path = excluded.path,
                        body = excluded.body,
                        updated_at = MAX(notes.updated_at, excluded.updated_at)
                    """,
                    (
                        slug,
                        str(nr.get("title") or slug),
                        str(nr.get("path") or str((data_dir / "notes" / f"{slug}.md"))),
                        str(nr.get("body") or ""),
                        str(nr.get("updated_at") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")),
                    ),
                )
            n_conn.commit()
        finally:
            n_conn.close()

    notes_dir = data_dir / "notes"
    if payload.get("note_files"):
        notes_dir.mkdir(parents=True, exist_ok=True)
        for fname, txt in (payload.get("note_files") or {}).items():
            safe_name = os.path.basename(fname)
            if safe_name:
                (notes_dir / safe_name).write_text(str(txt), encoding="utf-8")

    sess_dir = data_dir / "sessions"
    if payload.get("sessions"):
        sess_dir.mkdir(parents=True, exist_ok=True)
        for fname, obj in (payload.get("sessions") or {}).items():
            safe_name = os.path.basename(fname)
            if safe_name:
                (sess_dir / safe_name).write_text(json.dumps(obj, indent=2), encoding="utf-8")

    if payload.get("memory_md"):
        (data_dir / "memory.md").write_text(str(payload["memory_md"]), encoding="utf-8")

    if payload.get("settings") and isinstance(payload["settings"], dict):
        set_p = data_dir / "settings.json"
        if not set_p.is_file():
            set_p.write_text(json.dumps(payload["settings"], indent=2), encoding="utf-8")
    return backup_p


def _secure_unlink(path: Path) -> None:
    """Best-effort overwrite-with-zeros then unlink plaintext file."""
    if not path.is_file():
        return
    try:
        sz = path.stat().st_size
        if 0 < sz <= 32 * 1024 * 1024:
            with open(path, "r+b") as fh:
                fh.write(b"\x00" * sz)
                fh.flush()
    except OSError:
        pass
    path.unlink(missing_ok=True)


def wipe_plaintext_vault_files(data_dir: Path = DATA_DIR) -> int:
    """Remove plaintext memory/note/session/backup files from `data_dir` (keeps `vault.enc` & `settings.json`)."""
    removed = 0
    for name in ("memory.db", "memory.db-wal", "memory.db-shm", "notes.db", "notes.db-wal", "notes.db-shm", "memory.md"):
        p = data_dir / name
        if p.is_file():
            _secure_unlink(p)
            removed += 1
    for sub in ("notes", "sessions", "backups"):
        d = data_dir / sub
        if d.is_dir():
            for child in list(d.iterdir()):
                if child.is_file():
                    _secure_unlink(child)
                    removed += 1
    return removed


def seal_local_vault(passphrase: str, *, data_dir: Path = DATA_DIR, wipe_plaintext: bool = False) -> Path:
    """Encrypt current `data_dir` workspace atomically into `data/vault.enc` (never erasing sealed state)."""
    vault_p = data_dir / VAULT_FILENAME
    payload = export_vault_payload(data_dir)
    if vault_p.is_file():
        existing_obj = json.loads(decrypt_vault_bytes(vault_p.read_bytes(), passphrase).decode("utf-8"))
        payload, _ = merge_vault_payloads(payload, existing_obj)
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    enc = encrypt_vault_bytes(raw, passphrase)
    vault_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = vault_p.with_suffix(".enc.part")
    tmp.write_bytes(enc)
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(vault_p)
    if wipe_plaintext:
        wipe_plaintext_vault_files(data_dir)
    return vault_p


def unlock_local_vault(passphrase: str, *, data_dir: Path = DATA_DIR, merge_existing: bool = True) -> dict[str, int]:
    """Decrypt `data/vault.enc`, merge non-destructively with any local files, and restore `data_dir`."""
    vault_p = data_dir / VAULT_FILENAME
    if not vault_p.is_file():
        raise FileNotFoundError(f"no encrypted vault at {vault_p}")
    remote_p = json.loads(decrypt_vault_bytes(vault_p.read_bytes(), passphrase).decode("utf-8"))
    if merge_existing and ((data_dir / "memory.db").is_file() or (data_dir / "notes.db").is_file()):
        local_p = export_vault_payload(data_dir)
        merged, stats = merge_vault_payloads(local_p, remote_p)
    else:
        merged = remote_p
        stats = {
            "memories_added": len(merged.get("memories") or []),
            "notes_added": len(merged.get("notes_rows") or []),
            "sessions_added": len(merged.get("sessions") or {}),
            "conflicts_preserved": 0,
        }
    apply_vault_payload(merged, data_dir, make_backup=merge_existing)
    return stats


@dataclass(frozen=True, slots=True)
class RemoteSyncTarget:
    kind: str  # "dir" | "git" | "sftp" | "https"
    location: str


def parse_vault_remote(remote_spec: str) -> RemoteSyncTarget | None:
    raw = (remote_spec or "").strip()
    if not raw:
        return None
    low = raw.lower()
    if low.startswith("git:"):
        return RemoteSyncTarget("git", raw[4:].strip())
    if low.startswith("sftp:") or low.startswith("ssh:"):
        return RemoteSyncTarget("sftp", raw.split(":", 1)[1].strip().lstrip("/"))
    if low.startswith(("http://", "https://")):
        if low.endswith(".git"):
            return RemoteSyncTarget("git", raw)
        return RemoteSyncTarget("https", raw.rstrip("/"))
    if low.startswith("git@") or low.endswith(".git"):
        return RemoteSyncTarget("git", raw)
    if low.startswith("dir:"):
        return RemoteSyncTarget("dir", os.path.expanduser(raw[4:].strip()))
    return RemoteSyncTarget("dir", os.path.expanduser(raw))


def sync_remote_vault(
    remote_spec: str,
    passphrase: str,
    *,
    data_dir: Path = DATA_DIR,
    require_vpn: str = "mullvad",
) -> tuple[bool, str]:
    """Pull remote E2EE `vault.enc`, verify AEAD, additive-merge with local state, and push updated ciphertext."""
    target = parse_vault_remote(remote_spec)
    if target is None:
        return False, "no remote vault configured (set `/settings vault_remote <git:...|dir:...|sftp:...>`)"

    local_payload = export_vault_payload(data_dir)
    if (data_dir / VAULT_FILENAME).is_file():
        try:
            local_vault_obj = json.loads(decrypt_vault_bytes((data_dir / VAULT_FILENAME).read_bytes(), passphrase).decode("utf-8"))
            local_payload, _ = merge_vault_payloads(local_payload, local_vault_obj)
        except Exception as exc:
            return False, f"local vault decrypt failed ({exc}) — aborting sync"

    remote_blob: bytes | None = None
    git_cache_dir = data_dir / "vault_remote_git"

    if target.kind == "dir":
        r_dir = Path(target.location)
        r_dir.mkdir(parents=True, exist_ok=True)
        r_file = r_dir / VAULT_FILENAME
        if r_file.is_file():
            remote_blob = r_file.read_bytes()
    elif target.kind == "git":
        git_bin = shutil.which("git")
        if not git_bin:
            return False, "git not found in PATH"
        if not (git_cache_dir / ".git").is_dir():
            git_cache_dir.parent.mkdir(parents=True, exist_ok=True)
            cl = subprocess.run([git_bin, "clone", target.location, str(git_cache_dir)], capture_output=True, text=True, timeout=60)
            if cl.returncode != 0:
                return False, f"git clone failed: {(cl.stderr or cl.stdout).strip()[:180]}"
        else:
            subprocess.run([git_bin, "-C", str(git_cache_dir), "fetch", "origin"], capture_output=True, text=True, timeout=60)
            # Reset cache working tree cleanly to remote ref so binary vault.enc never hits rebase conflicts;
            # local state was already exported & merged into `local_payload` above.
            for ref in ("origin/HEAD", "origin/main", "origin/master"):
                chk = subprocess.run([git_bin, "-C", str(git_cache_dir), "rev-parse", "--verify", ref], capture_output=True, text=True, timeout=10)
                if chk.returncode == 0:
                    subprocess.run([git_bin, "-C", str(git_cache_dir), "reset", "--hard", ref], capture_output=True, text=True, timeout=20)
                    break
        r_file = git_cache_dir / VAULT_FILENAME
        if r_file.is_file():
            remote_blob = r_file.read_bytes()
    elif target.kind == "sftp":
        scp_bin = shutil.which("scp")
        if not scp_bin:
            return False, "scp/OpenSSH client not found in PATH"
        r_spec = target.location if target.location.endswith(VAULT_FILENAME) else f"{target.location.rstrip('/')}/{VAULT_FILENAME}"
        with tempfile.TemporaryDirectory() as tmp:
            dl_p = Path(tmp) / VAULT_FILENAME
            dl = subprocess.run([scp_bin, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", r_spec, str(dl_p)], capture_output=True, text=True, timeout=45)
            if dl.returncode == 0 and dl_p.is_file():
                remote_blob = dl_p.read_bytes()
            elif dl.returncode != 0 and "No such file" not in (dl.stderr or ""):
                return False, f"scp pull error: {(dl.stderr or dl.stdout).strip()[:180]}"
    elif target.kind == "https":
        from engine.remote import open_remote_request

        url_v = target.location if target.location.endswith(VAULT_FILENAME) else f"{target.location}/{VAULT_FILENAME}"
        req = urllib.request.Request(url_v, headers={"User-Agent": "gintools/2.0"}, method="GET")
        try:
            with open_remote_request(req, timeout=30.0, require_vpn=require_vpn) as resp:
                remote_blob = resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                return False, f"remote GET HTTP {exc.code}"
        except Exception as exc:
            return False, f"remote pull failed: {exc}"

    stats = {"memories_added": 0, "notes_added": 0, "sessions_added": 0, "conflicts_preserved": 0}
    merged_payload = local_payload
    if remote_blob:
        try:
            remote_obj = json.loads(decrypt_vault_bytes(remote_blob, passphrase).decode("utf-8"))
        except Exception as exc:
            return False, f"remote vault decrypt failed ({exc}) — local files untouched"
        merged_payload, stats = merge_vault_payloads(local_payload, remote_obj)
        apply_vault_payload(merged_payload, data_dir, make_backup=True)

    new_blob = encrypt_vault_bytes(json.dumps(merged_payload, separators=(",", ":")).encode("utf-8"), passphrase)
    local_vault_p = data_dir / VAULT_FILENAME
    tmp_local = local_vault_p.with_suffix(".enc.part")
    tmp_local.write_bytes(new_blob)
    try:
        os.chmod(tmp_local, 0o600)
    except OSError:
        pass
    tmp_local.replace(local_vault_p)

    if target.kind == "dir":
        r_file = Path(target.location) / VAULT_FILENAME
        tmp_r = r_file.with_suffix(".enc.part")
        tmp_r.write_bytes(new_blob)
        tmp_r.replace(r_file)
    elif target.kind == "git":
        git_bin = shutil.which("git") or "git"
        r_file = git_cache_dir / VAULT_FILENAME
        r_file.write_bytes(new_blob)
        subprocess.run([git_bin, "-C", str(git_cache_dir), "add", VAULT_FILENAME], capture_output=True, text=True, timeout=20)
        cm = subprocess.run(
            [git_bin, "-C", str(git_cache_dir), "commit", "-m", f"vault sync ({socket.gethostname()})"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if cm.returncode != 0:
            err_c = (cm.stderr or cm.stdout).lower()
            if "who you are" in err_c or "author identity" in err_c:
                cm = subprocess.run(
                    [git_bin, "-C", str(git_cache_dir),
                     "-c", "user.name=prometheus",
                     "-c", "user.email=prometheus@local",
                     "commit", "-m", f"vault sync ({socket.gethostname()})"],
                    capture_output=True, text=True, timeout=20,
                )
        if cm.returncode != 0 and "nothing to commit" not in (cm.stderr or cm.stdout).lower():
            return False, f"merged locally, git commit failed: {(cm.stderr or cm.stdout).strip()[:180]}"
        ps = subprocess.run([git_bin, "-C", str(git_cache_dir), "push", "-u", "origin", "HEAD"], capture_output=True, text=True, timeout=60)
        if ps.returncode != 0:
            return False, f"merged locally, git push failed: {(ps.stderr or ps.stdout).strip()[:180]}"
    elif target.kind == "sftp":
        scp_bin = shutil.which("scp") or "scp"
        r_spec = target.location if target.location.endswith(VAULT_FILENAME) else f"{target.location.rstrip('/')}/{VAULT_FILENAME}"
        with tempfile.TemporaryDirectory() as tmp:
            up_p = Path(tmp) / VAULT_FILENAME
            up_p.write_bytes(new_blob)
            up = subprocess.run([scp_bin, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", str(up_p), r_spec], capture_output=True, text=True, timeout=45)
            if up.returncode != 0:
                return False, f"merged locally, scp push failed: {(up.stderr or up.stdout).strip()[:180]}"
    elif target.kind == "https":
        from engine.remote import open_remote_request

        url_v = target.location if target.location.endswith(VAULT_FILENAME) else f"{target.location}/{VAULT_FILENAME}"
        req_put = urllib.request.Request(
            url_v,
            data=new_blob,
            headers={"Content-Type": "application/octet-stream", "User-Agent": "gintools/2.0"},
            method="PUT",
        )
        try:
            with open_remote_request(req_put, timeout=45.0, require_vpn=require_vpn):
                pass
        except Exception as exc:
            return False, f"merged locally, remote PUT failed: {exc}"

    return True, (
        f"synced ({target.kind}): +{stats['memories_added']} memories, +{stats['notes_added']} notes, "
        f"+{stats['sessions_added']} sessions, {stats['conflicts_preserved']} preserved conflicts"
    )
