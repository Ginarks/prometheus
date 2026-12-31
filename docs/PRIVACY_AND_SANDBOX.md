# Privacy, Vault & Container Sandboxing

Prometheus defaults to **100% local offline execution**, adding fail-closed VPN enforcement, automatic cloud credential/memory scrubbing, zero-knowledge vault encryption, and ephemeral OS/container sandboxing when requested.

---

## 1. Local vs Hybrid vs Online Modes

| Mode | Scout (`xs`) | Standard (`caveman`) | Hard / Rescue (`xl`) | Remote Privacy Rules |
|---|---|---|---|---|
| `offline` *(default)* | Local `$0` | Local `$0` | Local `$0` | Zero outbound LLM traffic |
| `hybrid` | Local `$0` | Local `$0` | Remote `TEE/*` | Non-TEE endpoints scrub `$HOME`, keys & local memories |
| `online` | Remote ranked | Remote ranked | `TEE/qwen4-35b-a3b-uncensored` (or lane pick) | Respects fail-closed `/vpn` guard |

Silent API key resolution reads `GIN_REMOTE_API_KEY`, `NANOGPT_API_KEY`, or `OPENAI_API_KEY` from process env, `~/.gintools/.env`, or `~/.config/prometheus/.env` in memory only (never logged).

---

## 2. Fail-Closed VPN Guard (`/vpn`, `/online`)

- `/vpn status` — inspects active Mullvad daemon and Tor SOCKS5 (`127.0.0.1:9050`) reachability.
- `/vpn mullvad` — blocks outbound remote LLM/web requests unless `mullvad status` reports connected.
- `/vpn tor` — routes remote API calls cleanly through Tor SOCKS5 (`socks5h://`, including `.onion` NanoGPT endpoint when configured).
- `/vpn rotate` or `/online rotate` — rotates Mullvad exit relay and reconnects cleanly.

---

## 3. Zero-Knowledge E2EE Vault (`/vault`, `prom vault`)

Format: **`GINVLT01`** (`scrypt` `N=32768, r=8, p=1` + `gzip` + `AES-256-GCM`).
Encrypts local `memory.db`, `notes.db`, `inventory.db`, sessions, and settings before pushing to `dir:`, `git:`, or `sftp:` remotes.

```bash
prom vault status
/vault unlock <passphrase>   # caches key cleanly in Linux keyctl @u keyring
/vault sync                  # verifies AEAD before touching disk; additive union merge
/vault lock                  # seals vault.enc, unlinks kernel keyring, wipes plaintext DBs
```

---

## 4. Per-Command OS & Container Sandboxing (`/sandbox`)

Agent shell execution (`bg_cmd` / `/bg`) supports 5 isolated backends configurable live with `/sandbox`:

| Command | Mechanism | Network |
|---|---|---|
| `/sandbox bwrap` | Linux bubblewrap namespace (`--unshare-pid`, `--die-with-parent`, read-only `/usr`) | Shared |
| `/sandbox docker` | Ephemeral `docker run --rm --cap-drop ALL --security-opt no-new-privileges` mounting workspace | Shared |
| `/sandbox docker-offline` | Ephemeral Docker container with `--network none` | **Blocked** |
| `/sandbox podman` | Rootless `podman run --rm --cap-drop ALL --security-opt no-new-privileges` | Shared |
| `/sandbox podman-offline` | Rootless Podman container with `--network none` | **Blocked** |
| `/sandbox off` | Direct host shell (still guarded by `AutonomyMode` policy & hooks) | Host |

Override container image via `PROM_SANDBOX_IMAGE` (default `alpine:latest`).

---

## 5. Full-App Container Deployment (`Dockerfile` + `docker-compose.yml`)

Run the entire `prom` runtime inside an unprivileged Debian container (multi-stage build, `rust:bookworm` -> `debian:bookworm-slim`) without exposing host SSH keys, desktop windows, or root filesystem:

```bash
# Isolated workspace-only profile
docker compose run --rm prom-safe

# AMD ROCm passthrough (/dev/kfd + /dev/dri) for local GGUF inference
docker compose run --rm prom-rocm
```

See [Dockerfile](file:///home/ginarks/prometheus-rs/Dockerfile) and [docker-compose.yml](file:///home/ginarks/prometheus-rs/docker-compose.yml).
