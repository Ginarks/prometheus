# Private Monero, Mullvad, NanoGPT & Voice Guidebook (`prometheus`)

This guidebook walks step-by-step through running **Prometheus (`gin`)** either **100% offline** (default) or in **VPN-guarded `hybrid` / `online` mode** paid privately with **Monero (`XMR`)**.

> **Quickest automated paths (work from any folder):**
> - Full online/VPN + voice wizard: `gin --setup-online` *(or `python3 scripts/privacy_wizard.py`)*
> - Voice model only: `gin --setup-whisper` *(or `/voice setup` inside chat)*
> - Add API key directly inside chat: `/online key <sk-...>` then `/online hybrid`

---

## 1. Local Privacy & Security Stack (Keep in KeePassXC)

Save every generated credential below in **KeePassXC** (never in git or plain shell history):
1. **Feather Wallet** seed phrase + wallet password
2. **Trocador** Trade ID / Guarantee (if swapping from LTC/BTC)
3. **Mullvad VPN** 16-digit account number
4. **NanoGPT** Sign-in / recovery token (`Settings -> Security -> Sign-in tokens`)
5. **NanoGPT** API key (`sk-nano-...` from `https://nano-gpt.com/api`)

---

## 2. Tor + Local Monero Node + Feather Wallet

### A. Start Tor & `monerod`
```bash
# Enable Tor SOCKS5 proxy on 127.0.0.1:9050
sudo systemctl enable --now tor
```

Add `tx-proxy=tor,127.0.0.1:9050` inside `~/.bitmonero/bitmonero.conf`, then start `monerod`:
```bash
monerod --config-file ~/.bitmonero/bitmonero.conf --detach
tail -f ~/.bitmonero/bitmonero.log
```
> Note: if `restricted-rpc=1` is enabled in `bitmonero.conf`, `monerod status` fails with an RPC error — watch progress via `tail -f ~/.bitmonero/bitmonero.log` instead. Stop cleanly before any reboot with `pkill -TERM monerod && while pgrep -x monerod >/dev/null; do sleep 1; done`.

### B. Verify & Configure Feather Wallet
1. Download Feather Wallet Linux tarball + `.asc` signature + `featherwallet.asc` signing key.
2. Verify GPG signature and SHA256 before running:
   ```bash
   gpg --import featherwallet.asc
   gpg --verify feather-*.zip.asc feather-*.zip
   ```
3. In Feather **Proxy Settings**:
   - Point proxy to external system Tor **`127.0.0.1:9050`** (disable Feather's built-in Tor daemon so both don't fight over port `9050`).
4. In Feather **Node Settings**:
   - Use a Tor `.onion` node while local `monerod` catches up; switch to `127.0.0.1:18081` once `bitmonero.log` reaches 100%.

### C. Fund Feather with XMR (LTC -> Trocador -> Feather)
1. Copy a fresh subaddress (`8...`) from Feather **Receive** (note: Feather auto-hides subaddresses after use to prevent reuse).
2. Open **`trocador.app`** inside **Tor Browser** (`LTC -> XMR`, pick an `A`-rated no-KYC offer, save Trade ID).
   - Tip: if sweeping your full LTC balance from Cake Wallet, use **Floating** rate (or subtract the tiny fee first) so you never underpay a Fixed quote.
3. Wait **10 block confirmations (~20 minutes)** for XMR to move from locked/pending to **Unlocked (spendable)**.
4. *(Optional privacy hop)* Copy another fresh Feather Receive subaddress (label `vault`), send **`Max`** to yourself, wait ~20 minutes for 10 blocks.

---

## 3. Mullvad VPN Paid with Monero

1. Install & enable daemon (Arch Linux example):
   ```bash
   paru -S mullvad-vpn-bin
   sudo systemctl enable --now mullvad-daemon
   ```
   > **Arch Linux note:** If `mullvad status` ever fails with `No such file or directory (os error 2)` after a kernel package update, you updated `linux`/`linux-zen` without rebooting — gracefully stop `monerod` (`pkill -TERM monerod`) and `sudo reboot`.
2. Open **`mullvad.net`** in **Tor Browser** -> generate a 16-digit account number (save in KeePassXC) -> select 1 month (`~€5` XMR) -> pay from Feather.
3. Connect locally:
   ```bash
   mullvad account login <16-digit-account>
   mullvad connect && mullvad status
   # Optional fail-closed OS kill switch:
   mullvad auto-connect set on
   mullvad lockdown-mode set on
   ```

---

## 4. NanoGPT Setup (`nano-gpt.com`) Without Giving Real Email

1. Connect **Mullvad** (or use **Tor Browser**).
2. Open `https://nano-gpt.com/balance` **without clicking Sign in / SSO**.
3. Deposit **Monero (`XMR`)** above the shown minimum (e.g. `$3–$5` in `XMR` PAYG).
4. **Before closing the browser**, save **Settings -> Security -> Sign-in tokens** into KeePassXC (this restores your guest balance without email).
5. Visit `https://nano-gpt.com/api`, create an API key (`sk-nano-...`), and save it in KeePassXC. *(If `/api` prompts for login in a future UI change, use a fresh anonymous Proton/Tuta burner email over Mullvad/Tor.)*

---

## 5. Whisper `/voice` Setup (Live Prompt Streaming)

1. Run `python3 scripts/privacy_wizard.py` (or download a model manually into `~/.cache/whisper/`):
   ```bash
   mkdir -p ~/.cache/whisper
   curl -L -o ~/.cache/whisper/ggml-base.bin \
     https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin
   ```
2. Prometheus automatically prioritizes PipeWire (`parecord`), passes `-l auto --no-prints` (English/French/multilingual), handles `libggml.so.1` fallback if needed, and streams live transcription straight into the editable bottom prompt line (no auto-send until you press Enter!).

---

## 6. Using `offline`, `hybrid`, and `online` in Prometheus

| Mode | `xs` (Scout / Casual) | `caveman` (Standard Edits) | `xl` (Officer / Rescue / Hard) | `/swarm` Soldiers & `/see`, `/img` |
| :--- | :--- | :--- | :--- | :--- |
| **`offline`** *(default)* | Local (`$0`) | Local (`$0`) | Local (`$0`) | Local worktree soldiers (`$0`) · Local Ollama VLM / GPU |
| **`hybrid`** *(recommended)* | **Local (`$0`)** | **Local (`$0`)** | **Remote API (NanoGPT)** | **Auto-wave cheap remote soldiers** (Judge local `$0`) · Local -> **Remote fallback** |
| **`online`** | Remote Flash | Remote API | Remote API + Parallel Swarm | **Remote (`/swarm`, `/see`, `/img`)** · Blender local `/3d` |

> **Low-end / Travel Laptop & MoE Tip:**
> - In `offline` mode, `gin --setup-models` auto-sizes by available RAM/VRAM (`30–47 GiB` RAM picks **Qwen4-35B-A3B**, and `>=48 GiB` RAM picks **Mistral-5-Nano-95B-A7B-Unbound-GGUF:MXFP4_MOE** with `--moe-cache-fit --fit-target 5120 -c 32768`). Use `/reasoning auto|low|high|max|off` to tune thinking depth cleanly.
> - On `online` / `hybrid` mode, `/see` and `/img` automatically use NanoGPT over Mullvad/Tor (overridable via `GIN_REMOTE_VISION_MODEL` and `GIN_REMOTE_IMAGE_MODEL`).
> - Want `$0` heavy local `/img`, `/3d`, or LLM on the road using your desktop GPU at home? Forward ports over SSH/WireGuard (`ssh -N -L 8080:127.0.0.1:8080 -L 8188:127.0.0.1:8188 home-pc`) — `GIN_LLM_URL` and `GIN_COMFY_URL` work out of the box.

### Built-in Safety Guarantees
- **Fail-closed `require_vpn` (`mullvad` | `tor` | `off`):** Prometheus blocks every remote API request if Mullvad isn't `Connected` (or Tor SOCKS5 `127.0.0.1:9050` isn't up).
- **Secret & Memory Scrubber:** Redacts `sk-...` API keys, private keys, and `.env` tokens, and controls persistent memory sharing via `remote_memory=tee|strip|allow` (default **`tee`**: memories stay on for hardware-isolated `TEE/*` enclaves and are stripped automatically before hitting non-TEE cloud endpoints).
- **Slash Commands:**
  - `/online` — inspect active mode, VPN status, lane, and API key state
  - `/online hybrid` | `/online online` | `/online offline` — switch instantly
  - `/online vpn mullvad|tor|off` — set fail-closed VPN guard
  - `/online rotate [ch se nl|any|auto [mins|off]]` — rotate Mullvad relay immediately or enable automatic rotation on stall / periodic idle minutes (`vpn_autorotate`, `vpn_rotate_minutes`)
  - `/online lane coding|uncensored|tee` — pick model family lane (`coding` = DeepSeek/Qwen-Coder, `uncensored` = `-uncensored` forks, `tee` = `TEE/*` hardware-attested enclaves)
  - `/online models [lane]` — fetch live verified models from NanoGPT, ranked by price with context window sizes
  - `/online model <slug|default>` — pin a specific remote model slug (supports `Tab` autocomplete from cached models; use `default` to reset). In `online` mode, the session context window adapts automatically to the selected model's limit (up to a `96k` soft cap); in `hybrid` mode, context stays capped to local `n_ctx` so local steps never overflow.
  - `/online balance` — check remaining NanoGPT USD balance (PAYG works without a subscription; top up as needed with XMR)
  - `/img edit|rmbg|layerize` & `/3d ... | multiref|graft:head,hands` — VPN-guarded NanoGPT image editing/background removal pairs with local Hunyuan3D multi-ROI painting (`--face-focus` + `--hand-focus`) and Blender 3D tube-grafting (`graft_glb`)
  - `/swarm hybrid [on|off]` & `/swarm model [slug|auto]` — control hybrid mode's cheap remote soldier burst (`GIN_HYBRID_SWARM`, `GIN_REMOTE_MODEL_SWARM`) while keeping Officer Judge/Planner local; `/do` and `/go` auto-parallelize disjoint waves unless `--seq` is passed
  - `/preview @path#L10-L40` or `/view @path#L10-L40` — inspect file chunks directly from `@path` refs

### Manually Overriding Models in `.env`
To pin custom local or remote models permanently instead of hardware/lane auto-defaults, edit `.env` (see [.env.example](../.env.example)):
- **Local tiers / GGUF:** set `GIN_LLM_CMD`, `GIN_LLM_URL`, `GIN_MODEL_FAST`, `GIN_MODEL_BALANCED`, `GIN_MODEL_BEST`, or `GIN_COMPUTE_MODE`.
- **Remote endpoints / slugs:** set `GIN_REMOTE_URL`, `GIN_REMOTE_MODEL_XL`, `GIN_REMOTE_MODEL_CAVEMAN`, `GIN_HYBRID_SWARM`, `GIN_REMOTE_MODEL_SWARM`, or run `/settings remote_model <slug>` / `/swarm model <slug>` inside chat.

---

## 7. Zero-Knowledge E2EE Vault & Multi-Device Sync (`/vault`)

Encrypt `memory.db`, `notes.db`, `notes/`, `sessions/`, `memory.md`, and `settings.json` locally and sync across machines without trusting any remote host:
- **`gin --setup-vault` (or `/vault setup` inside chat)** — interactive 1-minute wizard: creates a private GitHub repo via `gh` (or generates an isolated `~/.ssh/id_ed25519_gin_vault` deploy key + `Host gin-vault` SSH stanza), seals `data/vault.enc`, and runs your first sync. On a second machine (e.g., laptop), run `/vault setup` with the same repo + passphrase to restore everything automatically.
- `/vault init` — manually set a passphrase (`scrypt` + `AES-256-GCM`) and seal `data/vault.enc` (`0600`).
- **Key caching (`/settings vault_key_cache`):** `boot` *(default — Linux kernel `@u` user keyring via `keyctl`, wiped on logoff/reboot)* | `session` *(RAM only)* | `off` *(prompt + wipe on `/quit`)*.
- `/vault lock` — seals `data/vault.enc`, unlinks the cached key, and overwrites/removes plaintext DBs & notes on disk (`unlock` or startup prompt restores cleanly).
- `/vault sync [git:<repo>|dir:<path>|sftp:<user@host:/dir>|https://...]` — pulls remote ciphertext, verifies AEAD tag before touching local files, **additively union-merges** memories (`content_hash`), notes, and sessions (archiving divergent edits as `.conflict-*` copies + keeping rolling local snapshots in `data/backups/`), then pushes updated ciphertext.
