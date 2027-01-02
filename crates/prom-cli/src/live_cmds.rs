//! Extended legacy-parity command handlers for `prom live` & `prom` CLI:
//! `/3d`, `/power`, `/worktree`, `/commit`, `/codemap`, `/prior-art`, `/mcp`, `/consolidate`,
//! `/vault`, `/tutor`, `/voice`, and `/help <cmd>|--search`.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Result, bail};
use prom_3d::{
    ActorPlacement, audit_world_glb, compose_scene_glb, emit_ansi_halfblock_diff,
    generate_preset_asset_glb, generate_world_glb, parse_glb,
};
use prom_core::{
    apply_power_profile, build_pagerank_repomap, default_data_dir, find_notes,
    install_power_persist_unit, read_power_snapshot, recall,
};
use prom_render::{HeadlessRenderer, RenderOptions};

/// Complete searchable command help catalog matching legacy `/help [cmd|--search <term>]`.
const COMMAND_DOCS: &[(&str, &str, &str)] = &[
    ("layout", "/layout <split|focus|wide|quad>", "Switch extendable multi-window layout (Alt+L / F8)."),
    ("zoom", "/zoom | /focus", "Toggle 100% Focus mode on Main pane (Alt+Z / <Space>z)."),
    ("focus", "/focus", "Toggle 100% Focus mode on Main pane (alias of /zoom)."),
    ("focus-pane", "/focus-pane", "Swap keyboard focus between Main and Right Inspector (Ctrl+W)."),
    ("split", "/split <25..80>", "Set Main pane width percentage (Alt+- / Alt+=)."),
    ("panel", "/panel <on|off|toggle|reset>", "Show, hide, or reset side/bottom panels (Alt+\\ / F9)."),
    ("bottom", "/bottom", "Toggle collapsible bottom plan/pins/vars/telemetry strip (<Space>b)."),
    ("tab", "/tab <workers|models|plan|files|macros|sessions|cua|events>", "Switch Inspector tab (Tab / F1-F4)."),
    ("mode", "/mode <offline|hybrid|online>", "Hot-switch local Dory vs NanoGPT TEE routing (alias: /online)."),
    ("fast", "/fast | /caveman | /best | /auto", "Pin routing tier to xs, caveman, or xl."),
    ("reasoning", "/reasoning <auto|low|high|max|off>", "Set reasoning_effort sent to OpenAI/NanoGPT endpoints."),
    ("model", "/model <id|lane|#rank>", "Switch MAIN model live (Enter on Models tab also sets Main)."),
    ("worker", "/worker <id|lane|#rank>", "Switch default side WORKER model."),
    ("models", "/models [filter|clear]", "Browse price-ranked NanoGPT catalog."),
    ("sync", "/sync [lane]", "Fetch live NanoGPT /models?detailed=true & rank by price."),
    ("balance", "/balance", "Check live NanoGPT prepaid USD balance."),
    ("ask", "/ask <prompt> | /ask <model|#N> | <prompt>", "Run a parallel side worker in the Workers pane."),
    ("fanout", "/fanout <prompt>", "Run Main + top 2 cheap TEE workers simultaneously (alias: /swarm)."),
    ("cancel", "/cancel | /stop", "Cancel the active streaming turn immediately (Esc)."),
    ("plan", "/plan [add <step>|done <N>|rm <N>|exec|clear]", "Manage multi-step plan checklist in Plan tab."),
    ("do", "/do [--for 60s] <goal>", "Add a plan step and execute it (or loop with --for)."),
    ("exec", "/exec", "Execute the next pending step from the Plan tab."),
    ("diff", "/diff", "Show git status & diff summary for active cwd."),
    ("commit", "/commit [message]", "Stage workspace changes and create a git commit."),
    ("undo", "/undo [list|N]", "List or restore file checkpoints captured by write_file/edit_file."),
    ("worktree", "/worktree <start|status|preview|diff|apply|drop|prune>", "Manage isolated detached git worktree (.prom-worktree), preview & prune stale branches."),
    ("cwd", "/cwd [path]", "Inspect or change active working directory."),
    ("pin", "/pin <path|ls|rm <path>|clear>", "Pin durable files into every Main prompt."),
    ("unpin", "/unpin <path>", "Remove a pinned file from Main prompt context."),
    ("cat", "/cat <@path#L1-L40>", "Preview file or line range without an LLM call."),
    ("open", "/open <path|url>", "Open file, folder, or URL via xdg-open."),
    ("bg", "/bg <shell command>", "Run an async shell command in cwd."),
    ("3d", "/3d <world|compose|inspect|audit|building|creature|setup-human|graft|char|studio|world-studio>", "Native Rust Vulkan/GLB 3D engine & Studio bridge."),
    ("img", "/img <prompt> [| out.png]", "Generate 2D image via NanoGPT /images/generations (sets $LAST_IMG)."),
    ("see", "/see <path.png|path.glb> [| question]", "Multimodal vision critique (auto-renders .glb via Vulkan)."),
    ("preview", "/preview <path.png|path.glb>", "Open inline/detached preview for an image or 3D GLB."),
    ("voice", "/voice [secs | mic ... | lang <en|fr|auto> | engine <auto|local|cloud> | setup [turbo|small|medium]]", "Record mic with studio PCM conditioning + speech-band VAD -> Whisper/Cloud STT."),
    ("power", "/power [status|eco|overnight|auto]", "Inspect or tune Linux AMDGPU watt cap & Ryzen CPU EPP."),
    ("sandbox", "/sandbox [bwrap|docker|docker-offline|podman|podman-offline|off|status]", "Toggle bubblewrap/container isolation for agent shell commands."),
    ("autonomy", "/autonomy [prompt|cautious|unleashed]", "Set tool execution confirmation policy."),
    ("auto-test", "/auto-test [on|off]", "Automatically run cargo/pytest after turns that edit files."),
    ("toolbox", "/toolbox <tree|auto|all|code|3d|cua|web|min>", "Filter active agent tool schemas to save KV tokens."),
    ("thoughts", "/thoughts [on|off]", "Toggle live reasoning trace display (Alt+T)."),
    ("verbose", "/verbose [on|off]", "Toggle verbose tool arguments display (Alt+V)."),
    ("incognito", "/incognito [on|off]", "Amnesic mode: disables session/history disk writes."),
    ("save", "/save [title]", "Save current session JSON to ~/.config/prometheus/sessions/."),
    ("resume", "/resume [id|latest]", "Restore a saved session (also in Sessions tab)."),
    ("history", "/history", "Show saved sessions in Sessions tab."),
    ("compact", "/compact", "Compact older messages to free context budget."),
    ("new", "/new", "Save current session & start a fresh conversation."),
    ("reset", "/reset", "Full session reset (messages, pins, vars, plan, workers)."),
    ("var", "/var [KEY=VAL|clear]", "Inspect or set session $VARS (auto-expanded in tools/prompts)."),
    ("codemap", "/codemap [--regen|query]", "Regenerate or search docs/CODEMAP.md."),
    ("prior-art", "/prior-art <query>", "Search local workspace/notes for prior patterns."),
    ("remember", "/remember <text>", "Save a durable fact/convention into local FTS5 memory.db."),
    ("recall", "/recall <query>", "Search long-term FTS5 memories in memory.db."),
    ("forget", "/forget <id|query>", "Delete matching stored memory from memory.db."),
    ("note", "/note <ls|find|add|read|rm> ...", "Manage persistent markdown/FTS5 notes in notes.db."),
    ("teach", "/teach [off|brief|deep|topic]", "Toggle teaching lens or explain a topic concisely."),
    ("tutor", "/tutor [1-8|check]", "Interactive Prometheus Dojo with live environment checks & progress."),
    ("consolidate", "/consolidate [--dry-run]", "Run local-only :8080 consolidation of traces.db + memory.db -> .prometheus/lessons.md."),
    ("vault", "/vault [status|unlock <pass>|seal|sync|lock|remote]", "Manage zero-knowledge GINVLT01 E2EE vault & keyctl cache."),
    ("mcp", "/mcp [list|connect|refresh]", "Inspect, connect, and live-refresh stdio JSON-RPC MCP servers."),
    ("vpn", "/vpn [status|off|mullvad|tor|rotate]", "Manage Mullvad/Tor privacy guard & .onion routing."),
    ("usage", "/usage", "Query NanoGPT /api/subscription/v1/usage."),
    ("stats", "/stats", "Show local tool analytics, top failure warnings, and DB/KG counts."),
    ("stone", "/stone [status|report|evolve|verdicts|search <q>|mine <q> [--add]|queue|gain|fit <B> [ctx]|prune [days]|clean-verdicts [days]|repair-db|add ...|sacrifice <id>]", "Search & mine Philosopher's Stone corpora, manage Altar sacrifices, view token/USD/KV gain, verdicts, evolve critic & GGUF fit."),
    ("server", "/server [status|props]", "Inspect live local :8080 llama-server /props & GGUF sizing."),
    ("prefer", "/prefer <gpu|balanced|cpu>", "Set local MoE --n-cpu-moe offload bias."),
    ("diag", "/diag", "Run fast compiler/LSP diagnostics on cwd & modified files."),
    ("speak", "/speak <text>", "Speak text via espeak-ng / speech-dispatcher or NanoGPT /audio/speech."),
    ("inventory", "/inventory <put|get|find|rm> ...", "Manage structured key/category/value items in inventory.db."),
    ("heartbeat", "/heartbeat <start <goal>|status|attach|stop>", "Run/monitor detached autonomous background loop respecting fg_slot.lock."),
    ("swarm-wt", "/swarm-wt <N> [--merge] | <goal>", "Run isolated git-worktree swarm soldiers & rank/merge verified diffs."),
    ("doctor", "/doctor", "Check GPU VRAM, power, API key, :8080, CUA tools, and counts."),
    ("settings", "/settings", "Show active UI/runtime settings & save path."),
    ("setup", "/setup", "Reload env, NanoGPT catalog, local GGUFs, and macros."),
    ("k", "/k [query] | /palette", "Open fuzzy Command Palette (Alt+P / Ctrl+G / <Space><Space>)."),
    ("actions", "/actions | /1..4", "Run or list quick action chips (Alt+1..4 / <Space>1..4)."),
    ("vim", "/vim [on|off]", "Toggle Vim modal editing (Esc Normal, <Space>/, leader)."),
    ("keybind", "/keybind [list|set <mode> <key> <target>|reset]", "Customize persistent Vim/Insert/Leader bindings."),
    ("view", "/view <glb> [shader]", "Pop out non-blocking Kitty/ANSI Vulkan 3D viewer window."),
    ("windows", "/windows", "Refresh Hyprland open window list."),
    ("cua", "/cua <on|dry>", "Toggle live desktop mouse/keyboard/launch input."),
    ("argus", "/argus [status | cue <target> | daemon | <goal>]", "All-seeing desktop/UI/AT-SPI/voice controller with Wayland click-through HUD overlay & uinput."),
    ("osd", "/osd <on|off|toggle>", "Toggle Hyprland desktop OSD notification toasts."),
    ("bench-harness", "/bench-harness [--json]", "Run built-in offline harness & LearnHarness self-benchmark."),
    ("bench-models", "/bench-models [report|baselines|add-baseline <m|h|b|score|cost|src>|run ...]", "Benchmark local/remote models (Raw vs Prometheus A/B) and compare against external baselines."),
    ("help", "/help [cmd | --search <term>]", "Show command reference or search command help."),
    ("quit", "/quit | /exit", "Save session and exit Prometheus Live."),
    ("status", "/status", "Inspect active session, model, routing, and panel status."),
    ("clear", "/clear", "Clear active Main conversation transcript."),
    ("online", "/online [models|model|vpn|rotate|lane|balance|setup]", "Hot-switch remote NanoGPT mode, model, VPN, or lane."),
    ("bench", "/bench-harness", "Alias for /bench-harness."),
];

pub fn format_help_text(arg: &str) -> String {
    let trimmed = arg.trim();
    if trimmed.is_empty() {
        return concat!(
            "Layouts:   /layout <split|focus|wide|quad> · /zoom (Alt+Z) · /split <25..80> (Alt+-/=) · /panel toggle (Alt+\\) · /bottom (<SPC>b)\n",
            "Routing:   /mode <offline|hybrid|online> · /fast · /caveman · /best · /reasoning · /model · /worker · /sync · /balance\n",
            "Swarm:     /ask <p> · /ask #N | <p> · /fanout <p> · /swarm-wt <N> | <goal> · /cancel\n",
            "Code/Git:  /plan · /do · /exec · /diff · /diag · /commit · /undo · /worktree · /pin · /cat · /cwd · /bg · /open · /codemap · /prior-art\n",
            "Safety:    /power · /vpn · /sandbox · /autonomy · /auto-test · /toolbox · /incognito · /server · /prefer · /doctor · /setup · /mcp\n",
            "Memory:    /remember · /recall · /forget · /note · /vault · /consolidate · /stats · /stone · /usage\n",
        "Media:     /3d · /img · /see · /preview · /voice · /speak · /view <glb> [shader] · /windows · /cua · /osd · /macro\n",
            "Session:   /save · /resume · /history · /compact · /new · /reset · /var · /inventory · /heartbeat · /teach · /tutor\n",
            "Keys:      /k (Alt+P/C-g/<SPC><SPC>) · /1..4 (Alt+1..4) · /vim · /keybind · /help <cmd> · /help --search <term>"
        )
        .to_string();
    }
    if let Some(q) = trimmed.strip_prefix("--search ") {
        let needle = q.trim().to_ascii_lowercase();
        let hits: Vec<String> = COMMAND_DOCS
            .iter()
            .filter(|(n, u, d)| {
                n.contains(&needle)
                    || u.to_ascii_lowercase().contains(&needle)
                    || d.to_ascii_lowercase().contains(&needle)
            })
            .map(|(n, u, d)| format!("  /{n:<12} {u:<40} {d}"))
            .collect();
        return if hits.is_empty() {
            format!("No commands matching '{q}'.")
        } else {
            format!("Matches for '{q}':\n{}", hits.join("\n"))
        };
    }
    let clean = trimmed.trim_start_matches('/').to_ascii_lowercase();
    if let Some((n, u, d)) = COMMAND_DOCS.iter().find(|(n, _, _)| *n == clean) {
        format!("/{n}\n  Usage: {u}\n  {d}")
    } else {
        format!("No detailed help for '{trimmed}'. Try `/help --search {clean}`.")
    }
}

pub fn run_power_cmd(arg: &str) -> String {
    let trimmed = arg.trim();
    if let Some(rest) = trimmed.strip_prefix("persist") {
        let mode = if rest.trim().is_empty() { "eco" } else { rest.trim() };
        return match install_power_persist_unit(mode) {
            Ok(p) => format!(
                "Wrote systemd user unit -> {}\nEnable with: systemctl --user daemon-reload && systemctl --user enable --now prom-power.service",
                p.display()
            ),
            Err(e) => format!("power persist error: {e}"),
        };
    }
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("status") {
        match read_power_snapshot() {
            Some(s) => format!(
                "POWER [{}]\n  GPU cap={}W (min={:?} def={:?} max={:?}) avg={:?}W | edge={:?}°C junc={:?}°C | dpm={} prof={}\n  CPU gov={} epp={} boost={:?}",
                s.compact_label(),
                s.gpu_cap_w.map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
                s.gpu_min_w, s.gpu_default_w, s.gpu_max_w, s.gpu_avg_w,
                s.gpu_temp_edge_c, s.gpu_temp_junc_c, s.gpu_dpm, s.gpu_profile,
                s.cpu_governor, s.cpu_epp, s.cpu_boost
            ),
            None => "Power sysfs sensors unavailable on this host.".into(),
        }
    } else {
        match apply_power_profile(trimmed) {
            Ok(msg) => msg,
            Err(e) => format!("power error: {e}"),
        }
    }
}

/// Scan git working tree (`status -z`) and staged/unstaged diffs (`--no-color --no-ext-diff`)
/// for unignored credential files or added private-key/API-token literals (`affaan-m/ECC` #4446).
pub fn audit_repo_before_commit(cwd: &Path) -> std::result::Result<(), String> {
    if let Ok(st) = Command::new("git")
        .args(["status", "--porcelain=v1", "-z"])
        .current_dir(cwd)
        .output()
        && st.status.success()
    {
        let mut recs = st.stdout.split(|&b| b == 0).filter(|r| !r.is_empty());
        while let Some(raw_rec) = recs.next() {
            if raw_rec.len() < 4 {
                continue;
            }
            let x = raw_rec[0];
            let y = raw_rec[1];
            let path_str = String::from_utf8_lossy(&raw_rec[3..]).to_string();
            let second_path = if x == b'R' || x == b'C' {
                recs.next().map(|s| String::from_utf8_lossy(s).to_string())
            } else {
                None
            };
            if (x == b'!' && y == b'!') || x == b'D' || y == b'D' {
                continue;
            }
            for cand in std::iter::once(path_str).chain(second_path) {
                let target = cwd.join(&cand);
                if prom_core::is_sensitive_credential_path(&target) {
                    return Err(format!(
                        "commit blocked: sensitive credential file in workspace changeset (`{cand}`)"
                    ));
                }
            }
        }
    }

    let secret_prefixes = [
        "-----BEGIN RSA PRIVATE KEY-----",
        "-----BEGIN OPENSSH PRIVATE KEY-----",
        "-----BEGIN EC PRIVATE KEY-----",
        "-----BEGIN PRIVATE KEY-----",
        "-----BEGIN PGP PRIVATE KEY BLOCK-----",
        "github_pat_",
        "ghp_",
        "glpat-",
        "xoxb-",
        "xoxp-",
        "xoxa-",
        "AKIA",
    ];
    let has_sk_token = |line: &str| -> bool {
        let mut rest = line;
        while let Some(idx) = rest.find("sk-") {
            let after = &rest[idx + 3..];
            let tok_len = after
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
                .count();
            if tok_len >= 20 {
                return true;
            }
            rest = after;
        }
        false
    };
    for diff_args in [
        ["diff", "--cached", "--no-color", "--no-ext-diff", "-U0"].as_slice(),
        ["diff", "--no-color", "--no-ext-diff", "-U0"].as_slice(),
    ] {
        if let Ok(out) = Command::new("git").args(diff_args).current_dir(cwd).output()
            && out.status.success()
        {
            let txt = String::from_utf8_lossy(&out.stdout);
            for line in txt.lines() {
                if !line.starts_with('+') || line.starts_with("+++") {
                    continue;
                }
                let added = &line[1..];
                if let Some(pat) = secret_prefixes.iter().find(|p| added.contains(**p)) {
                    return Err(format!(
                        "commit blocked: added diff line contains secret/key pattern `{pat}`"
                    ));
                }
                if has_sk_token(added) {
                    return Err("commit blocked: added diff line contains high-entropy `sk-` API token".into());
                }
            }
        }
    }
    Ok(())
}

pub fn run_commit_cmd(msg: &str, cwd: &Path) -> String {
    if let Err(reason) = audit_repo_before_commit(cwd) {
        return reason;
    }
    let m = if msg.trim().is_empty() {
        "chore: checkpoint workspace edits via prom"
    } else {
        msg.trim()
    };
    let add = Command::new("git").args(["add", "-A"]).current_dir(cwd).output();
    if let Err(e) = add {
        return format!("git add failed: {e}");
    }
    match Command::new("git").args(["commit", "-m", m]).current_dir(cwd).output() {
        Ok(o) => {
            let out = String::from_utf8_lossy(&o.stdout);
            let err = String::from_utf8_lossy(&o.stderr);
            format!("{}{}", out.trim(), if err.trim().is_empty() { String::new() } else { format!("\n{}", err.trim()) })
        }
        Err(e) => format!("git commit failed: {e}"),
    }
}

pub fn run_worktree_cmd(arg: &str, cwd: &Path) -> String {
    let mut parts = arg.split_whitespace();
    let sub = parts.next().unwrap_or("status");
    let force_flag = parts.any(|p| p == "--force" || p == "-f");
    let wt_dir = cwd.join(".prom-worktree");
    let inspect_wt_dirty = || -> (usize, usize, String) {
        let porcelain = Command::new("git")
            .args(["status", "--porcelain"])
            .current_dir(&wt_dir)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
            .unwrap_or_default();
        let dirty_cnt = porcelain.lines().filter(|l| !l.trim().is_empty()).count();
        let wt_branch = Command::new("git")
            .args(["rev-parse", "--abbrev-ref", "HEAD"])
            .current_dir(&wt_dir)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default();
        let unmerged = if !wt_branch.is_empty() && wt_branch != "HEAD" {
            Command::new("git")
                .args(["rev-list", "--count", &format!("HEAD..{wt_branch}")])
                .current_dir(cwd)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<usize>().ok())
                .unwrap_or(0)
        } else {
            0
        };
        (dirty_cnt, unmerged, wt_branch)
    };
    match sub {
        "start" => {
            if wt_dir.exists() {
                return format!("Worktree already exists at {}", wt_dir.display());
            }
            let branch = format!("prom-wt-{}", prom_core::unix_now_secs());
            match Command::new("git")
                .args(["worktree", "add", "-b", &branch, &wt_dir.display().to_string()])
                .current_dir(cwd)
                .output()
            {
                Ok(o) if o.status.success() => format!("Created worktree {} on branch {branch} (run `/cwd {}` to enter).", wt_dir.display(), wt_dir.display()),
                Ok(o) => format!("worktree add failed: {}", String::from_utf8_lossy(&o.stderr)),
                Err(e) => format!("git worktree error: {e}"),
            }
        }
        "preview" | "clean-preview" => {
            if !wt_dir.exists() {
                return format!("No worktree at {} (nothing to preview).", wt_dir.display());
            }
            let (dirty, unmerged, branch) = inspect_wt_dirty();
            let safe = dirty == 0 && unmerged == 0;
            format!(
                "Worktree cleanup preview ({}): branch=`{branch}` dirty_files={dirty} unmerged_commits={unmerged} safe_to_drop={safe}{}",
                wt_dir.display(),
                if safe { "" } else { "\n  Run `/worktree apply` to merge first, or `/worktree drop --force` to discard." }
            )
        }
        "drop" | "remove" => {
            if wt_dir.exists() && !force_flag {
                let (dirty, unmerged, branch) = inspect_wt_dirty();
                if dirty > 0 || unmerged > 0 {
                    return format!(
                        "Refusing to drop dirty worktree `{branch}` (dirty_files={dirty}, unmerged_commits={unmerged}). Run `/worktree apply` first or `/worktree drop --force`."
                    );
                }
            }
            match Command::new("git")
                .args(["worktree", "remove", "--force", &wt_dir.display().to_string()])
                .current_dir(cwd)
                .output()
            {
                Ok(o) if o.status.success() => "Removed .prom-worktree cleanly.".into(),
                Ok(o) => format!("worktree remove failed: {}", String::from_utf8_lossy(&o.stderr)),
                Err(e) => format!("git worktree error: {e}"),
            }
        }
        "prune" => {
            let prune_out = Command::new("git")
                .args(["worktree", "prune", "-v"])
                .current_dir(cwd)
                .output()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default();
            let active_branches: String = Command::new("git")
                .args(["worktree", "list", "--porcelain"])
                .current_dir(cwd)
                .output()
                .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
                .unwrap_or_default();
            let mut deleted_branches = Vec::new();
            if let Ok(br_out) = Command::new("git").args(["branch", "--list", "prom-wt-*", "prom-swarm-*"]).current_dir(cwd).output() {
                for line in String::from_utf8_lossy(&br_out.stdout).lines() {
                    let b = line.trim().trim_start_matches("* ").trim();
                    let exact_ref = format!("branch refs/heads/{b}");
                    let still_active = active_branches.lines().any(|ln| ln.trim() == exact_ref);
                    if !b.is_empty() && !still_active
                        && Command::new("git").args(["branch", "-D", b]).current_dir(cwd).output().map(|o| o.status.success()).unwrap_or(false)
                    {
                        deleted_branches.push(b.to_string());
                    }
                }
            }
            format!(
                "Pruned worktrees: {}\nDeleted stale prom-* branches ({}): {}",
                if prune_out.is_empty() { "clean" } else { &prune_out },
                deleted_branches.len(),
                if deleted_branches.is_empty() { "none".into() } else { deleted_branches.join(", ") }
            )
        }
        "apply" | "merge" => {
            if !wt_dir.exists() {
                return format!("No worktree at {} (run `/worktree start` first).", wt_dir.display());
            }
            let branch = Command::new("git")
                .args(["rev-parse", "--abbrev-ref", "HEAD"])
                .current_dir(&wt_dir)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default();
            if branch.is_empty() || branch == "HEAD" {
                return "Could not determine .prom-worktree branch name.".into();
            }
            let status_dirty = Command::new("git")
                .args(["status", "--porcelain"])
                .current_dir(&wt_dir)
                .output()
                .ok()
                .map(|o| !String::from_utf8_lossy(&o.stdout).trim().is_empty())
                .unwrap_or(false);
            if status_dirty {
                if let Err(reason) = audit_repo_before_commit(&wt_dir) {
                    return reason;
                }
                let _ = Command::new("git").args(["add", "-A"]).current_dir(&wt_dir).output();
                let _ = Command::new("git")
                    .args(["commit", "-m", "worktree snapshot"])
                    .current_dir(&wt_dir)
                    .output();
            }
            match Command::new("git")
                .args(["merge", "--no-edit", &branch])
                .current_dir(cwd)
                .output()
            {
                Ok(o) if o.status.success() => {
                    let out_s = String::from_utf8_lossy(&o.stdout).trim().to_string();
                    format!("Applied worktree branch `{branch}` into HEAD.\n{out_s}")
                }
                Ok(o) => format!(
                    "worktree apply merge failed (resolve conflicts in cwd):\n{}",
                    String::from_utf8_lossy(&o.stderr).trim()
                ),
                Err(e) => format!("git merge failed: {e}"),
            }
        }
        "diff" => match Command::new("git").args(["diff", "--stat"]).current_dir(if wt_dir.exists() { &wt_dir } else { cwd }).output() {
            Ok(o) => String::from_utf8_lossy(&o.stdout).trim().to_string(),
            Err(e) => format!("git diff failed: {e}"),
        },
        _ => match Command::new("git").args(["worktree", "list"]).current_dir(cwd).output() {
            Ok(o) => String::from_utf8_lossy(&o.stdout).trim().to_string(),
            Err(e) => format!("git worktree list failed: {e}"),
        },
    }
}

pub fn run_codemap_cmd(arg: &str, cwd: &Path) -> String {
    let trimmed = arg.trim();
    if let Some(sym) = trimmed.strip_prefix("calls:") {
        let target = sym.trim();
        let edges = prom_core::find_call_edges(cwd, target, 20);
        if edges.is_empty() {
            return format!("No structural call edges found targeting `{target}`.");
        }
        let mut lines = vec![format!("Structural Call Edges -> `{target}` ({}):", edges.len())];
        for e in edges {
            lines.push(format!("  - `{}`:{}: `{}()` calls `{}` — {}", e.file, e.line, e.caller, e.target, e.snippet));
        }
        return lines.join("\n");
    }
    let script = cwd.join("scripts/gen_codemap.py");
    if (trimmed == "--regen" || (!cwd.join("docs/CODEMAP.md").is_file() && script.is_file()))
        && script.is_file()
    {
        match Command::new("python3").arg(&script).current_dir(cwd).output() {
            Ok(o) if o.status.success() => {
                let pr = build_pagerank_repomap(cwd, 1400);
                return format!(
                    "Regenerated {}\n\nPageRank Top Symbols:\n{}",
                    cwd.join("docs/CODEMAP.md").display(),
                    pr
                );
            }
            Ok(o) => return format!("gen_codemap failed: {}", String::from_utf8_lossy(&o.stderr)),
            Err(e) => return format!("gen_codemap error: {e}"),
        }
    }
    let map_path = cwd.join("docs/CODEMAP.md");
    let pr = build_pagerank_repomap(cwd, 2200);
    let Ok(txt) = std::fs::read_to_string(&map_path) else {
        return if pr.trim().is_empty() {
            "No docs/CODEMAP.md or ranked symbols in cwd (run `/codemap --regen`).".into()
        } else {
            format!("PageRank RepoMap ({}):\n{pr}", cwd.display())
        };
    };
    if trimmed.is_empty() {
        let head = txt.lines().take(28).collect::<Vec<_>>().join("\n");
        if pr.trim().is_empty() {
            head
        } else {
            format!("{head}\n\n── PageRank Top Symbols ──\n{pr}")
        }
    } else {
        let q = trimmed.to_ascii_lowercase();
        let mut hits: Vec<String> = txt
            .lines()
            .filter(|l| l.to_ascii_lowercase().contains(&q))
            .take(24)
            .map(str::to_string)
            .collect();
        for l in pr.lines() {
            if l.to_ascii_lowercase().contains(&q) && hits.len() < 34 {
                hits.push(format!("[PR] {l}"));
            }
        }
        if hits.is_empty() {
            format!("No CODEMAP or PageRank matches for '{trimmed}'.")
        } else {
            hits.join("\n")
        }
    }
}

pub fn run_prior_art_cmd(query: &str, cwd: &Path) -> String {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return "Usage: /prior-art [so|gh|local|all] <search term>".into();
    }
    let q = trimmed
        .strip_prefix("local ")
        .or_else(|| trimmed.strip_prefix("all "))
        .or_else(|| trimmed.strip_prefix("so "))
        .or_else(|| trimmed.strip_prefix("gh "))
        .unwrap_or(trimmed)
        .trim();
    if q.is_empty() {
        return "Usage: /prior-art [so|gh|local|all] <search term>".into();
    }
    let mut sections = Vec::new();
    if let Ok(o) = Command::new("grep")
        .args(["-rnI", "--exclude-dir=.git", "--exclude-dir=target", "--max-count=3", q, "."])
        .current_dir(cwd)
        .output()
    {
        let lines: Vec<&str> = std::str::from_utf8(&o.stdout)
            .unwrap_or("")
            .lines()
            .take(18)
            .collect();
        if !lines.is_empty() {
            sections.push(format!("Workspace matches for `{q}`:\n{}", lines.join("\n")));
        }
    }
    let data = default_data_dir();
    if let Ok(mems) = recall(&data.join("memory.db"), q, None, 6)
        && !mems.is_empty()
    {
        let mut blk = vec![format!("Memory hits ({}):", mems.len())];
        for m in mems {
            blk.push(format!("- [{}|{}] {}", m.kind, m.scope, m.content.lines().next().unwrap_or("")));
        }
        sections.push(blk.join("\n"));
    }
    if let Ok(notes) = find_notes(&data.join("notes.db"), q, 6)
        && !notes.is_empty()
    {
        let mut blk = vec![format!("Note hits ({}):", notes.len())];
        for n in notes {
            blk.push(format!("- {}: {}", n.slug, n.title));
        }
        sections.push(blk.join("\n"));
    }
    if sections.is_empty() {
        format!("No local/memory/notes prior-art hits for '{q}'.")
    } else {
        sections.join("\n\n")
    }
}

pub async fn run_prior_art_async(
    query: &str,
    cwd: &Path,
    client: &prom_agent::LlmClient,
    api_key: Option<&str>,
) -> String {
    let trimmed = query.trim();
    let (scope, term) = if let Some((h, r)) = trimmed.split_once(char::is_whitespace)
        && matches!(h.to_ascii_lowercase().as_str(), "so" | "gh" | "local" | "all")
    {
        (h.to_ascii_lowercase(), r.trim())
    } else {
        ("local".to_string(), trimmed)
    };
    let local = run_prior_art_cmd(term, cwd);
    if scope == "local" || term.is_empty() {
        return local;
    }
    let enc: String = term
        .bytes()
        .map(|b| if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.') { (b as char).to_string() } else if b == b' ' { "+".into() } else { format!("%{b:02X}") })
        .collect();
    let mut remote_sections = Vec::new();
    if matches!(scope.as_str(), "so" | "all") {
        let q_so = if scope == "so" {
            format!("site:stackoverflow.com {term}")
        } else {
            format!("stackoverflow {term}")
        };
        if let Ok(val) = client.web_search(&q_so, api_key).await {
            remote_sections.push(format!("StackOverflow / Web (`{term}`):\n{}", serde_json::to_string_pretty(&val).unwrap_or_default().chars().take(1200).collect::<String>()));
        } else {
            let url = format!("https://api.stackexchange.com/2.3/search?order=desc&sort=votes&site=stackoverflow&pagesize=5&intitle={enc}");
            if let Ok((st, txt)) = client.fetch_url_text(&url, 1500).await {
                remote_sections.push(format!("StackExchange API ({st}):\n{txt}"));
            }
        }
    }
    if matches!(scope.as_str(), "gh" | "all") {
        if let Ok(o) = Command::new("gh")
            .args(["search", "repos", term, "--limit", "5"])
            .output()
            && o.status.success()
        {
            remote_sections.push(format!("GitHub Repos (`{term}`):\n{}", String::from_utf8_lossy(&o.stdout).trim()));
        } else if let Ok(val) = client.web_search(&format!("site:github.com {term}"), api_key).await {
            remote_sections.push(format!("GitHub Web (`{term}`):\n{}", serde_json::to_string_pretty(&val).unwrap_or_default().chars().take(1200).collect::<String>()));
        }
    }
    if remote_sections.is_empty() {
        local
    } else {
        format!("{local}\n\n{}", remote_sections.join("\n\n"))
    }
}

pub fn run_mcp_cmd(cwd: &Path) -> String {
    let mut paths = vec![cwd.join(".mcp.json")];
    if let Ok(home) = std::env::var("HOME") {
        let h = PathBuf::from(home);
        paths.push(h.join(".config/prometheus/mcp.json"));
        paths.push(h.join(".gintools/mcp.json"));
    }
    let mut found = Vec::new();
    for p in paths {
        if p.is_file()
            && let Ok(raw) = std::fs::read_to_string(&p)
        {
            found.push(format!("MCP config {}:\n{}", p.display(), raw.chars().take(1200).collect::<String>()));
        }
    }
    if found.is_empty() {
        "No .mcp.json or ~/.config/prometheus/mcp.json configured.".into()
    } else {
        found.join("\n\n")
    }
}

pub fn run_remember_cmd(rest: &str, cwd: &Path, incognito: bool) -> String {
    if incognito {
        return "Incognito ON: /remember refused (amnesic mode).".into();
    }
    let text = rest.trim();
    if text.is_empty() {
        return "Usage: /remember <fact or convention>".into();
    }
    let repo_scope = cwd
        .file_name()
        .and_then(|n| n.to_str())
        .map(|s| format!("repo:{s}"))
        .unwrap_or_else(|| "global".into());
    let mem_db = prom_core::default_memory_db_path();
    match prom_core::remember(&mem_db, "fact", &repo_scope, "", text) {
        Ok(id) => format!("Remembered #{id} [{repo_scope}]: {}", text.chars().take(120).collect::<String>()),
        Err(e) => format!("remember error: {e}"),
    }
}

pub fn run_recall_cmd(rest: &str, cwd: &Path) -> String {
    let mem_db = prom_core::default_memory_db_path();
    let q = rest.trim();
    if q.is_empty() {
        match prom_core::list_recent_memories(&mem_db, 10) {
            Ok(recent) if recent.is_empty() => {
                return format!("No memories yet in {}.", mem_db.display());
            }
            Ok(recent) => {
                return recent
                    .iter()
                    .map(|m| format!("#{} [{}|{}] {}", m.id, m.kind, m.scope, m.content))
                    .collect::<Vec<_>>()
                    .join("\n");
            }
            Err(e) => return format!("recall error: {e}"),
        }
    }
    let repo_scope = cwd.file_name().and_then(|n| n.to_str()).map(|s| format!("repo:{s}"));
    match prom_core::recall(&mem_db, q, repo_scope.as_deref(), 8) {
        Ok(hits) if hits.is_empty() => format!("No memories matched '{q}'."),
        Ok(hits) => hits
            .iter()
            .map(|m| format!("#{} [{}|{}] {}", m.id, m.kind, m.scope, m.content))
            .collect::<Vec<_>>()
            .join("\n"),
        Err(e) => format!("recall error: {e}"),
    }
}

pub fn run_forget_cmd(rest: &str, incognito: bool) -> String {
    if incognito {
        return "Incognito ON: /forget refused.".into();
    }
    let q = rest.trim();
    if q.is_empty() {
        return "Usage: /forget <id | matching text>".into();
    }
    match prom_core::forget_memory(&prom_core::default_memory_db_path(), q) {
        Ok(n) => format!("Forgot {n} memory entry(s) matching '{q}'."),
        Err(e) => format!("forget error: {e}"),
    }
}

pub fn run_note_cmd(rest: &str, incognito: bool) -> String {
    let notes_db = prom_core::default_notes_db_path();
    let data_dir = prom_core::default_data_dir();
    let (sub, arg) = match rest.trim().split_once(' ') {
        Some((a, b)) => (a.trim(), b.trim()),
        None => (rest.trim(), ""),
    };
    match sub {
        "" | "ls" | "list" | "find" => match prom_core::find_notes(&notes_db, arg, 15) {
            Ok(list) if list.is_empty() => "No notes stored yet. Use `/note add <slug> | <title> | <body>`.".into(),
            Ok(list) => list
                .iter()
                .map(|n| format!("• {} ({}) — {}", n.slug, n.title, n.body.lines().next().unwrap_or("")))
                .collect::<Vec<_>>()
                .join("\n"),
            Err(e) => format!("note list error: {e}"),
        },
        "read" | "show" => match prom_core::read_note(&notes_db, arg) {
            Ok(Some(n)) => format!("# {} [{}]\nPath: {}\n\n{}", n.title, n.slug, n.path, n.body),
            Ok(None) => format!("Note '{arg}' not found."),
            Err(e) => format!("note read error: {e}"),
        },
        "rm" | "del" => {
            if incognito {
                return "Incognito ON: /note rm refused.".into();
            }
            match prom_core::delete_note(&notes_db, arg) {
                Ok(cnt) => format!("Deleted {cnt} note(s) for slug '{arg}'."),
                Err(e) => format!("note delete error: {e}"),
            }
        }
        "add" | "set" => {
            if incognito {
                return "Incognito ON: /note add refused.".into();
            }
            let parts: Vec<&str> = arg.splitn(3, '|').map(str::trim).collect();
            let (slug, title, body) = match parts.as_slice() {
                [s, t, b] => (*s, *t, *b),
                [s, b] => (*s, *s, *b),
                _ => return "Usage: /note add <slug> | <title> | <body>".into(),
            };
            if slug.is_empty() || body.is_empty() {
                return "Usage: /note add <slug> | <title> | <body>".into();
            }
            let notes_dir = data_dir.join("notes");
            let _ = std::fs::create_dir_all(&notes_dir);
            let md_path = notes_dir.join(format!("{slug}.md"));
            let _ = std::fs::write(&md_path, format!("# {title}\n\n{body}\n"));
            match prom_core::upsert_note(&notes_db, slug, title, &md_path.to_string_lossy(), body) {
                Ok(()) => format!("Saved note `{slug}` -> {}", md_path.display()),
                Err(e) => format!("note save error: {e}"),
            }
        }
        other => format!("Usage: /note <ls|find [q]|read <slug>|add <slug> | <title> | <body>|rm <slug>> (got '{other}')"),
    }
}

fn resolve_vault_pass(arg_pass: &str, data_dir: &Path) -> Option<String> {
    let trimmed = arg_pass.trim();
    if !trimmed.is_empty() {
        return Some(trimmed.to_string());
    }
    if let Ok(env_p) = std::env::var("GIN_VAULT_PASSPHRASE")
        && !env_p.trim().is_empty()
    {
        return Some(env_p.trim().to_string());
    }
    prom_core::load_cached_passphrase(data_dir)
}

pub fn run_vault_cmd(arg: &str) -> String {
    let data_dir = prom_core::default_data_dir();
    let sess_dir = prom_core::default_sessions_dir();
    let trimmed = arg.trim();
    let (sub, rest) = match trimmed.split_once(' ') {
        Some((a, b)) => (a.trim().to_ascii_lowercase(), b.trim()),
        None => (trimmed.to_ascii_lowercase(), ""),
    };
    match sub.as_str() {
        "" | "status" => prom_core::default_vault_status_summary(&data_dir),
        "remote" => match prom_core::resolve_vault_remote(&data_dir) {
            Some(r) => format!("Vault remote: {r}"),
            None => "No GIN_VAULT_REMOTE or vault_remote configured.".into(),
        },
        "lock" | "clear" => {
            prom_core::clear_cached_passphrase(&data_dir);
            "Cleared cached vault passphrase from keyctl @u.".into()
        }
        "unlock" => {
            let Some(pass) = resolve_vault_pass(rest, &data_dir) else {
                return "Usage: /vault unlock <passphrase> (or set GIN_VAULT_PASSPHRASE)".into();
            };
            match prom_core::unlock_local_vault(&data_dir, &pass, Some(&sess_dir)) {
                Ok((mems, notes)) => {
                    format!("Vault unlocked ({mems} memories, {notes} notes merged); keyctl @u cached.")
                }
                Err(e) => format!("vault unlock error: {e}"),
            }
        }
        "seal" => {
            let Some(pass) = resolve_vault_pass(rest, &data_dir) else {
                return "Usage: /vault seal [passphrase] (unlock first or pass passphrase)".into();
            };
            match prom_core::seal_local_vault(&data_dir, &pass, Some(&sess_dir)) {
                Ok((path, mems, bytes)) => {
                    format!("Vault sealed -> {} ({mems} memories, {} KiB encrypted).", path.display(), bytes / 1024)
                }
                Err(e) => format!("vault seal error: {e}"),
            }
        }
        "sync" => {
            let Some(remote_url) = prom_core::resolve_vault_remote(&data_dir) else {
                return "No vault remote configured (`GIN_VAULT_REMOTE` or `settings.json`).".into();
            };
            let Some(pass) = resolve_vault_pass(rest, &data_dir) else {
                return "Vault locked: run `/vault unlock <passphrase>` first or `/vault sync <passphrase>`.".into();
            };
            match prom_core::sync_remote_vault(&remote_url, &pass, &data_dir, Some(&sess_dir)) {
                Ok(res) => format!(
                    "Vault synced ({}, {} KiB): +{} memories, +{} notes, +{} sessions, {} conflicts preserved.",
                    res.detail,
                    res.vault_bytes / 1024,
                    res.stats.memories_added,
                    res.stats.notes_added,
                    res.stats.sessions_added,
                    res.stats.conflicts_preserved
                ),
                Err(e) => format!("vault sync error: {e}"),
            }
        }
        other => format!("Usage: /vault <status|unlock <pass>|seal [pass]|sync [pass]|lock|remote> (got '{other}')"),
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
struct TutorProgress {
    #[serde(default)]
    active_track: Option<u8>,
    #[serde(default)]
    step: usize,
    #[serde(default)]
    done: Vec<String>,
}

fn load_tutor_progress(path: &Path) -> TutorProgress {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return TutorProgress::default();
    };
    if let Ok(tp) = serde_json::from_str::<TutorProgress>(&raw) {
        return tp;
    }
    if let Ok(done) = serde_json::from_str::<Vec<String>>(&raw) {
        return TutorProgress { active_track: None, step: 0, done };
    }
    TutorProgress::default()
}

fn save_tutor_progress(path: &Path, tp: &TutorProgress) {
    if let Some(par) = path.parent() {
        let _ = std::fs::create_dir_all(par);
    }
    if let Ok(json) = serde_json::to_string_pretty(tp) {
        let _ = std::fs::write(path, json);
    }
}

fn tutor_drill_spec(track: u8) -> (&'static str, &'static str, &'static str) {
    match track {
        1 => (
            "Routing & NanoGPT",
            "Run `/sync` (or `/models`) and inspect `/mode online` / `/vpn status`.",
            "Ensure `~/.gintools/data/remote_models_cache.json` or an API key exists.",
        ),
        2 => (
            "Multi-Window & Focus",
            "Cycle layouts (`Alt+L`), swap focus (`Ctrl+W`), and save settings (`/settings save`).",
            "Save layout/settings with `/settings save` so `settings.json` persists.",
        ),
        3 => (
            "Swarm & Worktrees",
            "Try `/ask #2 | summarize README.md` or isolate edits via `/worktree start`.",
            "Create a worktree or run a worker slot / session in this repo.",
        ),
        4 => (
            "Vim, Ex & Keybinds",
            "Enable Vim (`/vim on`), test `:` Ex tab completion, or inspect `/keybind list`.",
            "Persist keymap in `~/.gintools/data/settings.json` or custom bindings in `keybinds.json`.",
        ),
        5 => (
            "Code, LSP & Safety",
            "Run `/codemap --regen` and `/diag`, or test `@Cargo.toml#L1-L20` preview via `/cat`.",
            "Generate `docs/CODEMAP.md` in workspace root.",
        ),
        6 => (
            "3D, Vision & Media",
            "Generate a biome (`/3d world island /tmp/dojo.glb`), then `/see meta` or `/preview inline`.",
            "Create `/tmp/dojo.glb` or `/tmp/prom_img.png` via `/3d` or `/img`.",
        ),
        7 => (
            "Power, GGUF MoE & CUA",
            "Inspect `/power status`, `/sandbox status`, and `/windows`.",
            "Verified on Linux sysfs power sensors & bubblewrap check.",
        ),
        _ => (
            "Memory, Notes & E2EE Vault",
            "Store a memory (`/remember test | ...`), add a note (`/note add dojo ...`), or check `/vault status`.",
            "Have >=1 entry in `memory.db`, `notes.db`, or `vault.enc`.",
        ),
    }
}

fn verify_tutor_track(track: u8, cwd: &Path) -> (bool, String) {
    let data = prom_core::default_data_dir();
    match track {
        1 => {
            let ok = prom_core::default_remote_cache_path().is_file() || prom_core::resolve_remote_api_key().is_some();
            (ok, if ok { "NanoGPT cache/API key ready.".into() } else { "Run `/sync` or configure `NANOGPT_API_KEY`.".into() })
        }
        2 => {
            let ok = prom_core::prom_settings_path().is_file();
            (ok, if ok { "Saved UI settings verified.".into() } else { "Run `/settings save` first.".into() })
        }
        3 => {
            let ok = cwd.join(".prom-worktree").exists() || !prom_core::list_sessions(&prom_core::default_sessions_dir(), false).is_empty();
            (ok, if ok { "Worktree/session state active.".into() } else { "Run `/save` or `/worktree start` first.".into() })
        }
        4 => {
            let ok = data.join("settings.json").is_file() || prom_core::default_data_dir().join("../.config/prometheus/keybinds.json").is_file();
            (ok, if ok { "Keymap/keybind config present.".into() } else { "Run `/vim on` or `/keybind list`.".into() })
        }
        5 => {
            let ok = cwd.join("docs/CODEMAP.md").is_file();
            (ok, if ok { "docs/CODEMAP.md present.".into() } else { "Run `/codemap --regen` in repo root.".into() })
        }
        6 => {
            let ok = Path::new("/tmp/dojo.glb").is_file() || Path::new("/tmp/prom_world.glb").is_file() || Path::new("/tmp/prom_img.png").is_file();
            (ok, if ok { "3D/image artifact found in /tmp.".into() } else { "Run `/3d world island /tmp/dojo.glb` first.".into() })
        }
        7 => {
            let ok = prom_core::read_power_snapshot().is_some() || prom_core::is_bwrap_available();
            (ok, if ok { "Sysfs power / sandbox runtime verified.".into() } else { "Checked sysfs power & sandbox state.".into() })
        }
        _ => {
            let ok = prom_core::memory_count(&prom_core::default_memory_db_path()) > 0 || data.join("vault.enc").is_file();
            (ok, if ok { "FTS5 memory / vault verified.".into() } else { "Run `/remember ...` or `/vault seal`.".into() })
        }
    }
}

pub fn run_tutor_cmd(arg: &str, cwd: &Path) -> String {
    let trimmed = arg.trim();
    let prog_path = prom_core::default_data_dir().join("tutor_progress.json");
    let mut tp = load_tutor_progress(&prog_path);

    if trimmed == "reset" {
        tp = TutorProgress::default();
        save_tutor_progress(&prog_path, &tp);
        return "Reset interactive Dojo progress (0/8). Run `/tutor start 1` to begin.".into();
    }

    if trimmed == "check" {
        let vram = prom_core::detect_vram_mb();
        let (mullvad_ok, mullvad_msg) = prom_core::check_mullvad_status();
        let (tor_ok, tor_msg) = prom_core::check_tor_socks(None, None);
        let bwrap = prom_core::is_bwrap_available();
        let mems = prom_core::memory_count(&prom_core::default_memory_db_path());
        let vault_ok = prom_core::default_data_dir().join("vault.enc").is_file();
        if let Some(tr) = tp.active_track {
            let (passed, detail) = verify_tutor_track(tr, cwd);
            let (title, _, hint) = tutor_drill_spec(tr);
            if passed && !tp.done.iter().any(|d| d == &tr.to_string()) {
                tp.done.push(tr.to_string());
                tp.active_track = if tr < 8 { Some(tr + 1) } else { None };
                save_tutor_progress(&prog_path, &tp);
            }
            return format!(
                "Dojo Check Track {tr} ({title}): {} — {detail}\n{}\nEnv: VRAM={}MiB bwrap={} mem={} vault={}",
                if passed { "PASS ✓" } else { "PENDING" },
                if passed { "Use `/tutor next` or continue next track.".into() } else { format!("Hint: {hint}") },
                vram, bwrap, mems, vault_ok
            );
        }
        return format!(
            "Dojo Environment Probes:\n  VRAM: {} MiB | bwrap={} | memory.db={} entries | vault.enc={}\n  Mullvad: {} ({})\n  Tor SOCKS5: {} ({})",
            vram, bwrap, mems, vault_ok, mullvad_ok, mullvad_msg, tor_ok, tor_msg
        );
    }

    if let Some(rest) = trimmed.strip_prefix("start") {
        let n = rest.trim().parse::<u8>().unwrap_or_else(|_| tp.active_track.unwrap_or(1)).clamp(1, 8);
        tp.active_track = Some(n);
        tp.step = 0;
        save_tutor_progress(&prog_path, &tp);
        let (title, drill, _) = tutor_drill_spec(n);
        return format!(
            "Started Dojo Track {n}/8 — {title}\n  Drill: {drill}\n  Verify: `/tutor check` · Hint: `/tutor hint` · Next: `/tutor next`"
        );
    }

    if trimmed == "hint" {
        let tr = tp.active_track.unwrap_or(1);
        let (title, _, hint) = tutor_drill_spec(tr);
        return format!("Dojo Hint [Track {tr} — {title}]: {hint}");
    }

    if trimmed == "next" {
        let cur = tp.active_track.unwrap_or(1);
        let next = if cur < 8 { cur + 1 } else { 1 };
        tp.active_track = Some(next);
        save_tutor_progress(&prog_path, &tp);
        let (title, drill, _) = tutor_drill_spec(next);
        return format!("Advanced to Track {next}/8 — {title}\n  Drill: {drill}");
    }

    if let Some(n) = trimmed.strip_prefix("done ").map(str::trim)
        && !n.is_empty()
        && !tp.done.contains(&n.to_string())
    {
        tp.done.push(n.to_string());
        save_tutor_progress(&prog_path, &tp);
    }

    if matches!(trimmed, "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8") {
        let tr = trimmed.parse::<u8>().unwrap_or(1);
        tp.active_track = Some(tr);
        if !tp.done.contains(&trimmed.to_string()) {
            tp.done.push(trimmed.to_string());
        }
        save_tutor_progress(&prog_path, &tp);
    }

    let badge = |n: &str| if tp.done.iter().any(|d| d == n) { "✓" } else { " " };
    match trimmed.trim_start_matches("done ").trim() {
        "1" => "Track 1 (Routing & NanoGPT): `/mode online|hybrid|offline`, `/sync`, `/models`, `/balance`, `/usage`, `/vpn`, `/fast|/caveman|/best`.".into(),
        "2" => "Track 2 (Multi-Window & Focus): `Alt+L` split/wide/quad/focus, `Ctrl+W` swap focus, `Alt+Z` zoom, `Alt+-/=` resize, `Tab` 8 tabs.".into(),
        "3" => "Track 3 (Parallel Swarm & Worktrees): `/ask <p>`, `/ask #2 | <p>`, `/fanout <p>`, `/swarm-wt 2 | <goal>`, `Esc` cancels stream.".into(),
        "4" => "Track 4 (Vim, Ex & Keybinds): `Alt+P`/`Ctrl+G`/`<SPC><SPC>` palette, cross-line `b`/`w`/`h`/`l`, `v`/`V`, `:` completion, `/keybind`.".into(),
        "5" => "Track 5 (Code, LSP & Safety): `@file#L10-L40` (PDF/EPUB), `refs:<file>`, `/pin`, `/diag`, `/undo`, `/diff`, `/commit`, `/sandbox bwrap`.".into(),
        "6" => "Track 6 (3D, Vision & Media): `/3d world island /tmp/w.glb`, `/img skybox:|sprite:|layerize:`, `/see zoom:face`, `/preview kitty`, `/speak`.".into(),
        "7" => "Track 7 (Hardware Power, GGUF & CUA): `/power status|eco|auto`, `/server props`, `/prefer balanced|gpu|cpu`, `/osd on|off`, `/cua on|dry`.".into(),
        "8" => "Track 8 (Memory, Notes & E2EE Vault): `/remember`, `/recall`, `/note`, `/vault status|unlock|sync`, `/consolidate --dry-run`.".into(),
        _ => format!(
            "Prometheus Interactive Dojo (`/tutor start <1-8>` | `/tutor check` | active={:?} | done: {}/8):\n  [{}] [1] Routing, VPN & NanoGPT   [{}] [5] Code, Diagnostics & Safety\n  [{}] [2] Multi-Window & Focus     [{}] [6] Vulkan 3D, Vision & Media\n  [{}] [3] Swarm & Git Worktrees    [{}] [7] Power, GGUF MoE & Server\n  [{}] [4] Vim, Ex & Keybinds       [{}] [8] FTS5 Memory & E2EE Vault",
            tp.active_track,
            tp.done.len().min(8),
            badge("1"), badge("5"),
            badge("2"), badge("6"),
            badge("3"), badge("7"),
            badge("4"), badge("8"),
        ),
    }
}

#[allow(dead_code)]
pub fn tutor_text(arg: &str) -> String {
    run_tutor_cmd(arg, Path::new("."))
}

/// Manage LearnHarness-style Knowledge Graph subcommands (`kg`, `due`, `path`, `review`, `learn`).
pub fn run_teach_kg_cmd(rest: &str) -> String {
    let db = prom_core::default_knowledge_graph_db_path();
    let trimmed = rest.trim();
    let (sub, arg) = match trimmed.split_once(char::is_whitespace) {
        Some((s, a)) => (s.to_ascii_lowercase(), a.trim()),
        None => (trimmed.to_ascii_lowercase(), ""),
    };
    match sub.as_str() {
        "kg" => {
            if arg.is_empty() {
                match prom_core::kg_stats(&db) {
                    Ok(s) => format!(
                        "LearnHarness KG ({}): concepts={} (mastered={}) · propositions={} · edges={} · due_now={}\nCommands: `/teach session <topic>`, `/teach path <slug>`, `/teach due`, `/teach review <slug> good`",
                        db.display(), s.concepts, s.mastered, s.propositions, s.edges, s.due_now
                    ),
                    Err(e) => format!("kg stats error: {e}"),
                }
            } else {
                match prom_core::kg_probe_topic(&db, arg) {
                    Ok(rep) => {
                        let m = rep.target.as_ref().map(|c| format!("{:.0}%", c.mastery * 100.0)).unwrap_or_else(|| "new".into());
                        let mut lines = vec![format!("KG Probe `{arg}` (mastery={m}, prereqs={}):", rep.prerequisites.len())];
                        for c in &rep.prerequisites {
                            lines.push(format!("  prereq `{}`: {:.0}% mastery", c.slug, c.mastery * 100.0));
                        }
                        for p in rep.held_propositions.iter().take(5) {
                            lines.push(format!("  ✓ held: {}", p.statement));
                        }
                        for g in rep.gaps.iter().take(5) {
                            lines.push(format!("  ! gap [{}]: {}", g.status, g.statement));
                        }
                        lines.join("\n")
                    }
                    Err(e) => format!("kg probe error: {e}"),
                }
            }
        }
        "due" => match prom_core::kg_due_reviews(&db, prom_core::unix_now_secs(), 12) {
            Ok(items) if items.is_empty() => "No spaced-repetition concepts due right now.".into(),
            Ok(items) => {
                let mut lines = vec![format!("Due Knowledge Reviews ({}):", items.len())];
                for c in items {
                    lines.push(format!("  • `{}` ({}) mastery={:.0}% reps={}", c.slug, c.title, c.mastery * 100.0, c.reps));
                }
                lines.join("\n")
            }
            Err(e) => format!("kg due error: {e}"),
        },
        "path" => {
            if arg.is_empty() {
                return "Usage: /teach path <goal_slug>".into();
            }
            match prom_core::kg_plan_path(&db, arg) {
                Ok(path) => {
                    let steps: Vec<String> = path
                        .iter()
                        .enumerate()
                        .map(|(i, c)| format!("{}. {} ({:.0}%)", i + 1, c.slug, c.mastery * 100.0))
                        .collect();
                    format!("Prerequisite Path -> `{arg}`:\n  {}", steps.join(" -> "))
                }
                Err(e) => format!("kg path error: {e}"),
            }
        }
        "review" => {
            let parts: Vec<&str> = arg.split_whitespace().collect();
            let slug = parts.first().copied().unwrap_or("");
            let grade = parts.get(1).copied().unwrap_or("good");
            if slug.is_empty() {
                return "Usage: /teach review <slug> [again|hard|good|easy]".into();
            }
            match prom_core::kg_record_review(&db, slug, grade) {
                Ok(c) => format!(
                    "Recorded review `{}` ({grade}): mastery={:.0}%, conf={:.0}%, reps={}, next_in={}h",
                    c.slug,
                    c.mastery * 100.0,
                    c.confidence * 100.0,
                    c.reps,
                    c.next_review_ts.saturating_sub(prom_core::unix_now_secs()) / 3600
                ),
                Err(e) => format!("kg review error: {e}"),
            }
        }
        "learn" => {
            let Some((slug, stmt)) = arg.split_once('|').map(|(a, b)| (a.trim(), b.trim())) else {
                return "Usage: /teach learn <concept_slug> | <held proposition statement>".into();
            };
            let _ = prom_core::kg_upsert_concept(&db, slug, slug, "general", 0.5, 0.7);
            match prom_core::kg_add_proposition(&db, slug, stmt, "held", "") {
                Ok(id) => format!("Recorded held proposition #{id} on `{slug}`."),
                Err(e) => format!("kg learn error: {e}"),
            }
        }
        _ => "Usage: /teach [kg [slug]|due|path <slug>|review <slug> <grade>|learn <slug> | <stmt>|session <topic>|off|brief|deep]".into(),
    }
}

pub fn parse_and_save_external_baseline(spec: &str) -> std::result::Result<String, String> {
    let segs: Vec<&str> = spec.split('|').map(str::trim).collect();
    if segs.len() < 4 {
        return Err(
            "Usage: model_id|external_harness|benchmark|score_pct[|cost_usd[|source[|notes]]]"
                .to_string(),
        );
    }
    let score_pct: f64 = segs[3]
        .trim_end_matches('%')
        .parse()
        .map_err(|_| format!("invalid score_pct '{}'", segs[3]))?;
    let avg_cost_usd = segs
        .get(4)
        .filter(|s| !s.is_empty() && **s != "-")
        .and_then(|s| s.trim_start_matches('$').parse::<f64>().ok());
    let source = segs.get(5).copied().unwrap_or("").to_string();
    let notes = segs.get(6).copied().unwrap_or("").to_string();
    let entry = prom_core::ExternalBaseline {
        model_id: segs[0].to_string(),
        canonical_family: prom_core::canonical_model_family(segs[0]),
        external_harness: segs[1].to_string(),
        benchmark: segs[2].to_string(),
        score_pct,
        avg_cost_usd,
        tok_per_s: None,
        source,
        notes,
        updated_at: prom_core::unix_now_secs(),
    };
    prom_core::upsert_external_baseline(&prom_core::default_external_baselines_path(), entry.clone())
        .map_err(|e| format!("failed saving baseline: {e}"))?;
    Ok(format!(
        "Saved external baseline: {} | {}/{} = {:.1}%",
        entry.model_id, entry.external_harness, entry.benchmark, entry.score_pct
    ))
}

pub fn format_bench_models_report(limit: usize, baselines_only: bool) -> String {
    let baselines = prom_core::load_external_baselines(&prom_core::default_external_baselines_path());
    let runs = if baselines_only {
        Vec::new()
    } else {
        prom_core::load_model_evals(&prom_core::default_model_evals_path(), limit)
    };
    prom_core::format_eval_comparison_table(&runs, &baselines)
}

/// Offline self-benchmark scoring fuzzy edits, doom-loop detection, observation masking, KG & PageRank codemap.
pub fn run_harness_benchmark(cwd: &Path, as_json: bool) -> String {
    let t0 = std::time::Instant::now();

    // 1. Fuzzy edit benchmark (exact, trim_end, indent_agnostic)
    let sample = "fn compute(x: i32) -> i32 {\n    let y = x + 1;   \n    y * 2\n}\n";
    let exact_ok = prom_agent::fuzzy_edit_replace(sample, "    y * 2", "    y * 3")
        .map(|(_, m)| m == "exact")
        .unwrap_or(false);
    let trim_ok = prom_agent::fuzzy_edit_replace(sample, "    let y = x + 1;\n    y * 2", "    let y = x + 2;\n    y * 2")
        .map(|(_, m)| m == "trim_end")
        .unwrap_or(false);
    let indent_ok = prom_agent::fuzzy_edit_replace(sample, "let y = x + 1;\ny * 2", "    let y = x + 4;\n    y * 2")
        .map(|(_, m)| m == "indent_agnostic")
        .unwrap_or(false);

    // 2. Doom-loop & oscillation breaker
    let exact_loop = prom_agent::detect_doom_loop(&[
        ("edit_file:a".into(), false),
        ("edit_file:a".into(), false),
    ])
    .is_some();
    let cycle_loop = prom_agent::detect_doom_loop(&[
        ("edit:a".into(), false),
        ("bg_cmd:test".into(), false),
        ("edit:a".into(), false),
        ("bg_cmd:test".into(), false),
    ])
    .is_some();

    // 3. Observation masking compression ratio
    let big_log = "line\n".repeat(400);
    let msgs: Vec<prom_agent::ChatMessage> = (0..8)
        .map(|i| prom_agent::ChatMessage {
            role: "tool".into(),
            content: Some(serde_json::Value::String(format!("call_{i}:{big_log}"))),
            tool_call_id: Some(format!("id_{i}")),
            tool_calls: None,
        })
        .collect();
    let raw_bytes: usize = msgs.iter().filter_map(|m| m.content.as_ref().and_then(|v| v.as_str())).map(str::len).sum();
    let masked = prom_agent::mask_stale_tool_observations(&msgs, 2);
    let masked_bytes: usize = masked.iter().filter_map(|m| m.content.as_ref().and_then(|v| v.as_str())).map(str::len).sum();
    let saved_pct = if raw_bytes > 0 { 100.0 * (raw_bytes - masked_bytes) as f64 / raw_bytes as f64 } else { 0.0 };

    // 4. LearnHarness KG pathing + FSRS review roundtrip
    let tmp_kg = std::env::temp_dir().join(format!("prom_bench_kg_{}.db", std::process::id()));
    let _ = std::fs::remove_file(&tmp_kg);
    let _ = prom_core::kg_upsert_concept(&tmp_kg, "rust_ownership", "Ownership", "rust", 0.9, 0.9);
    let _ = prom_core::kg_upsert_concept(&tmp_kg, "lifetimes", "Lifetimes", "rust", 0.3, 0.4);
    let _ = prom_core::kg_upsert_concept(&tmp_kg, "async_pin", "Async Pin", "rust", 0.1, 0.2);
    let _ = prom_core::kg_add_edge(&tmp_kg, "rust_ownership", "lifetimes", "prerequisite");
    let _ = prom_core::kg_add_edge(&tmp_kg, "lifetimes", "async_pin", "prerequisite");
    let _ = prom_core::kg_add_proposition(&tmp_kg, "lifetimes", "References must not outlive referent", "held", "borrow checker");
    let kg_path_len = prom_core::kg_plan_path(&tmp_kg, "async_pin").map(|v| v.len()).unwrap_or(0);
    let kg_rev_ok = prom_core::kg_record_review(&tmp_kg, "lifetimes", "easy").map(|c| c.mastery > 0.5).unwrap_or(false);
    let _ = std::fs::remove_file(&tmp_kg);

    // 5. PageRank codemap speed & structural AST call-edges
    let pr_t0 = std::time::Instant::now();
    let pr = prom_core::build_pagerank_repomap(cwd, 2000);
    let pr_ms = pr_t0.elapsed().as_secs_f64() * 1000.0;

    // 6. Persistent stateful shell (session_shell) + AST call-edge check
    let pshell = prom_agent::shell::PersistentShellSession::new(cwd, prom_core::SandboxMode::Off);
    let _ = pshell.exec("export PROM_BENCH_STATE=ok_stateful");
    let shell_ok = pshell
        .exec("printf '%s' \"$PROM_BENCH_STATE\"")
        .map(|r| r.output.trim() == "ok_stateful")
        .unwrap_or(false);
    let call_edge_cnt = prom_core::find_call_edges(cwd, "fuzzy_edit_replace", 10).len();
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 7. Atomic tool-call group compaction check + Composite seesaw regression check (deer-flow & epic-harness)
    let mut pair_msgs = vec![
        prom_agent::ChatMessage::text("system", "sys"),
        prom_agent::ChatMessage::text("user", "u1"),
        prom_agent::ChatMessage::text("assistant", "a1"),
        prom_agent::ChatMessage {
            role: "assistant".into(),
            content: None,
            tool_call_id: None,
            tool_calls: Some(vec![prom_agent::ToolCall {
                id: "c1".into(),
                call_type: "function".into(),
                function: prom_agent::ToolCallFn { name: "read_file".into(), arguments: "{}".into() },
            }]),
        },
        prom_agent::ChatMessage { role: "tool".into(), content: Some(serde_json::json!("ok")), tool_call_id: Some("c1".into()), tool_calls: None },
        prom_agent::ChatMessage::text("assistant", "a2"),
        prom_agent::ChatMessage::text("user", "u3"),
    ];
    let compacted_ok = prom_agent::compact_messages_on_overflow(&mut pair_msgs)
        && pair_msgs.get(1).is_some_and(|m| m.role != "tool");
    let checks = [exact_ok, trim_ok, indent_ok, exact_loop, cycle_loop, saved_pct >= 50.0, kg_path_len > 0, kg_rev_ok, !pr.is_empty(), shell_ok, compacted_ok];
    let score = checks.iter().filter(|&&b| b).count() as f64 / checks.len() as f64;
    let seesaw_note = match prom_core::check_and_update_seesaw(&prom_core::default_seesaw_path(), "bench_harness", score, 0.10) {
        Ok(best) => format!("PASS (score={score:.2}, best={best:.2})"),
        Err(msg) => format!("REGRESSED ({msg})"),
    };
    prom_core::record_verdict(
        &prom_core::default_verdicts_path(),
        !seesaw_note.starts_with("REGRESSED") && score >= 0.85,
        "bench_harness",
        &seesaw_note,
    );

    if as_json {
        return serde_json::to_string_pretty(&serde_json::json!({
            "fuzzy_edit": { "exact": exact_ok, "trim_end": trim_ok, "indent_agnostic": indent_ok },
            "doom_loop": { "exact_repeat": exact_loop, "abab_oscillation": cycle_loop },
            "observation_masking": { "raw_bytes": raw_bytes, "masked_bytes": masked_bytes, "saved_pct": (saved_pct * 10.0).round() / 10.0 },
            "learnharness_kg": { "unmastered_path_len": kg_path_len, "fsrs_review_ok": kg_rev_ok },
            "repomap_pagerank": { "chars": pr.len(), "call_edges": call_edge_cnt, "elapsed_ms": (pr_ms * 10.0).round() / 10.0 },
            "persistent_shell": { "state_preserved": shell_ok },
            "atomic_compaction": { "pair_preserved": compacted_ok },
            "seesaw": { "score": score, "status": seesaw_note },
            "total_ms": (total_ms * 10.0).round() / 10.0
        }))
        .unwrap_or_default();
    }
    format!(
        "Prometheus-RS Harness Benchmark ({total_ms:.1}ms):\n  1. Fuzzy edit_file (3-tier)   : exact={} trim_end={} indent={}\n  2. Doom-loop & ABAB breaker   : repeat={} oscillation={}\n  3. Stale tool obs masking     : {raw_bytes} -> {masked_bytes} bytes ({saved_pct:.1}% KV saved)\n  4. LearnHarness KG + FSRS     : path_steps={kg_path_len} spaced_review={kg_rev_ok}\n  5. PageRank + Call-Edges      : {} chars, {call_edge_cnt} edges in {pr_ms:.1}ms\n  6. Persistent session_shell   : state_preserved={shell_ok}\n  7. Atomic tool-pair compact   : preserved={compacted_ok}\n  8. Seesaw Regression Gate     : {seesaw_note}",
        exact_ok, trim_ok, indent_ok, exact_loop, cycle_loop, pr.len()
    )
}

pub fn run_vpn_cmd(arg: &str, data_dir: &Path) -> String {
    let trimmed = arg.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed == "status" {
        let mode = prom_core::resolve_vpn_mode();
        let (ok, msg) = prom_core::verify_vpn_guard(mode);
        let url = prom_core::resolve_vpn_aware_base_url(mode);
        return format!("VPN guard={} (ok={}) | {}\nEndpoint: {url}", mode.as_str(), ok, msg);
    }
    if trimmed == "rotate" {
        let (ok, msg) = prom_core::rotate_mullvad_relay(&[]);
        return format!("Mullvad rotate (ok={ok}): {msg}");
    }
    let mode = prom_core::VpnMode::parse(&trimmed);
    prom_core::persist_vpn_mode(mode, data_dir);
    let (ok, msg) = prom_core::verify_vpn_guard(mode);
    let url = prom_core::resolve_vpn_aware_base_url(mode);
    format!("VPN guard -> {} (ok={}) | {}\nEndpoint: {url}", mode.as_str(), ok, msg)
}

pub fn run_speak_cmd(text: &str) -> String {
    let clean = text.trim();
    if clean.is_empty() {
        return "Usage: /speak [female:|male:|fr:] <text or @file>".into();
    }
    match prom_core::speak_text(clean, None, false) {
        Ok(rep) => format!("Speaking via `{}:{}` ({} chars)...", rep.backend, rep.voice, rep.chars),
        Err(_) => "NO_LOCAL_TTS".into(),
    }
}

pub fn run_inventory_cmd(rest: &str, incognito: bool) -> String {
    let inv_db = prom_core::default_inventory_db_path();
    let parts: Vec<&str> = rest.trim().splitn(2, ' ').collect();
    let sub = parts.first().copied().unwrap_or("find");
    let arg = parts.get(1).copied().unwrap_or("").trim();
    match sub {
        "put" | "set" => {
            if incognito { return "Incognito ON: /inventory put refused.".into(); }
            let segs: Vec<&str> = arg.splitn(3, '|').map(str::trim).collect();
            let (k, cat, v) = match segs.as_slice() {
                [k, c, v] => (*k, *c, *v),
                [k, v] => (*k, "general", *v),
                _ => return "Usage: /inventory put <key> | [category |] <value>".into(),
            };
            match prom_core::inventory_put(&inv_db, k, cat, v) {
                Ok(()) => format!("Stored inventory `{k}` [{cat}]"),
                Err(e) => format!("inventory put error: {e}"),
            }
        }
        "get" => match prom_core::inventory_get(&inv_db, arg) {
            Ok(Some(e)) => format!("{} [{}] = {}", e.key, e.category, e.value),
            Ok(None) => format!("Inventory key '{arg}' not found."),
            Err(e) => format!("inventory get error: {e}"),
        },
        "rm" | "del" => {
            if incognito { return "Incognito ON: /inventory rm refused.".into(); }
            match prom_core::inventory_rm(&inv_db, arg) {
                Ok(n) => format!("Removed {n} item(s) for `{arg}`."),
                Err(e) => format!("inventory rm error: {e}"),
            }
        }
        _ => match prom_core::inventory_find(&inv_db, if sub == "find" || sub == "ls" { arg } else { rest }, 15) {
            Ok(items) if items.is_empty() => "Inventory empty. Use `/inventory put <key> | <cat> | <val>`.".into(),
            Ok(items) => items.iter().map(|i| format!("• {} [{}] = {}", i.key, i.category, i.value)).collect::<Vec<_>>().join("\n"),
            Err(e) => format!("inventory error: {e}"),
        },
    }
}

pub fn run_heartbeat_cmd(rest: &str, cwd: &Path) -> String {
    let data_dir = prom_core::default_data_dir();
    let pid_file = data_dir.join("heartbeat.pid");
    let log_file = data_dir.join("heartbeat.log");
    let trimmed = rest.trim();
    let (sub, goal) = match trimmed.split_once(' ') {
        Some((a, b)) => (a.trim(), b.trim()),
        None => (trimmed, ""),
    };
    match sub {
        "start" => {
            let mut interval_s = 45u64;
            let goal_clean = if let Some(after_iv) = goal.strip_prefix("--interval").map(str::trim) {
                if let Some((iv_s, rem)) = after_iv.split_once(char::is_whitespace) {
                    interval_s = iv_s.parse::<u64>().unwrap_or(45).clamp(5, 3600);
                    rem.trim()
                } else {
                    ""
                }
            } else {
                goal
            };
            if goal_clean.is_empty() {
                return "Usage: /heartbeat start [--interval 45] <goal>".into();
            }
            let _ = std::fs::create_dir_all(&data_dir);
            let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("prom"));
            let log_redirect = std::fs::OpenOptions::new().create(true).append(true).open(&log_file);
            let Ok(log_out) = log_redirect else {
                return format!("Failed opening {}", log_file.display());
            };
            let log_err = log_out.try_clone().unwrap_or_else(|_| std::fs::File::open("/dev/null").unwrap());
            match Command::new(&exe)
                .args(["heartbeat-daemon", "--goal", goal_clean, "--interval", &interval_s.to_string()])
                .current_dir(cwd)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::from(log_out))
                .stderr(std::process::Stdio::from(log_err))
                .spawn()
            {
                Ok(ch) => {
                    let _ = std::fs::write(&pid_file, ch.id().to_string());
                    format!("Heartbeat watchdog started (PID {}, {}s ticks) -> {}", ch.id(), interval_s, log_file.display())
                }
                Err(e) => format!("heartbeat start error: {e}"),
            }
        }
        "stop" => {
            if let Ok(pid_s) = std::fs::read_to_string(&pid_file) {
                let pid = pid_s.trim();
                let _ = Command::new("kill").arg(pid).status();
                let _ = std::fs::remove_file(&pid_file);
                format!("Stopped heartbeat PID {pid}.")
            } else {
                "No active heartbeat PID file.".into()
            }
        }
        "attach" | "log" => {
            let tail = std::fs::read_to_string(&log_file)
                .map(|s| s.lines().rev().take(25).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n"))
                .unwrap_or_else(|_| "No heartbeat log yet.".into());
            format!("Heartbeat log ({}):\n{tail}", log_file.display())
        }
        _ => {
            let pid = std::fs::read_to_string(&pid_file).ok().map(|s| s.trim().to_string());
            let alive = pid.as_deref().map(|p| Path::new(&format!("/proc/{p}")).exists()).unwrap_or(false);
            let fg_busy = prom_core::prom_fg_lock_path().is_file();
            format!("Heartbeat: running={alive} (pid={:?}) | fg_gpu_lock={fg_busy} | log={}", pid, log_file.display())
        }
    }
}

pub fn render_inline_png_summary(png_path: &Path) -> Result<String> {
    let bytes = std::fs::read(png_path)?;
    let img = prom_render::png_dec::decode_png(&bytes)?;
    let tw = (img.width as usize).clamp(4, 44);
    let th = (img.height as usize).div_ceil(2).clamp(2, 14);
    let mut rgb = Vec::with_capacity((img.width as usize) * (img.height as usize) * 3);
    let (chunks, _) = img.rgba.as_chunks::<4>();
    for px in chunks {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    let mut ansi_rows = Vec::new();
    let _ = emit_ansi_halfblock_diff(
        &rgb,
        img.width,
        img.height,
        tw as u16,
        th as u16,
        1,
        1,
        0,
        &mut ansi_rows,
    );
    let mut out = vec![format!("Preview {} ({}x{}):", png_path.display(), img.width, img.height)];
    out.extend(ansi_rows);
    Ok(out.join("\n"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioSourceInfo {
    pub index: String,
    pub name: String,
    pub description: String,
    pub muted: bool,
    pub state: String,
    pub is_monitor: bool,
    pub is_default: bool,
}

fn voice_pref_path(name: &str) -> PathBuf {
    default_data_dir().join(name)
}

pub(crate) fn load_voice_pref(file: &str, env_vars: &[&str]) -> Option<String> {
    for var in env_vars {
        if let Ok(v) = std::env::var(var)
            && !v.trim().is_empty()
        {
            return Some(v.trim().to_string());
        }
    }
    std::fs::read_to_string(voice_pref_path(file))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub(crate) fn save_voice_pref(file: &str, val: &str) {
    let clean = val.trim();
    if !clean.is_empty() {
        let _ = prom_core::atomic_write_bytes(&voice_pref_path(file), format!("{clean}\n").as_bytes());
    }
}

pub fn load_saved_voice_source() -> Option<String> {
    load_voice_pref("voice_source", &["PROM_VOICE_SOURCE", "GIN_VOICE_SOURCE"])
}

pub fn save_voice_source(name: &str) {
    save_voice_pref("voice_source", name);
}

pub fn load_voice_lang() -> String {
    load_voice_pref("voice_lang", &["PROM_WHISPER_LANG", "GIN_WHISPER_LANG"])
        .unwrap_or_else(|| "auto".into())
}

pub fn save_voice_lang(lang: &str) -> Result<String> {
    let clean = lang.trim().to_ascii_lowercase();
    if clean.is_empty() || clean.len() > 12 || !clean.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
        bail!("invalid Whisper language code `{lang}` (use `en`, `fr`, `es`, `de`, `auto`, ...)");
    }
    save_voice_pref("voice_lang", &clean);
    Ok(format!("Voice language -> `{clean}`"))
}

pub fn load_voice_engine() -> String {
    match load_voice_pref("voice_engine", &["PROM_VOICE_ENGINE", "GIN_VOICE_ENGINE"])
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("cloud" | "remote") => "cloud".into(),
        Some("local") => "local".into(),
        _ => "auto".into(),
    }
}

pub fn save_voice_engine(engine: &str) -> Result<String> {
    let norm = match engine.trim().to_ascii_lowercase().as_str() {
        "auto" => "auto",
        "local" | "offline" => "local",
        "cloud" | "remote" | "online" => "cloud",
        _ => bail!("usage: /voice engine <auto|local|cloud>"),
    };
    save_voice_pref("voice_engine", norm);
    Ok(format!("Voice STT engine -> `{norm}`"))
}

/// Parse `pactl list sources` output (with optional `default_name`) into structured `AudioSourceInfo`s.
pub fn parse_pactl_sources_output(default_name: &str, raw: &str) -> Vec<AudioSourceInfo> {
    let mut sources = Vec::new();
    let mut cur: Option<AudioSourceInfo> = None;
    let push_cur = |slot: &mut Option<AudioSourceInfo>, out: &mut Vec<AudioSourceInfo>| {
        if let Some(mut s) = slot.take()
            && !s.name.is_empty()
        {
            s.is_monitor = s.name.ends_with(".monitor");
            s.is_default = !default_name.is_empty() && s.name == default_name;
            if s.description.is_empty() {
                s.description = s.name.clone();
            }
            out.push(s);
        }
    };
    for raw_line in raw.lines() {
        let line = raw_line.trim();
        if let Some(idx) = line.strip_prefix("Source #") {
            push_cur(&mut cur, &mut sources);
            cur = Some(AudioSourceInfo {
                index: idx.trim().to_string(),
                name: String::new(),
                description: String::new(),
                muted: false,
                state: "UNKNOWN".into(),
                is_monitor: false,
                is_default: false,
            });
            continue;
        }
        let Some(ref mut item) = cur else {
            continue;
        };
        if let Some(v) = line.strip_prefix("Name:") {
            item.name = v.trim().to_string();
        } else if let Some(v) = line.strip_prefix("Description:") {
            item.description = v.trim().to_string();
        } else if let Some(v) = line.strip_prefix("State:") {
            item.state = v.trim().to_string();
        } else if let Some(v) = line.strip_prefix("Mute:") {
            item.muted = v.trim().eq_ignore_ascii_case("yes");
        }
    }
    push_cur(&mut cur, &mut sources);
    sources
}

/// Inspect active PipeWire/PulseAudio sources via `pactl`, returning `(default_name, sources)`.
pub fn list_audio_sources() -> (String, Vec<AudioSourceInfo>) {
    if !find_bin_on_path("pactl") {
        return (String::new(), Vec::new());
    }
    let default_name = Command::new("pactl")
        .args(["get-default-source"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let list_out = Command::new("pactl")
        .args(["list", "sources"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();
    if !list_out.is_empty() {
        return (default_name.clone(), parse_pactl_sources_output(&default_name, &list_out));
    }
    let short_out = Command::new("pactl")
        .args(["list", "short", "sources"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();
    let sources = short_out
        .lines()
        .filter_map(|l| {
            let mut cols = l.split_whitespace();
            let index = cols.next()?.to_string();
            let name = cols.next()?.to_string();
            let state = l.split_whitespace().last().unwrap_or("UNKNOWN").to_string();
            Some(AudioSourceInfo {
                index,
                is_monitor: name.ends_with(".monitor"),
                is_default: !default_name.is_empty() && name == default_name,
                description: name.clone(),
                name,
                muted: false,
                state,
            })
        })
        .collect();
    (default_name, sources)
}

/// Select the best capture microphone, preferring explicit saved/env mic, then non-monitor hardware mics.
pub fn pick_best_capture_source(
    default_name: &str,
    saved: Option<&str>,
    sources: &[AudioSourceInfo],
) -> Option<AudioSourceInfo> {
    if let Some(pref) = saved.map(str::trim).filter(|s| !s.is_empty())
        && let Some(found) = sources
            .iter()
            .find(|s| !s.muted && (s.name.eq_ignore_ascii_case(pref) || s.description.to_ascii_lowercase().contains(&pref.to_ascii_lowercase())))
    {
        return Some(found.clone());
    }
    if !default_name.is_empty()
        && let Some(def) = sources
            .iter()
            .find(|s| s.name == default_name && !s.is_monitor && !s.muted)
    {
        return Some(def.clone());
    }
    let state_rank = |st: &str| -> u8 {
        match st.to_ascii_uppercase().as_str() {
            "RUNNING" => 0,
            "IDLE" => 1,
            "SUSPENDED" => 2,
            _ => 3,
        }
    };
    let mut hw: Vec<&AudioSourceInfo> = sources.iter().filter(|s| !s.is_monitor && !s.muted).collect();
    hw.sort_by_key(|s| state_rank(&s.state));
    if let Some(first) = hw.into_iter().next() {
        return Some(first.clone());
    }
    sources
        .iter()
        .find(|s| !s.is_monitor)
        .or_else(|| sources.iter().find(|s| s.name == default_name))
        .or_else(|| sources.first())
        .cloned()
}

pub fn resolve_active_voice_source() -> Option<AudioSourceInfo> {
    let (def, sources) = list_audio_sources();
    let saved = load_saved_voice_source();
    if let Some(chosen) = pick_best_capture_source(&def, saved.as_deref(), &sources) {
        return Some(chosen);
    }
    saved.map(|name| AudioSourceInfo {
        index: "env".into(),
        description: name.clone(),
        muted: false,
        state: "SET".into(),
        is_monitor: name.ends_with(".monitor"),
        is_default: true,
        name,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioCardInfo {
    pub index: String,
    pub name: String,
    pub description: String,
    pub active_profile: String,
    pub input_profiles: Vec<String>,
}

/// Parse `pactl list cards` output into cards, extracting profiles that expose at least 1 input source.
pub fn parse_pactl_cards_output(raw: &str) -> Vec<AudioCardInfo> {
    let mut cards = Vec::new();
    let mut cur: Option<AudioCardInfo> = None;
    let mut in_profiles = false;
    let push_cur = |slot: &mut Option<AudioCardInfo>, out: &mut Vec<AudioCardInfo>| {
        if let Some(mut c) = slot.take()
            && !c.name.is_empty()
        {
            if c.description.is_empty() {
                c.description = c.name.clone();
            }
            out.push(c);
        }
    };
    for raw_line in raw.lines() {
        let line = raw_line.trim();
        if let Some(idx) = line.strip_prefix("Card #") {
            push_cur(&mut cur, &mut cards);
            in_profiles = false;
            cur = Some(AudioCardInfo {
                index: idx.trim().to_string(),
                name: String::new(),
                description: String::new(),
                active_profile: String::new(),
                input_profiles: Vec::new(),
            });
            continue;
        }
        let Some(ref mut card) = cur else {
            continue;
        };
        if line == "Profiles:" {
            in_profiles = true;
            continue;
        }
        if let Some(v) = line.strip_prefix("Active Profile:") {
            in_profiles = false;
            card.active_profile = v.trim().to_string();
            continue;
        }
        if line.starts_with("Ports:") || line.starts_with("Properties:") || line.starts_with("Sinks:") {
            in_profiles = false;
        }
        if in_profiles {
            if let Some((pname, meta)) = line.split_once(": ") {
                let pclean = pname.trim();
                let has_source = meta.contains("sources:")
                    && !meta.contains("sources: 0")
                    && !pclean.eq_ignore_ascii_case("off");
                if has_source {
                    card.input_profiles.push(pclean.to_string());
                }
            }
            continue;
        }
        if let Some(v) = line.strip_prefix("Name:") {
            card.name = v.trim().to_string();
        } else if let Some(v) = line.strip_prefix("device.description = ") {
            card.description = v.trim().trim_matches('"').to_string();
        } else if card.description.is_empty()
            && let Some(v) = line.strip_prefix("alsa.card_name = ")
        {
            card.description = v.trim().trim_matches('"').to_string();
        }
    }
    push_cur(&mut cur, &mut cards);
    cards
}

pub(crate) fn preferred_input_profile(profiles: &[String]) -> Option<String> {
    profiles
        .iter()
        .find(|p| p.starts_with("output:analog-stereo+input:"))
        .or_else(|| profiles.iter().find(|p| p.contains("+input:")))
        .or_else(|| profiles.iter().find(|p| p.starts_with("input:")))
        .or_else(|| profiles.first())
        .cloned()
}

pub fn list_dormant_capture_cards() -> Vec<AudioCardInfo> {
    if !find_bin_on_path("pactl") {
        return Vec::new();
    }
    let Ok(out) = Command::new("pactl").args(["list", "cards"]).output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    parse_pactl_cards_output(&String::from_utf8_lossy(&out.stdout))
        .into_iter()
        .filter(|c| c.active_profile.eq_ignore_ascii_case("off") && !c.input_profiles.is_empty())
        .collect()
}

pub fn format_audio_sources_summary(
    default_name: &str,
    saved: Option<&str>,
    sources: &[AudioSourceInfo],
    include_monitors: bool,
) -> String {
    let visible: Vec<&AudioSourceInfo> = sources
        .iter()
        .filter(|s| include_monitors || !s.is_monitor)
        .collect();
    let dormant = list_dormant_capture_cards();
    if visible.is_empty() && dormant.is_empty() {
        return "No capture microphones found via `pactl` (check PipeWire/WirePlumber or pass `/voice mic all`).".into();
    }
    let best = pick_best_capture_source(default_name, saved, sources);
    let mut lines = vec![format!(
        "Microphones ({} capture source{}):",
        visible.len(),
        if visible.len() == 1 { "" } else { "s" }
    )];
    for (i, s) in visible.iter().enumerate() {
        let mut tags = Vec::new();
        if best.as_ref().is_some_and(|b| b.name == s.name) {
            tags.push("active");
        }
        if s.is_default {
            tags.push("default");
        }
        if s.muted {
            tags.push("MUTED");
        }
        if s.is_monitor {
            tags.push("monitor");
        }
        let tag_str = if tags.is_empty() {
            s.state.clone()
        } else {
            format!("{}, {}", tags.join(","), s.state)
        };
        lines.push(format!("  [{}] {} ({}) [{}]", i + 1, s.description, s.name, tag_str));
    }
    if !dormant.is_empty() {
        lines.push("Dormant audio cards (PipeWire profile=off):".into());
        for c in &dormant {
            let prof = preferred_input_profile(&c.input_profiles).unwrap_or_else(|| "pro-audio".into());
            lines.push(format!(
                "  [card] {} ({}) [profile=off; supports `{}` -> activate with `prom voice mic {}`]",
                c.description, c.name, prof, c.description
            ));
        }
    }
    lines.push("Switch with `/voice mic <index|name>`, or run `/voice mic test`.".into());
    lines.join("\n")
}

/// Select active PipeWire/Pulse capture source by 1-based capture index, exact name, or substring.
/// Also activates dormant PipeWire cards (`Active Profile: off`, e.g. Elgato Wave:3 `pro-audio`) on match.
pub fn select_audio_source(query: &str) -> Result<String> {
    let q = query.trim();
    if q.is_empty() {
        bail!("usage: /voice mic <index|name|test|all>");
    }
    let (_def, mut all_sources) = list_audio_sources();
    let ql = q.to_ascii_lowercase();

    let find_matching_source = |srcs: &[AudioSourceInfo]| -> Option<AudioSourceInfo> {
        let mics: Vec<&AudioSourceInfo> = srcs.iter().filter(|s| !s.is_monitor).collect();
        if let Ok(one_idx) = q.parse::<usize>()
            && one_idx >= 1
            && one_idx <= mics.len()
        {
            return Some(mics[one_idx - 1].clone());
        }
        mics.iter()
            .copied()
            .chain(srcs.iter())
            .find(|s| s.name.eq_ignore_ascii_case(q))
            .or_else(|| {
                mics.iter()
                    .copied()
                    .chain(srcs.iter())
                    .find(|s| {
                        s.name.to_ascii_lowercase().contains(&ql)
                            || s.description.to_ascii_lowercase().contains(&ql)
                    })
            })
            .cloned()
    };

    let mut activated_card_note = String::new();
    let target = match find_matching_source(&all_sources) {
        Some(t) => t,
        None => {
            let dormant = list_dormant_capture_cards();
            let matched_card = dormant.into_iter().find(|c| {
                c.name.to_ascii_lowercase().contains(&ql)
                    || c.description.to_ascii_lowercase().contains(&ql)
            });
            let Some(card) = matched_card else {
                bail!("no microphone or dormant card matching `{q}` (run `/voice mic` to list)");
            };
            let prev_sink = Command::new("pactl")
                .args(["get-default-sink"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .filter(|s| !s.is_empty());
            let prof = preferred_input_profile(&card.input_profiles)
                .unwrap_or_else(|| "pro-audio".into());
            let set_prof = Command::new("pactl")
                .args(["set-card-profile", &card.name, &prof])
                .output()?;
            if !set_prof.status.success() {
                bail!(
                    "pactl set-card-profile `{}` `{prof}` failed: {}",
                    card.name,
                    String::from_utf8_lossy(&set_prof.stderr).trim()
                );
            }
            if let Some(ref sink) = prev_sink {
                let _ = Command::new("pactl").args(["set-default-sink", sink]).output();
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
            all_sources = list_audio_sources().1;
            activated_card_note = format!(" (activated card profile `{prof}`)");
            let card_key = card
                .name
                .strip_prefix("alsa_card.")
                .unwrap_or(&card.name)
                .to_ascii_lowercase();
            all_sources
                .iter()
                .find(|s| {
                    !s.is_monitor
                        && (s.name.to_ascii_lowercase().contains(&card_key)
                            || s.name.to_ascii_lowercase().contains(&ql)
                            || s.description.to_ascii_lowercase().contains(&ql))
                })
                .cloned()
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "activated profile `{prof}` on `{}`, but PipeWire has not exposed its source yet (re-run `/voice mic`)",
                        card.description
                    )
                })?
        }
    };

    if find_bin_on_path("pactl") {
        let out = Command::new("pactl")
            .args(["set-default-source", &target.name])
            .output()?;
        if !out.status.success() {
            bail!(
                "pactl set-default-source failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        let _ = Command::new("pactl")
            .args(["set-source-mute", &target.name, "0"])
            .output();
    }
    save_voice_source(&target.name);
    Ok(format!(
        "Mic active -> {} ({}){}",
        target.description, target.name, activated_card_note
    ))
}

/// Compute `(raw_rms, speech_band_rms, zero_crossing_rate)` across 16-bit LE mono PCM bytes,
/// updating the high-pass state (`~220 Hz` @ 16kHz) cleanly across sequential chunks.
pub(crate) fn pcm_speech_metrics_i16le(chunk: &[u8], hp_prev_in: &mut f64, hp_prev_out: &mut f64) -> (f64, f64, f64) {
    let pairs = chunk.len() / 2;
    if pairs == 0 {
        return (0.0, 0.0, 0.0);
    }
    const HP_ALPHA: f64 = 0.917; // ~220 Hz @ 16 kHz high-pass removes DC & 50/60 Hz hum
    let mut sum_raw = 0.0f64;
    let mut sum_hp = 0.0f64;
    let mut crossings = 0usize;
    let mut prev_pos = *hp_prev_out >= 0.0;
    for b in chunk[..pairs * 2].as_chunks::<2>().0 {
        let x = i16::from_le_bytes([b[0], b[1]]) as f64;
        sum_raw += x * x;
        let y = HP_ALPHA * (*hp_prev_out + x - *hp_prev_in);
        *hp_prev_in = x;
        *hp_prev_out = y;
        sum_hp += y * y;
        let pos = y >= 0.0;
        if pos != prev_pos {
            crossings += 1;
            prev_pos = pos;
        }
    }
    let n = pairs as f64;
    ((sum_raw / n).sqrt(), (sum_hp / n).sqrt(), crossings as f64 / n)
}

/// Wrap raw 16kHz 16-bit mono PCM into a standard 44-byte RIFF/WAVE container.
pub(crate) fn encode_pcm_wav_16k_mono(pcm: &[u8]) -> Vec<u8> {
    let data_len = pcm.len() as u32;
    let riff_len = 36u32.saturating_add(data_len);
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&16000u32.to_le_bytes()); // sample rate
    out.extend_from_slice(&32000u32.to_le_bytes()); // byte rate (16000 * 1 * 2)
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

pub(crate) struct VadTracker {
    pub(crate) threshold: f64,
    pub(crate) noise_floor: f64,
    pub(crate) max_rms: f64,
    pub(crate) max_speech_rms: f64,
    pub(crate) saw_speech: bool,
    pub(crate) speech_chunks: usize,
    quiet_streak: usize,
    chunk_idx: usize,
    hp_prev_in: f64,
    hp_prev_out: f64,
    silence_limit: usize,
    wait_limit: usize,
}

impl VadTracker {
    pub(crate) fn new(silence_chunks: usize, wait_chunks: usize) -> Self {
        Self {
            threshold: 22.0,
            noise_floor: 6.0,
            max_rms: 0.0,
            max_speech_rms: 0.0,
            saw_speech: false,
            speech_chunks: 0,
            quiet_streak: 0,
            chunk_idx: 0,
            hp_prev_in: 0.0,
            hp_prev_out: 0.0,
            silence_limit: silence_chunks.max(4),
            wait_limit: wait_chunks.max(10),
        }
    }

    /// Observe one 100ms PCM chunk using speech-band high-pass energy + ZCR + running minimum noise floor.
    /// Returns `true` when VAD decides recording should stop.
    pub(crate) fn observe(&mut self, chunk: &[u8]) -> bool {
        self.chunk_idx += 1;
        let (raw_rms, speech_rms, zcr) =
            pcm_speech_metrics_i16le(chunk, &mut self.hp_prev_in, &mut self.hp_prev_out);
        let energy = speech_rms.max(raw_rms * 0.15);
        if raw_rms > self.max_rms {
            self.max_rms = raw_rms;
        }
        if energy > self.max_speech_rms {
            self.max_speech_rms = energy;
        }

        // Check speech against current noise-adapted threshold BEFORE folding non-speech ambient frames into noise_floor.
        self.threshold = (self.noise_floor * 2.1 + 10.0).clamp(18.0, 140.0);
        let looks_like_speech =
            (energy >= self.threshold && zcr >= 0.015) || energy >= (self.threshold * 2.5).max(48.0);
        if looks_like_speech {
            self.saw_speech = true;
            self.speech_chunks += 1;
            self.quiet_streak = 0;
            return false;
        }

        // Adapt ambient noise floor upward slowly on quiet frames, downward quickly on dips.
        if energy < self.noise_floor {
            self.noise_floor = self.noise_floor * 0.7 + energy * 0.3;
        } else if !self.saw_speech {
            let capped = energy.min(45.0);
            self.noise_floor = self.noise_floor * 0.8 + capped * 0.2;
        }

        if self.saw_speech {
            self.quiet_streak += 1;
            self.quiet_streak >= self.silence_limit
        } else {
            self.chunk_idx >= self.wait_limit
        }
    }
}

fn find_bin_on_path(name: &str) -> bool {
    Command::new("which")
        .arg(name)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Rank GGML Whisper models by transcription accuracy so higher-tier local checkpoints beat `base`.
pub(crate) fn whisper_model_rank(path: &Path) -> u32 {
    let n = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let tier = if n.contains("large-v3-turbo") || n.contains("turbo") {
        600
    } else if n.contains("large-v3") || n.contains("large-v2") || n.contains("large") {
        500
    } else if n.contains("medium") {
        400
    } else if n.contains("small") {
        300
    } else if n.contains("base") {
        200
    } else if n.contains("tiny") {
        100
    } else {
        150
    };
    let quant_bonus = if !n.contains("-q") {
        30
    } else if n.contains("q8") {
        20
    } else if n.contains("q5") {
        10
    } else {
        0
    };
    tier + quant_bonus
}

pub(crate) fn pick_best_whisper_model(cands: &[PathBuf]) -> Option<PathBuf> {
    cands
        .iter()
        .max_by_key(|p| (whisper_model_rank(p), p.file_name().map(|s| s.to_os_string())))
        .cloned()
}

pub(crate) fn find_whisper_model() -> Option<PathBuf> {
    for var in ["PROM_WHISPER_MODEL", "GIN_WHISPER_MODEL", "WHISPER_MODEL"] {
        if let Ok(raw) = std::env::var(var) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let p = if let Some(rest) = trimmed.strip_prefix("~/")
                    && let Ok(home) = std::env::var("HOME")
                {
                    PathBuf::from(home).join(rest)
                } else {
                    PathBuf::from(trimmed)
                };
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    let home = std::env::var("HOME").ok().map(PathBuf::from);
    let mut dirs = Vec::new();
    if let Some(h) = home {
        dirs.push(h.join(".cache/whisper"));
        dirs.push(h.join(".local/share/whisper"));
        dirs.push(h.join("whisper.cpp/models"));
    }
    let mut all = Vec::new();
    for dir in dirs {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.starts_with("ggml-") && n.ends_with(".bin"))
                {
                    all.push(p);
                }
            }
        }
    }
    pick_best_whisper_model(&all)
}

pub(crate) fn whisper_ld_library_path() -> Option<String> {
    let mut parts: Vec<String> = std::env::var("LD_LIBRARY_PATH")
        .ok()
        .map(|s| s.split(':').filter(|p| !p.is_empty()).map(str::to_string).collect())
        .unwrap_or_default();
    let mut extra = Vec::new();
    for var in ["PROM_WHISPER_LIB_DIR", "GIN_WHISPER_LIB_DIR"] {
        if let Ok(v) = std::env::var(var)
            && !v.trim().is_empty()
        {
            extra.push(PathBuf::from(v.trim()));
        }
    }
    extra.push(PathBuf::from("/usr/lib/ollama"));
    if let Ok(home) = std::env::var("HOME") {
        extra.push(PathBuf::from(home).join("whisper.cpp/build/bin"));
    }
    for dir in extra {
        if dir.is_dir() {
            let ds = dir.to_string_lossy().to_string();
            if !parts.contains(&ds) {
                parts.push(ds);
            }
        }
    }
    (!parts.is_empty()).then(|| parts.join(":"))
}

fn silence_chunks_setting() -> usize {
    let silence_ms = std::env::var("PROM_VOICE_SILENCE_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(650)
        .clamp(450, 8000);
    (silence_ms / 100) as usize
}

fn build_mic_capture_command() -> Result<(&'static str, Vec<String>, Option<AudioSourceInfo>)> {
    let active_src = resolve_active_voice_source();
    let mut rec_cmd: Option<(&'static str, Vec<String>)> = None;
    if find_bin_on_path("parecord") {
        let mut a = vec![
            "--raw".into(),
            "--rate=16000".into(),
            "--channels=1".into(),
            "--format=s16le".into(),
            "--latency-msec=40".into(),
        ];
        if let Some(ref src) = active_src {
            a.push(format!("--device={}", src.name));
        }
        rec_cmd = Some(("parecord", a));
    } else if find_bin_on_path("pw-record") {
        let mut a = vec![
            "--rate".into(),
            "16000".into(),
            "--channels".into(),
            "1".into(),
            "--format".into(),
            "s16".into(),
        ];
        if let Some(ref src) = active_src {
            a.push("--target".into());
            a.push(src.name.clone());
        }
        a.push("-".into());
        rec_cmd = Some(("pw-record", a));
    } else if find_bin_on_path("arecord") {
        rec_cmd = Some((
            "arecord",
            vec![
                "-q".into(),
                "-t".into(),
                "raw".into(),
                "-f".into(),
                "S16_LE".into(),
                "-r".into(),
                "16000".into(),
                "-c".into(),
                "1".into(),
                "-".into(),
            ],
        ));
    } else if find_bin_on_path("ffmpeg") {
        rec_cmd = Some((
            "ffmpeg",
            vec![
                "-loglevel".into(),
                "error".into(),
                "-f".into(),
                "alsa".into(),
                "-i".into(),
                "default".into(),
                "-ar".into(),
                "16000".into(),
                "-ac".into(),
                "1".into(),
                "-f".into(),
                "s16le".into(),
                "-".into(),
            ],
        ));
    }
    let Some((bin, args)) = rec_cmd else {
        bail!("no audio capture tool found (`parecord`, `pw-record`, `arecord`, or `ffmpeg`)");
    };
    Ok((bin, args, active_src))
}

fn capture_pcm_chunks_blocking(
    secs: u64,
    keep_all_for_probe: bool,
) -> Result<(String, Option<AudioSourceInfo>, Vec<u8>, VadTracker)> {
    use std::collections::VecDeque;
    use std::io::Read;
    use std::process::Stdio;
    let max_secs = secs.clamp(2, 30);
    let silence_chunks = silence_chunks_setting();
    let wait_chunks = ((max_secs.min(8)) * 10) as usize;
    let max_chunks = (max_secs * 10) as usize;

    let (bin, args, active_src) = build_mic_capture_command()?;

    let mut child = Command::new(bin)
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow::anyhow!("{bin} stdout missing"))?;
    let mut stderr = child.stderr.take();

    let (chunk_tx, chunk_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(32);
    let reader_handle = std::thread::spawn(move || {
        let mut buf = [0u8; 3200];
        loop {
            let mut filled = 0usize;
            while filled < buf.len() {
                match stdout.read(&mut buf[filled..]) {
                    Ok(0) => break,
                    Ok(n) => filled += n,
                    Err(_) => break,
                }
            }
            if filled == 0 || chunk_tx.send(buf[..filled].to_vec()).is_err() {
                break;
            }
        }
    });

    let mut pcm = Vec::with_capacity(max_chunks * 3200);
    let mut pre_roll: VecDeque<Vec<u8>> = VecDeque::with_capacity(4);
    let mut captured_any = 0usize;
    let mut vad = VadTracker::new(silence_chunks, wait_chunks);
    // Allow up to 3.5s for USB studio mics (e.g. Elgato Wave:3) to cold-wake from SUSPENDED.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(max_secs + 4);
    let mut stalled = false;

    for _ in 0..max_chunks {
        let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
            break;
        };
        let step_wait = if captured_any == 0 {
            rem.min(std::time::Duration::from_millis(3500))
        } else {
            rem
        };
        let chunk = match chunk_rx.recv_timeout(step_wait) {
            Ok(c) => c,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if captured_any == 0 {
                    stalled = true;
                }
                break;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        };
        captured_any += chunk.len();
        let slice = &chunk[..];
        let prev_saw = vad.saw_speech;
        let stop = vad.observe(slice);
        if keep_all_for_probe {
            pcm.extend_from_slice(slice);
        } else if vad.saw_speech {
            if !prev_saw {
                while let Some(pre) = pre_roll.pop_front() {
                    pcm.extend_from_slice(&pre);
                }
            }
            pcm.extend_from_slice(slice);
        } else {
            if pre_roll.len() == 4 {
                pre_roll.pop_front();
            }
            pre_roll.push_back(slice.to_vec());
        }
        if !keep_all_for_probe && stop {
            break;
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    drop(chunk_rx);
    let _ = reader_handle.join();
    if stalled || captured_any < 3200 {
        let mut err_s = String::new();
        if let Some(ref mut se) = stderr {
            let _ = se.read_to_string(&mut err_s);
        }
        let dev = active_src.as_ref().map(|s| s.name.as_str()).unwrap_or("default");
        if stalled {
            bail!(
                "no audio stream within 3.5s from `{bin}` (device `{dev}` stalled — PipeWire/USB `set_hw_params` timeout; check USB port/hub or switch mic with `prom voice mic`)"
            );
        }
        bail!(
            "no audio captured via `{bin}` (device `{dev}`: {})",
            if err_s.trim().is_empty() {
                "check microphone / PipeWire daemon (/voice mic)".to_string()
            } else {
                err_s.trim().to_string()
            }
        );
    }
    Ok((bin.to_string(), active_src, pcm, vad))
}

/// Studio-condition 16kHz 16-bit LE mono PCM before Whisper:
/// 1) 1-pole ~85 Hz high-pass filter removes DC offset & desk/fan rumble without thinning vocal fundamentals,
/// 2) peak auto-gain normalization brings quiet mics to ~-2.8 dBFS (`<= 10x` gain cap, soft limiter ceiling),
/// 3) prepends 150 ms + appends 300 ms clean silence padding so Whisper never swallows edges.
pub(crate) fn condition_speech_pcm_i16le(pcm: &[u8]) -> Vec<u8> {
    let pairs = pcm.len() / 2;
    if pairs == 0 {
        return Vec::new();
    }
    const HP_85HZ_ALPHA: f64 = 0.967;
    let mut hp = Vec::with_capacity(pairs);
    let mut prev_in = 0.0f64;
    let mut prev_out = 0.0f64;
    let mut peak = 0.0f64;
    for b in pcm[..pairs * 2].as_chunks::<2>().0 {
        let x = i16::from_le_bytes([b[0], b[1]]) as f64;
        let y = HP_85HZ_ALPHA * (prev_out + x - prev_in);
        prev_in = x;
        prev_out = y;
        let ay = y.abs();
        if ay > peak {
            peak = ay;
        }
        hp.push(y);
    }

    let gain = if peak >= 25.0 {
        (23_500.0 / peak).clamp(1.0, 10.0)
    } else {
        1.0
    };
    const LEAD_PAD_SAMPLES: usize = 2400; // 150 ms @ 16 kHz
    const TRAIL_PAD_SAMPLES: usize = 4800; // 300 ms @ 16 kHz
    let mut out = Vec::with_capacity((LEAD_PAD_SAMPLES + pairs + TRAIL_PAD_SAMPLES) * 2);
    out.resize(LEAD_PAD_SAMPLES * 2, 0u8);
    for y in hp {
        let scaled = y * gain;
        // Soft-knee limiter above 28000 prevents hard clipping distortion on plosives
        let limited = if scaled.abs() > 28_000.0 {
            let sign = scaled.signum();
            let excess = (scaled.abs() - 28_000.0) / 4_760.0;
            sign * (28_000.0 + 4_760.0 * excess.tanh())
        } else {
            scaled
        };
        let q = limited.round().clamp(-32767.0, 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out.resize(out.len() + TRAIL_PAD_SAMPLES * 2, 0u8);
    out
}

fn record_raw_pcm_vad_blocking(secs: u64, wav_out: &Path) -> Result<()> {
    let (_bin, active_src, pcm, vad) = capture_pcm_chunks_blocking(secs, false)?;
    if !vad.saw_speech {
        let dev = active_src
            .as_ref()
            .map(|s| format!("{} ({})", s.description, s.name))
            .unwrap_or_else(|| "default".into());
        bail!(
            "no speech detected on `{dev}` (peak_speech={:.0} < thr={:.0}; run `/voice mic` or `/voice mic test`)",
            vad.max_speech_rms,
            vad.threshold
        );
    }
    let conditioned = condition_speech_pcm_i16le(&pcm);
    std::fs::write(wav_out, encode_pcm_wav_16k_mono(&conditioned))?;
    Ok(())
}

/// Probe the selected/auto-detected microphone for `secs` and report noise floor, peak speech RMS & SNR dB.
pub async fn probe_audio_source(secs: u64) -> Result<String> {
    let dur = secs.clamp(2, 6);
    tokio::task::spawn_blocking(move || {
        let (bin, active_src, _pcm, vad) = capture_pcm_chunks_blocking(dur, true)?;
        let dev = active_src
            .as_ref()
            .map(|s| format!("{} ({})", s.description, s.name))
            .unwrap_or_else(|| "system default".into());
        let nf = vad.noise_floor.max(1.0);
        let snr_db = 20.0 * ((vad.max_speech_rms.max(1.0)) / nf).log10();
        let verdict = if vad.saw_speech {
            "OK (speech triggered cleanly)"
        } else if vad.max_rms < 5.0 {
            "VERY QUIET / MUTED (check wrong device via `/voice mic` or unmute in OS)"
        } else {
            "LOW LEVEL (speak closer or switch mic via `/voice mic <idx>`)"
        };
        Ok(format!(
            "Mic test `{dev}` via `{bin}` ({dur}s): noise_floor={:.1} peak_raw={:.1} peak_speech={:.1} thr={:.1} snr={:.1}dB -> {verdict}",
            vad.noise_floor, vad.max_rms, vad.max_speech_rms, vad.threshold, snr_db
        ))
    })
    .await?
}

fn strip_bracketed_stt_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut round_depth = 0usize;
    let mut sq_depth = 0usize;
    for ch in s.chars() {
        match ch {
            '[' => sq_depth += 1,
            ']' if sq_depth > 0 => sq_depth -= 1,
            '(' => round_depth += 1,
            ')' if round_depth > 0 => round_depth -= 1,
            '♪' => {}
            c if sq_depth == 0
                && round_depth == 0
                && (c == ' ' || (!c.is_control() && c != '\u{FFFD}')) => {
                out.push(c);
            }
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(crate) fn clean_whisper_transcript(raw: &str) -> String {
    raw.lines()
        .map(str::trim)
        .filter(|l| {
            let u = l.to_ascii_uppercase();
            !l.is_empty()
                && !matches!(
                    u.as_str(),
                    "[BLANK_AUDIO]"
                        | "(BLANK AUDIO)"
                        | "[SILENCE]"
                        | "(SILENCE)"
                        | "[MUSIC]"
                        | "(MUSIC)"
                        | "[NOISE]"
                        | "[APPLAUSE]"
                        | "[LAUGHTER]"
                        | "(UPBEAT MUSIC)"
                )
        })
        .map(strip_bracketed_stt_tags)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn whisper_initial_prompt() -> String {
    load_voice_pref("voice_prompt", &["PROM_WHISPER_PROMPT", "GIN_WHISPER_PROMPT"]).unwrap_or_else(
        || {
            let apps = prom_cua::detect_installed_apps();
            let app_names: Vec<String> = apps
                .desktop_apps
                .iter()
                .take(14)
                .map(|a| a.name.clone())
                .collect();
            let extra = if app_names.is_empty() {
                String::new()
            } else {
                format!(" Installed apps: {}.", app_names.join(", "))
            };
            let pw_hint = apps
                .password_manager
                .as_deref()
                .map(|p| format!(" Password manager: {p}."))
                .unwrap_or_default();
            format!(
                "Prometheus, Argus, Hyprland, Rust, Vulkan, shader, viewport, cargo, model, web browser, browser, password manager, Chrome, Chromium, Firefox, KeePassXC, kitty, terminal, focus, launch, workspace, window, fullscreen, full screen, pause video, unpause, play video, mute, unmute, volume, pick a video, switch tab, new tab, close tab, scroll down, go back, Allow, Allow this time, Allow while visiting the site, Never allow, Deny, Block, Location, Search, Settings, Show password, eye icon.{pw_hint}{extra}"
            )
        },
    )
}

fn is_whisper_cli_healthy(ld_path: Option<&str>) -> bool {
    if !find_bin_on_path("whisper-cli") {
        return false;
    }
    let mut cmd = Command::new("whisper-cli");
    cmd.arg("--help");
    if let Some(ld) = ld_path {
        cmd.env("LD_LIBRARY_PATH", ld);
    }
    cmd.output().map(|o| o.status.success()).unwrap_or(false)
}

fn candidate_whisper_pythons() -> Vec<PathBuf> {
    let mut py_bins = vec![PathBuf::from("python3")];
    if let Ok(home) = std::env::var("HOME") {
        let h = PathBuf::from(home);
        py_bins.insert(0, h.join(".gintools/.venv/bin/python3"));
        py_bins.insert(1, h.join(".local/share/prometheus/.venv/bin/python3"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        py_bins.insert(0, cwd.join(".venv/bin/python3"));
    }
    py_bins
        .into_iter()
        .filter(|p| !p.to_string_lossy().contains('/') || p.is_file())
        .collect()
}

/// Persistent warm `pywhispercpp` worker holding the Whisper model hot in RAM across daemon turns.
pub struct WarmWhisperWorker {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: std::io::BufReader<std::process::ChildStdout>,
}

impl WarmWhisperWorker {
    pub fn spawn(model: &Path) -> Option<Self> {
        use std::io::{BufRead, BufReader};
        use std::process::Stdio;
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(4)
            .to_string();
        let allow_nl = std::env::var("PROM_WHISPER_ALLOW_NON_LATIN")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        let script = r#"import json, sys, importlib.util
if importlib.util.find_spec("pywhispercpp") is None:
    sys.exit(2)
mdl_p, thr_s, allow_nl_s = sys.argv[1:4]
from pywhispercpp.model import Model
m = Model(
    mdl_p,
    params_sampling_strategy=1,
    print_realtime=False,
    print_progress=False,
    suppress_blank=True,
    suppress_nst=True,
    no_context=True,
    no_speech_thold=0.45,
    logprob_thold=-0.75,
    entropy_thold=2.0,
    temperature_inc=0.0,
    n_threads=max(2, int(thr_s)),
)
def mostly_non_latin(txt):
    letters = [c for c in txt if c.isalpha()]
    return bool(letters) and sum(1 for c in letters if ord(c) > 0x024F) / len(letters) > 0.5
print("READY", flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        lang_s = req.get("lang") or "auto"
        lang = None if lang_s in ("", "auto") else lang_s
        prompt_s = req.get("prompt") or ""
        kw = {"initial_prompt": prompt_s} if prompt_s else {}
        if lang:
            kw["language"] = lang
        segs = [
            s for s in m.transcribe(req["wav"], extract_probability=True, **kw)
            if (s.probability != s.probability or s.probability >= 0.40)
        ]
        txt = " ".join((getattr(s, "text", "") or "").strip() for s in segs)
        if lang is None and allow_nl_s != "1" and mostly_non_latin(txt):
            kw["language"] = "en"
            segs = [
                s for s in m.transcribe(req["wav"], extract_probability=True, **kw)
                if (s.probability != s.probability or s.probability >= 0.40)
            ]
            txt = " ".join((getattr(s, "text", "") or "").strip() for s in segs)
        print(json.dumps({"ok": True, "text": txt}), flush=True)
    except Exception as exc:
        print(json.dumps({"ok": False, "err": str(exc)}), flush=True)"#;

        for py in candidate_whisper_pythons() {
            let Ok(mut child) = Command::new(&py)
                .args([
                    "-u",
                    "-c",
                    script,
                    &model.display().to_string(),
                    &n_threads,
                    if allow_nl { "1" } else { "0" },
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
            else {
                continue;
            };
            let Some(stdin) = child.stdin.take() else {
                let _ = child.kill();
                let _ = child.wait();
                continue;
            };
            let Some(stdout_raw) = child.stdout.take() else {
                let _ = child.kill();
                let _ = child.wait();
                continue;
            };
            let mut stdout = BufReader::new(stdout_raw);
            let mut first = String::new();
            if stdout.read_line(&mut first).is_ok() && first.trim() == "READY" {
                return Some(Self {
                    child,
                    stdin,
                    stdout,
                });
            }
            let _ = child.kill();
            let _ = child.wait();
        }
        None
    }

    pub fn transcribe(&mut self, wav: &Path, lang: &str, prompt: &str) -> Option<String> {
        use std::io::{BufRead, Write};
        let req = serde_json::json!({
            "wav": wav.display().to_string(),
            "lang": lang,
            "prompt": prompt,
        });
        if writeln!(self.stdin, "{req}").is_err() || self.stdin.flush().is_err() {
            return None;
        }
        let mut line = String::new();
        if self.stdout.read_line(&mut line).ok()? == 0 {
            return None;
        }
        let v: serde_json::Value = serde_json::from_str(&line).ok()?;
        if !v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false) {
            return None;
        }
        let cleaned = clean_whisper_transcript(v.get("text").and_then(|x| x.as_str()).unwrap_or(""));
        (!cleaned.is_empty()).then_some(cleaned)
    }
}

impl Drop for WarmWhisperWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

async fn transcribe_with_python_whisper(model: &Path, wav: &Path, lang: &str, prompt: &str) -> Option<String> {
    let py_bins = candidate_whisper_pythons();
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(4)
        .to_string();
    let allow_nl = std::env::var("PROM_WHISPER_ALLOW_NON_LATIN")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);
    let script = r#"import sys, importlib.util
wav_p, mdl_p, lang_s, prompt_s, thr_s, allow_nl_s = sys.argv[1:7]
lang = None if lang_s in ("", "auto") else lang_s
n_threads = max(2, int(thr_s))
def mostly_non_latin(txt):
    letters = [c for c in txt if c.isalpha()]
    return bool(letters) and sum(1 for c in letters if ord(c) > 0x024F) / len(letters) > 0.5
if importlib.util.find_spec("pywhispercpp") is not None:
    from pywhispercpp.model import Model
    m = Model(
        mdl_p,
        params_sampling_strategy=1,
        print_realtime=False,
        print_progress=False,
        suppress_blank=True,
        suppress_nst=True,
        no_context=True,
        n_threads=n_threads,
    )
    kw = {"initial_prompt": prompt_s} if prompt_s else {}
    if lang:
        kw["language"] = lang
    txt = " ".join((getattr(s, "text", "") or "").strip() for s in m.transcribe(wav_p, **kw))
    if lang is None and allow_nl_s != "1" and mostly_non_latin(txt):
        kw["language"] = "en"
        txt = " ".join((getattr(s, "text", "") or "").strip() for s in m.transcribe(wav_p, **kw))
    print(txt)
    sys.exit(0)
if importlib.util.find_spec("faster_whisper") is not None:
    from faster_whisper import WhisperModel
    m = WhisperModel("small" if "small" in mdl_p else "base", device="cpu", compute_type="int8")
    segs, _ = m.transcribe(wav_p, language=lang, initial_prompt=(prompt_s or None), beam_size=5, vad_filter=False)
    print(" ".join((getattr(s, "text", "") or "").strip() for s in segs))
    sys.exit(0)
sys.exit(2)"#;
    for py in py_bins {
        if py.to_string_lossy().contains('/') && !py.is_file() {
            continue;
        }
        let Ok(out) = tokio::process::Command::new(&py)
            .args([
                "-c",
                script,
                &wav.display().to_string(),
                &model.display().to_string(),
                lang,
                prompt,
                &n_threads,
                if allow_nl { "1" } else { "0" },
            ])
            .output()
            .await
        else {
            continue;
        };
        if out.status.success() {
            let txt = clean_whisper_transcript(&String::from_utf8_lossy(&out.stdout));
            return Some(txt);
        }
    }
    None
}

async fn transcribe_via_cloud_stt(wav: &Path, lang: &str, prompt: &str) -> Option<String> {
    let key = prom_core::resolve_remote_api_key()?;
    let base = prom_core::resolve_remote_base_url();
    let v1 = if base.ends_with("/v1") {
        base
    } else {
        format!("{base}/v1")
    };
    let url = format!("{v1}/audio/transcriptions");
    let file_arg = format!("file=@{}", wav.display());
    let mut cmd = tokio::process::Command::new("curl");
    cmd.args([
        "-sS",
        "-H",
        &format!("Authorization: Bearer {key}"),
        "-F",
        &file_arg,
        "-F",
        "model=whisper-large-v3",
    ]);
    if !lang.is_empty() && lang != "auto" {
        cmd.args(["-F", &format!("language={lang}")]);
    }
    if !prompt.is_empty() {
        cmd.args(["-F", &format!("prompt={prompt}")]);
    }
    cmd.arg(&url);
    let out = cmd.output().await.ok()?;
    if out.status.success()
        && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&out.stdout)
        && let Some(txt) = val.get("text").and_then(|v| v.as_str())
    {
        let cleaned = clean_whisper_transcript(txt);
        if !cleaned.is_empty() {
            return Some(cleaned);
        }
    }
    None
}

async fn transcribe_via_local_whisper(model: Option<&Path>, wav: &Path, lang: &str, prompt: &str) -> (Option<String>, String) {
    let Some(mpath) = model else {
        return (None, String::new());
    };
    let mut cli_err = String::new();
    let working_ld = [None, whisper_ld_library_path().as_deref().map(str::to_string)]
        .into_iter()
        .find(|ld| is_whisper_cli_healthy(ld.as_deref()));

    if let Some(ld_opt) = working_ld {
        let mut cmd = tokio::process::Command::new("whisper-cli");
        let thr = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(4)
            .to_string();
        cmd.args([
            "-m",
            &mpath.display().to_string(),
            "-f",
            &wav.display().to_string(),
            "-t",
            &thr,
            "-bs",
            "5",
            "-bo",
            "5",
            "-sns",
            "--no-timestamps",
            "--no-prints",
            "-l",
            if lang.is_empty() { "auto" } else { lang },
        ]);
        if !prompt.is_empty() {
            cmd.args(["--prompt", prompt, "--carry-initial-prompt"]);
        }
        if let Some(ref ld) = ld_opt {
            cmd.env("LD_LIBRARY_PATH", ld);
        }
        if let Ok(out) = cmd.output().await {
            if out.status.success() {
                let txt = clean_whisper_transcript(&String::from_utf8_lossy(&out.stdout));
                if !txt.is_empty() {
                    return (Some(txt), cli_err);
                }
            } else {
                cli_err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            }
        }
    }

    if let Some(txt) = transcribe_with_python_whisper(mpath, wav, lang, prompt).await
        && !txt.is_empty()
    {
        return (Some(txt), cli_err);
    }
    (None, cli_err)
}

pub fn voice_status_summary() -> String {
    let mic = resolve_active_voice_source()
        .map(|s| format!("{} ({})", s.description, s.name))
        .unwrap_or_else(|| "auto/default".into());
    let model = find_whisper_model()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "none (install via `/voice setup turbo`)".into());
    format!(
        "VOICE CONFIG\n  Mic:    {mic}\n  Model:  {model}\n  Lang:   {}\n  Engine: {}\n  WAV:    /tmp/prom_voice_in.wav",
        load_voice_lang(),
        load_voice_engine()
    )
}

/// Download a higher-accuracy Whisper GGML model (`turbo`, `medium`, `small`, `base`) into `~/.cache/whisper`.
pub async fn setup_whisper_model(tier: &str) -> Result<String> {
    let fname = match tier.trim().to_ascii_lowercase().as_str() {
        "" | "turbo" | "large" | "large-v3-turbo" => "ggml-large-v3-turbo-q5_0.bin",
        "medium" => "ggml-medium-q5_0.bin",
        "small" => "ggml-small-q5_1.bin",
        "base" => "ggml-base.bin",
        other => bail!("unknown Whisper model tier `{other}` (use `turbo`, `medium`, `small`, or `base`)"),
    };
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    let cache_dir = PathBuf::from(home).join(".cache/whisper");
    std::fs::create_dir_all(&cache_dir)?;
    let target = cache_dir.join(fname);
    if target.is_file() {
        return Ok(format!("Whisper model already installed -> {}", target.display()));
    }
    let part = cache_dir.join(format!("{fname}.part"));
    let url = format!("https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{fname}");
    let out = tokio::process::Command::new("curl")
        .args(["-fL", "--retry", "2", "-o", &part.display().to_string(), &url])
        .output()
        .await?;
    if !out.status.success() {
        let _ = std::fs::remove_file(&part);
        bail!(
            "download failed for `{fname}`: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    std::fs::rename(&part, &target)?;
    Ok(format!("Installed high-accuracy Whisper model -> {}", target.display()))
}

/// Transcribe an already-captured WAV file using optional warm Whisper worker, local STT, or Cloud STT.
async fn transcribe_wav_file(
    wav: &Path,
    mut worker: Option<&mut WarmWhisperWorker>,
) -> Result<String> {
    let model = find_whisper_model();
    let lang = load_voice_lang();
    let engine = load_voice_engine();
    let prompt = whisper_initial_prompt();

    if engine == "cloud" {
        if let Some(txt) = transcribe_via_cloud_stt(wav, &lang, &prompt).await {
            return Ok(txt);
        }
        if let Some(w) = worker.as_deref_mut()
            && let Some(txt) = w.transcribe(wav, &lang, &prompt)
        {
            return Ok(txt);
        }
        let (local_res, _) = transcribe_via_local_whisper(model.as_deref(), wav, &lang, &prompt).await;
        if let Some(txt) = local_res {
            return Ok(txt);
        }
        bail!("cloud and local STT both returned empty transcript");
    }

    if let Some(w) = worker
        && let Some(txt) = w.transcribe(wav, &lang, &prompt)
    {
        return Ok(txt);
    }

    let (local_res, cli_err) = transcribe_via_local_whisper(model.as_deref(), wav, &lang, &prompt).await;
    if let Some(txt) = local_res {
        return Ok(txt);
    }

    if engine != "local"
        && let Some(txt) = transcribe_via_cloud_stt(wav, &lang, &prompt).await
    {
        return Ok(txt);
    }

    if !cli_err.is_empty() && model.is_none() {
        bail!("no whisper ggml model found and whisper-cli failed: {cli_err}");
    }
    bail!("voice transcription returned empty transcript (try `/voice mic test`, `/voice lang en`, or `/voice setup turbo`)")
}

/// Detect common Whisper silence/noise hallucinations and degenerate repeated-phrase loops.
pub fn is_whisper_hallucination(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    let alnum: String = trimmed
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect();
    let compact = alnum.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_lowercase();
    if compact.len() < 2 {
        return true;
    }
    let mut squeezy = String::with_capacity(compact.len());
    for ch in compact.chars() {
        if !squeezy.ends_with(ch) {
            squeezy.push(ch);
        }
    }
    if matches!(
        squeezy.as_str(),
        "hm" | "m" | "um" | "uh" | "ah" | "eh" | "oh" | "er"
    ) {
        return true;
    }
    if compact.contains("next video")
        || compact.contains("like and subscribe")
        || compact.contains("thanks for watching")
        || compact.contains("thank you for watching")
        || compact.contains("see you in the next")
        || compact.contains("see you next time")
    {
        return true;
    }
    if matches!(
        compact.as_str(),
        "thank you"
            | "thanks"
            | "thanks a lot"
            | "thanks for watching"
            | "thanks for listening"
            | "thank you for watching"
            | "can you"
            | "could you"
            | "would you"
            | "not really"
            | "i'm sorry"
            | "im sorry"
            | "sorry"
            | "i don't know"
            | "i dont know"
            | "hello everyone"
            | "hi everyone"
            | "good morning"
            | "good afternoon"
            | "good evening"
            | "good night"
            | "you're welcome"
            | "see you next time"
            | "god bless you"
            | "i love you"
            | "all right"
            | "alright"
            | "okay"
            | "yeah"
            | "you"
            | "bye"
            | "bye bye"
            | "goodbye"
            | "mmm"
            | "hmm"
            | "uh"
            | "um"
            | "ah"
            | "oh"
            | "silence"
            | "music"
            | "applause"
            | "subtitles by the amara org community"
    ) {
        return true;
    }
    let sentences: Vec<String> = trimmed
        .split(['.', '!', '?'])
        .map(|s| {
            s.chars()
                .filter(|c| c.is_alphanumeric() || c.is_whitespace())
                .collect::<String>()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase()
        })
        .filter(|s| !s.is_empty())
        .collect();
    if sentences.len() >= 3 {
        let first = &sentences[0];
        if sentences.iter().all(|s| s == first) {
            return true;
        }
    }
    let words: Vec<&str> = compact.split_whitespace().collect();
    if words.len() >= 2
        && words.iter().all(|w| *w == words[0])
        && !matches!(words[0], "no" | "stop" | "wait")
    {
        return true;
    }
    if words.len() >= 6 {
        let uniq: std::collections::HashSet<&str> = words.iter().copied().collect();
        if uniq.len() * 2 <= words.len() {
            return true;
        }
        let mut bigrams = std::collections::HashSet::new();
        if words.windows(2).any(|w| !bigrams.insert((w[0], w[1]))) {
            return true;
        }
    }
    false
}

/// Event emitted by the continuous duplex microphone listener whenever a speech utterance is decoded.
#[derive(Debug, Clone)]
pub struct ContinuousVoiceEvent {
    pub text: String,
}

/// Return `true` when `heard` is likely speaker loopback from `active_tts` rather than a new user barge-in.
pub fn is_tts_echo(heard: &str, active_tts: &str) -> bool {
    let tts_trim = active_tts.trim();
    if tts_trim.is_empty() {
        return false;
    }
    let norm = |s: &str| -> Vec<String> {
        s.to_ascii_lowercase()
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| w.len() >= 2)
            .map(str::to_string)
            .collect()
    };
    let h_words = norm(heard);
    if h_words.is_empty() {
        return true;
    }
    if matches!(
        h_words[0].as_str(),
        "stop" | "wait" | "cancel" | "abort" | "quiet" | "shut" | "no" | "wrong" | "pause"
    ) {
        return false;
    }
    let tts_set: std::collections::HashSet<String> = norm(tts_trim).into_iter().collect();
    if tts_set.is_empty() {
        return false;
    }
    let overlap = h_words.iter().filter(|w| tts_set.contains(*w)).count();
    overlap * 5 >= h_words.len() * 3
}

/// Spawn a persistent continuous mic capture + VAD + Whisper listener so Argus can listen
/// uninterruptedly while executing tools or speaking, enabling instant voice barge-in and queueing.
pub fn start_continuous_voice_listener(
    max_utt_secs: u64,
    mut worker: Option<WarmWhisperWorker>,
) -> (
    std::sync::Arc<std::sync::atomic::AtomicBool>,
    tokio::sync::mpsc::UnboundedReceiver<ContinuousVoiceEvent>,
) {
    use std::collections::VecDeque;
    use std::io::Read;
    use std::process::Stdio;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop_flag);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();

    std::thread::Builder::new()
        .name("argus-voice-stream".into())
        .spawn(move || {
            let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                return;
            };
            let max_secs = max_utt_secs.clamp(3, 25);
            let silence_chunks = silence_chunks_setting();
            let wait_chunks = ((max_secs.min(5)) * 10) as usize;
            let max_chunks = (max_secs * 10) as usize;
            let wav = std::env::temp_dir().join(format!("prom_voice_stream_{}.wav", std::process::id()));

            while !stop_bg.load(Ordering::Relaxed) {
                let Ok((_bin, args, _src)) = build_mic_capture_command() else {
                    std::thread::sleep(std::time::Duration::from_millis(600));
                    continue;
                };
                let bin = _bin;
                let Ok(mut child) = Command::new(bin)
                    .args(&args)
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .spawn()
                else {
                    std::thread::sleep(std::time::Duration::from_millis(400));
                    continue;
                };
                let Some(mut stdout) = child.stdout.take() else {
                    let _ = child.kill();
                    let _ = child.wait();
                    std::thread::sleep(std::time::Duration::from_millis(300));
                    continue;
                };

                let (chunk_tx, chunk_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(64);
                let reader_stop = Arc::clone(&stop_bg);
                let reader_h = std::thread::spawn(move || {
                    let mut buf = [0u8; 3200];
                    while !reader_stop.load(Ordering::Relaxed) {
                        let mut filled = 0usize;
                        while filled < buf.len() {
                            match stdout.read(&mut buf[filled..]) {
                                Ok(0) => break,
                                Ok(n) => filled += n,
                                Err(_) => break,
                            }
                        }
                        if filled == 0 || chunk_tx.send(buf[..filled].to_vec()).is_err() {
                            break;
                        }
                    }
                });

                let mut pcm = Vec::with_capacity(max_chunks * 3200);
                let mut pre_roll: VecDeque<Vec<u8>> = VecDeque::with_capacity(4);
                let mut vad = VadTracker::new(silence_chunks, wait_chunks);
                let mut zero_waits = 0u32;

                while !stop_bg.load(Ordering::Relaxed) {
                    let chunk = match chunk_rx.recv_timeout(std::time::Duration::from_millis(160)) {
                        Ok(c) => {
                            zero_waits = 0;
                            c
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                            if !vad.saw_speech && vad.chunk_idx == 0 {
                                zero_waits += 1;
                                if zero_waits >= 25 {
                                    break;
                                }
                                continue;
                            }
                            if !vad.saw_speech {
                                continue;
                            }
                            // Treat brief stream stall mid-speech gracefully
                            if vad.speech_chunks >= 4 {
                                Vec::new()
                            } else {
                                break;
                            }
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    };

                    if chunk.is_empty() {
                        // Force utterance flush after stall timeout
                    } else {
                        let prev_saw = vad.saw_speech;
                        let done = vad.observe(&chunk);
                        if vad.saw_speech {
                            if !prev_saw {
                                while let Some(pre) = pre_roll.pop_front() {
                                    pcm.extend_from_slice(&pre);
                                }
                            }
                            pcm.extend_from_slice(&chunk);
                        } else {
                            if pre_roll.len() == 4 {
                                pre_roll.pop_front();
                            }
                            pre_roll.push_back(chunk);
                        }
                        if !done && pcm.len() < max_chunks * 3200 {
                            continue;
                        }
                    }

                    let prev_noise = vad.noise_floor;
                    let spoke_enough = vad.saw_speech && vad.speech_chunks >= 4;
                    let speaking_now = prom_core::is_speaking_now();
                    let min_rms = if speaking_now { 105.0 } else { 40.0 };
                    let pass_energy = spoke_enough && vad.max_speech_rms >= min_rms;

                    let conditioned = if pass_energy && !pcm.is_empty() {
                        Some(condition_speech_pcm_i16le(&pcm))
                    } else {
                        None
                    };
                    pcm.clear();
                    vad = VadTracker::new(silence_chunks, wait_chunks);
                    vad.noise_floor = prev_noise;

                    if let Some(cond) = conditioned {
                        let _ = std::fs::remove_file(&wav);
                        if std::fs::write(&wav, encode_pcm_wav_16k_mono(&cond)).is_ok()
                            && let Ok(txt) = rt.block_on(transcribe_wav_file(&wav, worker.as_mut()))
                            && !is_whisper_hallucination(&txt)
                            && !is_tts_echo(&txt, &prom_core::active_tts_text())
                            && tx.send(ContinuousVoiceEvent { text: txt }).is_err()
                        {
                            stop_bg.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                }

                let _ = child.kill();
                let _ = child.wait();
                drop(chunk_rx);
                let _ = reader_h.join();
                let _ = std::fs::remove_file(&wav);
                if !stop_bg.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(250));
                }
            }
        })
        .expect("spawn argus continuous voice listener");

    (stop_flag, rx)
}

/// Record mic audio with studio PCM conditioning + speech-band pre-roll VAD
/// and transcribe via beam-searched local Whisper or Cloud `whisper-large-v3`.
pub async fn record_and_transcribe_voice(secs: u64) -> Result<String> {
    let wav = PathBuf::from("/tmp/prom_voice_in.wav");
    let _ = std::fs::remove_file(&wav);
    let wav_rec = wav.clone();
    tokio::task::spawn_blocking(move || record_raw_pcm_vad_blocking(secs, &wav_rec)).await??;
    if !wav.is_file() {
        bail!("voice capture produced no audio file");
    }
    transcribe_wav_file(&wav, None).await
}

/// Execute `/3d <subcmd>` natively in Rust (`prom-3d` / `prom-render`) or bridge Python Studio.
pub fn run_3d_cmd(rest: &str, cwd: &Path) -> Result<(String, Option<String>)> {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    let sub = parts.first().copied().unwrap_or("help");
    match sub {
        "world" => {
            let mut biome = "island";
            let mut out = "/tmp/prom_world.glb";
            let mut seed: u64 = 42;
            let mut size_m: f32 = 64.0;
            let mut res: usize = 96;
            let mut i = 1usize;
            while i < parts.len() {
                match parts[i] {
                    "--out" | "-o" if i + 1 < parts.len() => { out = parts[i + 1]; i += 2; }
                    "--seed" if i + 1 < parts.len() => { seed = parts[i + 1].parse().unwrap_or(seed); i += 2; }
                    "--size" if i + 1 < parts.len() => { size_m = parts[i + 1].parse().unwrap_or(size_m); i += 2; }
                    "--res" if i + 1 < parts.len() => { res = parts[i + 1].parse().unwrap_or(res); i += 2; }
                    "--trees" | "--rocks" | "--houses" if i + 1 < parts.len() => { i += 2; }
                    tok if !tok.starts_with('-') && i == 1 => { biome = tok; i += 1; }
                    tok if !tok.starts_with('-') => { out = tok; i += 1; }
                    _ => { i += 1; }
                }
            }
            let meta = generate_world_glb(&PathBuf::from(out), biome, seed, size_m, res, 512, 0.14)?;
            Ok((format!("Generated {biome} world -> {out}\n{}", serde_json::to_string_pretty(&meta)?), Some(out.into())))
        }
        "audit" => {
            let target = parts.get(1).copied().unwrap_or("/tmp/prom_world.glb");
            let rep = audit_world_glb(&PathBuf::from(target))?;
            Ok((serde_json::to_string_pretty(&rep)?, None))
        }
        "compose" => {
            let w = parts.get(1).copied().unwrap_or("/tmp/prom_world.glb");
            let a = parts.get(2).copied().ok_or_else(|| anyhow::anyhow!("usage: /3d compose <world.glb> <actor.glb> [out.glb]"))?;
            let out = parts.get(3).copied().unwrap_or("/tmp/prom_scene.glb");
            let meta = compose_scene_glb(
                &PathBuf::from(w),
                &[ActorPlacement { name: "Actor_0".into(), glb: PathBuf::from(a), x: 0.0, z: 0.0, yaw_deg: 0.0, scale: 1.0 }],
                &PathBuf::from(out),
            )?;
            Ok((serde_json::to_string_pretty(&meta)?, Some(out.into())))
        }
        "inspect" => {
            let glb = parts.get(1).copied().unwrap_or("/tmp/prom_world.glb");
            let out = parts.get(2).copied().unwrap_or("/tmp/prom_inspect.png");
            let doc = parse_glb(&PathBuf::from(glb))?;
            let mut r = HeadlessRenderer::new()?;
            let res = r.render_world_4panel_png(&doc, &RenderOptions { width: 640, height: 440, ..Default::default() }, &PathBuf::from(out))?;
            Ok((format!("Rendered 4-panel Vulkan QA -> {out} ({:.1}ms)", res.elapsed_ms), None))
        }
        "building" | "creature" | "setup-human" => {
            let out = parts.get(1).copied().unwrap_or(match sub {
                "building" => "/tmp/prom_building.glb",
                "creature" => "/tmp/prom_creature.glb",
                _ => "/tmp/prom_human.glb",
            });
            let meta = generate_preset_asset_glb(&PathBuf::from(out), sub)?;
            Ok((format!("Generated 3D preset `{sub}` -> {out}\n{}", serde_json::to_string_pretty(&meta)?), Some(out.into())))
        }
        "graft" => {
            let base = parts.get(1).copied().ok_or_else(|| anyhow::anyhow!("usage: /3d graft <base.glb> <part.glb> [out.glb]"))?;
            let part = parts.get(2).copied().ok_or_else(|| anyhow::anyhow!("usage: /3d graft <base.glb> <part.glb> [out.glb]"))?;
            let out = parts.get(3).copied().unwrap_or("/tmp/prom_grafted.glb");
            let meta = compose_scene_glb(
                &PathBuf::from(base),
                &[ActorPlacement { name: "GraftedPart".into(), glb: PathBuf::from(part), x: 0.0, z: 0.0, yaw_deg: 0.0, scale: 1.0 }],
                &PathBuf::from(out),
            )?;
            Ok((serde_json::to_string_pretty(&meta)?, Some(out.into())))
        }
        "char" | "studio" | "world-studio" => {
            let home = std::env::var("HOME").unwrap_or_default();
            let py = PathBuf::from(&home).join(".gintools/.venv/bin/python");
            if !py.is_file() {
                bail!("legacy Python venv not found at {}", py.display());
            }
            let module = match sub {
                "char" => "gintools.studio_character",
                "studio" => "gintools.web_studio",
                _ => "gintools.world_studio",
            };
            let extra: Vec<&str> = parts.iter().skip(1).copied().collect();
            Command::new(&py)
                .arg("-m")
                .arg(module)
                .args(&extra)
                .current_dir(cwd)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()?;
            Ok((format!("Launched `{module}` in background."), None))
        }
        _ => Ok((
            "Usage:\n  /3d world <biome> [out.glb]\n  /3d building|creature|setup-human [out.glb]\n  /3d compose <world.glb> <actor.glb> [out.glb]\n  /3d graft <base.glb> <part.glb> [out.glb]\n  /3d inspect <file.glb> [out.png]\n  /3d audit <file.glb>\n  /3d char|studio|world-studio [args]".into(),
            None,
        )),
    }
}

/// Inspect Philosopher's Stone corpora, search mined commits, manage Altar queue, or show token savings.
pub fn run_stone_cmd(rest: &str) -> String {
    let altar_p = prom_core::default_altar_path();
    let gain_p = prom_core::default_gain_path();
    let trimmed = rest.trim();
    let (sub, arg) = match trimmed.split_once(char::is_whitespace) {
        Some((s, a)) => (s.to_ascii_lowercase(), a.trim()),
        None => (trimmed.to_ascii_lowercase(), ""),
    };
    match sub.as_str() {
        "" | "status" | "gain" => {
            let st = prom_core::stone_status(&altar_p, &gain_p);
            let mut out = String::from("Philosopher's Stone & Altar:\n");
            if st.corpora.is_empty() {
                out.push_str("  Corpora: none found under data/stones/\n");
            } else {
                for c in &st.corpora {
                    out.push_str(&format!("  - {:<16} repos={:<5} commits={:<6} ({})\n", c.name, c.repos, c.commits, c.path.display()));
                }
            }
            out.push_str(&format!(
                "  Altar Queue: sacrificed={}/{} ({:.1}%) | lifetime_total={} | pending={} | skipped={} ({})\n",
                st.altar_sacrificed,
                st.altar_total,
                st.altar_drain_pct(),
                st.lifetime_sacrificed,
                st.altar_pending,
                st.altar_skipped,
                altar_p.display()
            ));
            out.push_str(&format!(
                "  Token Gain (rtk/caveman): cmds={} | raw={} B -> {} B (saved ~{} toks / ~${:.4}, {:.1}%) | remote={} toks (~${:.4})\n",
                st.gain.commands,
                st.gain.raw_bytes,
                st.gain.compressed_bytes,
                st.gain.est_tokens_saved(),
                st.gain.est_cost_saved_usd(),
                st.gain.pct_saved(),
                st.gain.remote_tokens_used,
                st.gain.remote_spend_usd
            ));
            let vs = prom_core::load_verdict_stats(&prom_core::default_verdicts_path());
            let top_cls = vs
                .classes
                .iter()
                .map(|(k, v)| format!("{k}:{v}"))
                .collect::<Vec<_>>()
                .join(", ");
            let seesaw = prom_core::load_seesaw(&prom_core::default_seesaw_path());
            out.push_str(&format!(
                "  Verdicts: total={} | verified={}/{} ({:.1}%) unverified={}{} | KV Cache={}/{} ({:.1}%) | Seesaw={}",
                vs.total,
                vs.verified,
                vs.total,
                vs.verified_pct(),
                vs.unverified,
                if top_cls.is_empty() { String::new() } else { format!(" ({top_cls})") },
                st.gain.cached_tokens_seen,
                st.gain.prompt_tokens_seen,
                st.gain.kv_cache_hit_pct(),
                seesaw.best_scores.len()
            ));
            out
        }
        "evolve" => {
            let cwd_e = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let ev = prom_core::evolve_review_and_gate(
                &cwd_e,
                &prom_core::default_verdicts_path(),
                &prom_core::default_seesaw_path(),
            );
            format!(
                "Self-Evolving Critic Review:\n  Verdicts: {}/{} verified (unverified={}) | Seesaw gates={}\n  Top failure: {} | Lessons anchor: {}\n  Recommended focus: {}",
                ev.verified,
                ev.total_verdicts,
                ev.unverified,
                ev.seesaw_gates,
                ev.top_failure_class.as_deref().unwrap_or("none"),
                ev.lessons_anchor_exists,
                ev.recommended_focus
            )
        }
        "prune" => {
            let days = arg.split_whitespace().next().and_then(|s| s.parse::<i64>().ok()).unwrap_or(45).max(0);
            match prom_core::prune_stale_memories(
                &prom_core::default_memory_db_path(),
                days,
                &["rule", "fact", "lesson"],
            ) {
                Ok(n) => format!("Pruned {n} stale ephemeral memories (>= {days} days old; preserved rule/fact/lesson)."),
                Err(e) => format!("Memory prune error: {e}"),
            }
        }
        "clean-verdicts" => {
            let days = arg.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(30).max(1);
            match prom_core::invalidate_stale_verdicts(&prom_core::default_verdicts_path(), days * 86_400) {
                Ok(n) => format!("Swept {n} stale verdict entries older than {days} days from verdicts.jsonl."),
                Err(e) => format!("Verdict sweep error: {e}"),
            }
        }
        "report" | "milestone" => {
            let st = prom_core::stone_status(&altar_p, &gain_p);
            let vs = prom_core::load_verdict_stats(&prom_core::default_verdicts_path());
            let seesaw = prom_core::load_seesaw(&prom_core::default_seesaw_path());
            let total_repos: usize = st.corpora.iter().map(|c| c.repos).sum();
            let total_commits: usize = st.corpora.iter().map(|c| c.commits).sum();
            format!(
                "Philosopher's Stone & Altar Milestone Report:\n  Stone Grade      : {}\n  Corpora          : {} repos | {} mined commits\n  Altar Progress   : {}/{} sacrificed ({:.1}%) | lifetime={}\n  Token / Cost Gain: {} cmds | ~{} toks (~${:.4}, {:.1}%) | remote spend=${:.4}\n  KV Cache Hit Rate: {}/{} prompt toks ({:.1}%)\n  Trust Telemetry  : {}/{} verified verdicts ({:.1}%) | Seesaw gates={}",
                st.milestone_grade(),
                total_repos,
                total_commits,
                st.altar_sacrificed,
                st.altar_total,
                st.altar_drain_pct(),
                st.lifetime_sacrificed,
                st.gain.commands,
                st.gain.est_tokens_saved(),
                st.gain.est_cost_saved_usd(),
                st.gain.pct_saved(),
                st.gain.remote_spend_usd,
                st.gain.cached_tokens_seen,
                st.gain.prompt_tokens_seen,
                st.gain.kv_cache_hit_pct(),
                vs.verified,
                vs.total,
                vs.verified_pct(),
                seesaw.best_scores.len()
            )
        }
        "verdicts" => {
            let vs = prom_core::load_verdict_stats(&prom_core::default_verdicts_path());
            let seesaw = prom_core::load_seesaw(&prom_core::default_seesaw_path());
            format!(
                "Verdicts: total={} | verified={}/{} ({:.1}%) unverified={} | Seesaw gates={}",
                vs.total, vs.verified, vs.total, vs.verified_pct(), vs.unverified, seesaw.best_scores.len()
            )
        }
        "repair-db" => match prom_core::verify_and_rebuild_fts(&prom_core::default_memory_db_path()) {
            Ok(summary) => format!("Memory DB Repair: {summary}"),
            Err(e) => format!("Memory DB Repair failed: {e}"),
        }
        "fit" => {
            let mut parts = arg.split_whitespace();
            let params_b = parts
                .next()
                .and_then(|s| s.trim_end_matches(['b', 'B']).parse::<f64>().ok())
                .unwrap_or(7.0);
            let ctx = parts
                .next()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(8192);
            let vram = prom_core::detect_vram_mb();
            let ram = prom_core::detect_system_ram_mb();
            let rec = prom_core::recommend_gguf_fit(params_b, vram, ram, ctx);
            format!(
                "LLMFit GGUF Advisor ({:.1}B @ ctx={}, hw VRAM={:.1} GiB RAM={:.1} GiB):\n  Recommended: {} [{}] | ngl={} | weights={:.1} GiB + kv={:.1} GiB = {:.1} GiB\n  {}",
                rec.param_billions,
                rec.context_cap,
                vram as f64 / 1024.0,
                ram as f64 / 1024.0,
                rec.quant,
                rec.mode.as_str(),
                rec.recommended_gpu_layers,
                rec.weights_gb,
                rec.kv_gb,
                rec.total_gb,
                rec.notes
            )
        }
        "rank" | "gaps" => {
            let mut queue_n = 0usize;
            let mut topic_parts = Vec::new();
            let mut it = arg.split_whitespace();
            while let Some(tok) = it.next() {
                if tok == "--queue" {
                    queue_n = it.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(3).min(10);
                } else {
                    topic_parts.push(tok);
                }
            }
            let topic = topic_parts.join(" ");
            let hits = prom_core::rank_stone_gaps(
                &altar_p,
                &prom_core::default_verdicts_path(),
                &prom_core::default_model_evals_path(),
                &topic,
                12,
            );
            if hits.is_empty() {
                return format!("No unharvested Stone gaps matched topic `{topic}`.");
            }
            let mut lines = vec![format!(
                "Ranked Stone Gaps{}:",
                if topic.is_empty() { String::new() } else { format!(" (topic=`{topic}`)") }
            )];
            for (i, h) in hits.iter().enumerate() {
                let fail_tag = if h.matched_failures.is_empty() {
                    String::new()
                } else {
                    format!(" [failures: {}]", h.matched_failures.join(","))
                };
                lines.push(format!(
                    "  {}. [{:.0}|x{}|{}] {} ({}){}",
                    i + 1,
                    h.score,
                    h.consensus_repos,
                    h.corpus,
                    h.title,
                    h.sample_repos.join(", "),
                    fail_tag
                ));
            }
            for h in hits.iter().take(queue_n) {
                let note = format!(
                    "Ranked gap (score={:.0}, repos={}, sha={})",
                    h.score, h.consensus_repos, h.sha
                );
                if let Ok(item) = prom_core::add_altar_sacrifice(
                    &altar_p,
                    &h.title,
                    h.sample_repos.first().map(String::as_str).unwrap_or(&h.corpus),
                    &h.sha,
                    &note,
                ) {
                    lines.push(format!("  ✓ Queued #{} [PENDING]: {}", item.id, item.title));
                }
            }
            lines.join("\n")
        }
        "mine" => {
            let auto_add = arg.contains("--add");
            let q = arg.replace("--add", "").trim().to_string();
            if q.is_empty() {
                return "Usage: /stone mine <keywords> [--add]".into();
            }
            let existing = prom_core::load_altar(&altar_p);
            let hits = prom_core::stone_search(&q, 24);
            let mut novel = Vec::new();
            for h in hits {
                let dup = existing.sacrifices.iter().any(|s| {
                    s.notes.contains(&h.sha)
                        || s.title.to_ascii_lowercase().contains(&h.subject.chars().take(24).collect::<String>().to_ascii_lowercase())
                });
                if !dup {
                    novel.push(h);
                }
                if novel.len() >= 5 {
                    break;
                }
            }
            if novel.is_empty() {
                return format!("No unseen gems found for `{q}` (all matches already represented on Altar).");
            }
            let mut out = vec![format!("Unmined Stone Gems for `{q}` ({}):", novel.len())];
            for (i, h) in novel.iter().enumerate() {
                out.push(format!("  {}. [{}] {} — {} ({})", i + 1, h.corpus, h.repo, h.subject, h.sha));
            }
            if auto_add && let Some(top) = novel.first() {
                match prom_core::add_altar_sacrifice(&altar_p, &top.subject, &top.repo, &top.sha, &format!("Mined via /stone mine ({})", top.sha)) {
                    Ok(item) => out.push(format!("\n✓ Queued top gem onto Altar as #{} [PENDING]: {}", item.id, item.title)),
                    Err(e) => out.push(format!("\n✗ Altar queue error: {e}")),
                }
            }
            out.join("\n")
        }
        "search" | "find" => {
            if arg.is_empty() {
                return "Usage: /stone search <keywords>".into();
            }
            let hits = prom_core::stone_search(arg, 12);
            if hits.is_empty() {
                return format!("No mined commit hits for '{arg}'.");
            }
            let mut lines = vec![format!("Philosopher's Stone matches for `{arg}` ({}):", hits.len())];
            for h in hits {
                let b = if h.buckets.is_empty() { String::new() } else { format!(" [{}]", h.buckets.join(",")) };
                lines.push(format!("  - [{:.0}|{}] {} ({}) — {} ({}){}", h.score, h.corpus, h.repo, h.date, h.subject, h.sha, b));
            }
            lines.join("\n")
        }
        "queue" | "altar" | "list" => {
            let ledger = prom_core::load_altar(&altar_p);
            if ledger.sacrifices.is_empty() {
                return "Altar is empty. Use `/stone add <title> | <repo> | <notes>`.".into();
            }
            let st = prom_core::stone_status(&altar_p, &gain_p);
            let mut lines = vec![format!(
                "Philosopher's Stone Altar (sacrificed {}/{}, lifetime_total={}, {:.1}% drained):",
                st.altar_sacrificed,
                st.altar_total,
                st.lifetime_sacrificed,
                st.altar_drain_pct()
            )];
            for s in &ledger.sacrifices {
                let st_lbl = match s.status {
                    prom_core::AltarStatus::Pending => "PENDING",
                    prom_core::AltarStatus::Sacrificed => "SACRIFICED",
                    prom_core::AltarStatus::Skipped => "SKIPPED",
                };
                lines.push(format!("  #{} [{}] {} ({}) — {}", s.id, st_lbl, s.title, s.source_repo, s.notes));
            }
            lines.join("\n")
        }
        "add" => {
            let segs: Vec<&str> = arg.split('|').map(str::trim).collect();
            let title = segs.first().copied().unwrap_or("");
            let repo = segs.get(1).copied().unwrap_or("harness_mega");
            let notes = segs.get(2).copied().unwrap_or("");
            match prom_core::add_altar_sacrifice(&altar_p, title, repo, "", notes) {
                Ok(s) => format!("Queued Altar #{} [PENDING]: {} ({})", s.id, s.title, s.source_repo),
                Err(e) => format!("Altar add error: {e}"),
            }
        }
        "sacrifice" | "done" => {
            let (sel, note) = match arg.split_once('|') {
                Some((a, b)) => (a.trim(), b.trim()),
                None => (arg, ""),
            };
            if sel.is_empty() {
                return "Usage: /stone sacrifice <id|title> [| verification note]".into();
            }
            match prom_core::sacrifice_on_altar(&altar_p, sel, note) {
                Ok(s) => {
                    let st = prom_core::stone_status(&altar_p, &gain_p);
                    format!(
                        "Executed Altar #{} [SACRIFICED {}/{} | lifetime={}]: {} — {}",
                        s.id, st.altar_sacrificed, st.altar_total, st.lifetime_sacrificed, s.title, s.notes
                    )
                }
                Err(e) => format!("Altar sacrifice error: {e}"),
            }
        }
        _ => "Usage: /stone [status|report|evolve|verdicts|search <q>|mine <q> [--add]|rank [topic] [--queue N]|queue|gain|fit <B> [ctx]|prune [days]|clean-verdicts [days]|repair-db|add <title> | <repo> | <notes>|sacrifice <id> [| note]]".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codemap_and_worktree_apply_handle_missing_gracefully() {
        let dir = std::env::temp_dir().join(format!("prom_live_cmds_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let cm = run_codemap_cmd("", &dir);
        assert!(cm.contains("CODEMAP") || cm.contains("PageRank") || cm.contains("ranked"));
        let wt = run_worktree_cmd("apply", &dir);
        assert!(wt.contains("No worktree"));
        let wtp = run_worktree_cmd("preview", &dir);
        assert!(wtp.contains("No worktree"));
        let pa = run_prior_art_cmd("", &dir);
        assert!(pa.contains("Usage"));
        let st_out = run_stone_cmd("fit 4 8192");
        assert!(st_out.contains("LLMFit GGUF Advisor"));
        let rep_out = run_stone_cmd("report");
        assert!(rep_out.contains("Philosopher's Stone & Altar Milestone Report"));
        assert!(rep_out.contains("Stone Grade"));

        // Wave 23: /commit pre-commit secret guard (blocks unignored .env and added ghp_/sk- literals)
        let repo = dir.join("git_sec_repo");
        std::fs::create_dir_all(&repo).unwrap();
        let _ = Command::new("git").args(["init", "-q"]).current_dir(&repo).status();
        let _ = Command::new("git").args(["config", "user.email", "test@example.com"]).current_dir(&repo).status();
        let _ = Command::new("git").args(["config", "user.name", "Test"]).current_dir(&repo).status();
        std::fs::write(repo.join("ok.rs"), "pub fn clean() -> u8 { 1 }\n").unwrap();
        assert!(audit_repo_before_commit(&repo).is_ok());

        // Whisper hallucination filter rejects silence artifacts & degenerate loops cleanly
        assert!(is_whisper_hallucination("."));
        assert!(is_whisper_hallucination("Thank you."));
        assert!(is_whisper_hallucination("I'm sorry. I'm sorry. I'm sorry."));
        assert!(is_whisper_hallucination("Mmm. Mmm. Mmm. Mmm."));
        assert!(is_whisper_hallucination("I don't know."));
        assert!(is_whisper_hallucination("Hello, everyone."));
        assert!(is_whisper_hallucination("hmmm..."));
        assert!(is_whisper_hallucination("I'm going to go back to the next video."));
        assert!(is_whisper_hallucination("I'll see you in the next one."));
        assert!(is_whisper_hallucination("Can you"));
        assert!(is_whisper_hallucination("I'm going to go to the house of the house."));
        assert!(!is_whisper_hallucination("Open Firefox."));
        assert!(!is_whisper_hallucination("Switch to workspace 2."));
        std::fs::write(repo.join(".env"), "API_KEY=secret\n").unwrap();
        let blocked_env = run_commit_cmd("test env", &repo);
        assert!(blocked_env.contains("commit blocked") && blocked_env.contains(".env"));
        std::fs::remove_file(repo.join(".env")).unwrap();
        let _ = Command::new("git").args(["add", "ok.rs"]).current_dir(&repo).status();
        let _ = Command::new("git").args(["commit", "-q", "-m", "init"]).current_dir(&repo).status();
        std::fs::write(repo.join("ok.rs"), "pub const TOK: &str = \"sk-1234567890abcdefghij\";\n").unwrap();
        let blocked_tok = run_commit_cmd("leak tok", &repo);
        assert!(blocked_tok.contains("commit blocked"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn voice_vad_and_mic_source_selection() {
        let silence = vec![0u8; 3200];
        let mut speech = Vec::with_capacity(3200);
        // 440 Hz tone @ 16kHz (~850 RMS) simulates real speech formants vs 60 Hz hum
        for i in 0..1600 {
            let sample = (1200.0 * (2.0 * std::f64::consts::PI * 440.0 * (i as f64) / 16000.0).sin()) as i16;
            speech.extend_from_slice(&sample.to_le_bytes());
        }
        let mut quiet_speech = Vec::with_capacity(3200);
        for i in 0..1600 {
            let sample = (55.0 * (2.0 * std::f64::consts::PI * 520.0 * (i as f64) / 16000.0).sin()) as i16;
            quiet_speech.extend_from_slice(&sample.to_le_bytes());
        }
        let mut hum_60hz = Vec::with_capacity(3200);
        for i in 0..1600 {
            let sample = (45.0 * (2.0 * std::f64::consts::PI * 60.0 * (i as f64) / 16000.0).sin()) as i16;
            hum_60hz.extend_from_slice(&sample.to_le_bytes());
        }

        let (sil_raw, sil_hp, _) = pcm_speech_metrics_i16le(&silence, &mut 0.0, &mut 0.0);
        let (sp_raw, sp_hp, sp_zcr) = pcm_speech_metrics_i16le(&speech, &mut 0.0, &mut 0.0);
        assert!(sil_raw < 0.01 && sil_hp < 0.01);
        assert!(sp_raw > 800.0 && sp_hp > 700.0 && sp_zcr > 0.03);

        // Silence + subtle 60Hz hum triggers no-speech timeout cleanly without false positive
        let mut vad_quiet = VadTracker::new(4, 10);
        let mut stopped_at = None;
        for i in 0..15 {
            let frame = if i % 2 == 0 { &silence } else { &hum_60hz };
            if vad_quiet.observe(frame) {
                stopped_at = Some(i);
                break;
            }
        }
        assert_eq!(stopped_at, Some(9));
        assert!(!vad_quiet.saw_speech);

        // Quiet speech triggers immediately on chunk 0 without being suppressed by hardcoded 42 RMS floor
        let mut vad_soft = VadTracker::new(4, 10);
        assert!(!vad_soft.observe(&quiet_speech));
        assert!(vad_soft.saw_speech);

        // Speech bursts then trailing silence auto-stops after silence_limit
        let mut vad = VadTracker::new(4, 10);
        for _ in 0..4 {
            assert!(!vad.observe(&silence));
        }
        assert!(!vad.observe(&speech));
        assert!(vad.saw_speech);
        let mut trail = 0usize;
        for _ in 0..10 {
            trail += 1;
            if vad.observe(&silence) {
                break;
            }
        }
        assert_eq!(trail, 4);

        let wav = encode_pcm_wav_16k_mono(&speech);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + 3200);
        assert_eq!(
            clean_whisper_transcript("[BLANK_AUDIO]\n hello prometheus \n(silence)\n[MUSIC]\n [NOISE]"),
            "hello prometheus"
        );

        // Studio PCM conditioning: removes DC/hum, auto-normalizes quiet speech up toward target peak, pads lead+trail silence
        let cond = condition_speech_pcm_i16le(&quiet_speech);
        assert_eq!(cond.len(), (2400 + 1600 + 4800) * 2);
        let (_, active_hp, _) = pcm_speech_metrics_i16le(&cond[4800..8000], &mut 0.0, &mut 0.0);
        assert!(active_hp > 250.0);

        // Whisper model tier ranking beats alphabetical sort (`large-v3-turbo` > `medium` > `small` > `base`)
        let ranked = pick_best_whisper_model(&[
            PathBuf::from("/tmp/ggml-base.bin"),
            PathBuf::from("/tmp/ggml-small-q5_1.bin"),
            PathBuf::from("/tmp/ggml-large-v3-turbo-q5_0.bin"),
            PathBuf::from("/tmp/ggml-medium-q5_0.bin"),
        ])
        .unwrap();
        assert!(ranked.to_string_lossy().contains("large-v3-turbo"));

        // Pactl source parser & smart fallback skipping monitor sinks and muted defaults
        let sample_pactl = "\
Source #41
\tState: SUSPENDED
\tName: alsa_output.pci-0000_0c_00.6.analog-stereo.monitor
\tDescription: Monitor of Starship/Matisse HD Audio Controller Analog Stereo
\tMute: no
Source #58
\tState: IDLE
\tName: alsa_input.usb-Blue_Microphones_Yeti-00.analog-stereo
\tDescription: Yeti Stereo Microphone Analog Stereo
\tMute: no
Source #61
\tState: RUNNING
\tName: alsa_input.pci-0000_0c_00.6.analog-stereo
\tDescription: Built-in Audio Analog Stereo
\tMute: yes
";
        let sources = parse_pactl_sources_output(
            "alsa_output.pci-0000_0c_00.6.analog-stereo.monitor",
            sample_pactl,
        );
        assert_eq!(sources.len(), 3);
        assert!(sources[0].is_monitor);
        assert!(sources[0].is_default);
        let chosen = pick_best_capture_source(
            "alsa_output.pci-0000_0c_00.6.analog-stereo.monitor",
            None,
            &sources,
        )
        .expect("should pick unmuted non-monitor USB mic over monitor/muted sources");
        assert_eq!(chosen.name, "alsa_input.usb-Blue_Microphones_Yeti-00.analog-stereo");

        // Dormant PipeWire card parser (e.g. Elgato Wave:3 with Active Profile: off + pro-audio source)
        let sample_cards = "\
Card #12964
\tName: alsa_card.usb-Elgato_Systems_Elgato_Wave_3_A011A519100CVX-00
\tProperties:
\t\tdevice.description = \"Elgato Wave:3\"
\t\talsa.card_name = \"Elgato Wave:3\"
\tProfiles:
\t\toff: Off (sinks: 0, sources: 0, priority: 0, available: yes)
\t\toutput:analog-stereo+input:mono-fallback: Analog Stereo Output + Mono Input (sinks: 1, sources: 1, priority: 6501, available: yes)
\t\toutput:analog-stereo: Analog Stereo Output (sinks: 1, sources: 0, priority: 6500, available: yes)
\t\tpro-audio: Pro Audio (sinks: 1, sources: 1, priority: 1, available: yes)
\t\tinput:mono-fallback: Mono Input (sinks: 0, sources: 1, priority: 1, available: yes)
\tActive Profile: off
";
        let cards = parse_pactl_cards_output(sample_cards);
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].description, "Elgato Wave:3");
        assert_eq!(cards[0].active_profile, "off");
        assert_eq!(
            cards[0].input_profiles,
            vec![
                "output:analog-stereo+input:mono-fallback",
                "pro-audio",
                "input:mono-fallback",
            ]
        );
        assert_eq!(
            preferred_input_profile(&cards[0].input_profiles).as_deref(),
            Some("output:analog-stereo+input:mono-fallback")
        );
        assert!(is_whisper_hallucination("Noids, Noids."));
        assert!(!is_whisper_hallucination("No, no."));
        assert!(is_tts_echo("focused on firefox", "Focused on Firefox."));
        assert!(!is_tts_echo("No, full screen it.", "The video has been paused."));
        assert!(!is_tts_echo("Open my password manager", "Focused on Firefox."));
    }
}
