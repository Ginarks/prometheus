//! Browser Vimium / Vimium-C automation driver for Firefox and Chromium (`prom-cua`).
//!
//! Translates semantic browser commands (`hints`, `follow:<letters>`, `open:<url/query>`,
//! `focus_input` [`gi`], `scroll_down`, `back`, `next_tab`, etc.) into serialized keyboard
//! steps using the active `builtin-uinput` virtual keyboard (with `Escape` normal-mode guards).

use std::time::Duration;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::{
    CuaAction, CuaSafetyPolicy, KNOWN_BROWSER_BINS, build_input_commands, detect_capabilities,
    execute_cua_action, query_hyprland_windows, uinput,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum VimiumStep {
    Key { combo: String },
    Type { text: String },
    SleepMs { ms: u64 },
}

fn send_serialized_key(combo: &str, caps: &crate::BackendCapabilities) -> Result<()> {
    if caps.input_tool.as_deref() == Some("builtin-uinput") {
        return uinput::execute_uinput_args(&["key".into(), combo.into()]);
    }
    execute_cua_action(
        &CuaAction::Key {
            combo: combo.into(),
        },
        CuaSafetyPolicy::AllowInput,
    )?;
    Ok(())
}

fn send_serialized_type(text: &str, caps: &crate::BackendCapabilities) -> Result<()> {
    if caps.input_tool.as_deref() == Some("builtin-uinput") {
        return uinput::execute_uinput_args(&["type".into(), text.into()]);
    }
    let cmds = build_input_commands(&CuaAction::Type { text: text.into() }, caps)?;
    for (bin, args) in cmds {
        let st = std::process::Command::new(&bin).args(&args).status()?;
        if !st.success() {
            bail!("type backend '{bin}' exited with {st}");
        }
    }
    Ok(())
}

/// Build an ordered sequence of `VimiumStep` actions for Firefox/Chromium Vimium control.
///
/// Prefixing Normal-mode commands with `Escape` exits any focused webpage `<input>` (Insert mode).
/// Direct `follow:<letters>` omits `Escape` so active yellow link hints aren't dismissed before typing.
pub fn build_vimium_plan(
    command: &str,
    text: Option<&str>,
    submit: bool,
) -> Result<Vec<VimiumStep>> {
    let raw = command.trim();
    if raw.is_empty() {
        bail!("vimium command must not be empty");
    }
    let extra_text = text.map(str::trim).filter(|s| !s.is_empty());
    let (head, inline_arg) = match raw.split_once(':') {
        Some((h, a)) => (h.trim().to_ascii_lowercase(), Some(a.trim())),
        None => (raw.to_ascii_lowercase(), None),
    };
    let arg_text = inline_arg.filter(|s| !s.is_empty()).or(extra_text);
    let mut steps = Vec::new();

    match head.as_str() {
        "follow" | "hint" | "select" => {
            let letters = arg_text
                .ok_or_else(|| anyhow::anyhow!("'{head}' requires hint letters (e.g. `follow:df`)"))?;
            if letters.len() > 8 || !letters.chars().all(|c| c.is_ascii_alphanumeric()) {
                bail!("invalid Vimium hint letters '{letters}'");
            }
            steps.push(VimiumStep::Type {
                text: letters.to_ascii_lowercase(),
            });
            return Ok(steps);
        }
        "hints" | "show_hints" | "f" => {
            steps.push(VimiumStep::Key {
                combo: "Escape".into(),
            });
            steps.push(VimiumStep::SleepMs { ms: 30 });
            steps.push(VimiumStep::Type { text: "f".into() });
            return Ok(steps);
        }
        "hints_tab" | "F" | "new_tab_hints" => {
            steps.push(VimiumStep::Key {
                combo: "Escape".into(),
            });
            steps.push(VimiumStep::SleepMs { ms: 30 });
            steps.push(VimiumStep::Type { text: "F".into() });
            return Ok(steps);
        }
        _ => {}
    }

    // All remaining Vimium commands start in Normal mode -> Escape first to blur text inputs cleanly
    steps.push(VimiumStep::Key {
        combo: "Escape".into(),
    });
    steps.push(VimiumStep::SleepMs { ms: 30 });

    match head.as_str() {
        "open" | "vomnibar" | "o" => {
            steps.push(VimiumStep::Type { text: "o".into() });
            if let Some(q) = arg_text {
                steps.push(VimiumStep::SleepMs { ms: 100 });
                steps.push(VimiumStep::Type { text: q.into() });
                if submit {
                    steps.push(VimiumStep::SleepMs { ms: 40 });
                    steps.push(VimiumStep::Key {
                        combo: "Return".into(),
                    });
                }
            }
        }
        "open_tab" | "vomnibar_tab" | "O" => {
            steps.push(VimiumStep::Type { text: "O".into() });
            if let Some(q) = arg_text {
                steps.push(VimiumStep::SleepMs { ms: 100 });
                steps.push(VimiumStep::Type { text: q.into() });
                if submit {
                    steps.push(VimiumStep::SleepMs { ms: 40 });
                    steps.push(VimiumStep::Key {
                        combo: "Return".into(),
                    });
                }
            }
        }
        "focus_input" | "input" | "gi" => {
            steps.push(VimiumStep::Type { text: "gi".into() });
            if let Some(q) = arg_text {
                steps.push(VimiumStep::SleepMs { ms: 90 });
                steps.push(VimiumStep::Type { text: q.into() });
                if submit {
                    steps.push(VimiumStep::SleepMs { ms: 40 });
                    steps.push(VimiumStep::Key {
                        combo: "Return".into(),
                    });
                }
            }
        }
        "find" | "/" => {
            steps.push(VimiumStep::Type { text: "/".into() });
            if let Some(q) = arg_text {
                steps.push(VimiumStep::SleepMs { ms: 60 });
                steps.push(VimiumStep::Type { text: q.into() });
                steps.push(VimiumStep::SleepMs { ms: 30 });
                steps.push(VimiumStep::Key {
                    combo: "Return".into(),
                });
            }
        }
        "switch_tab" | "list_tabs" | "search_tabs" | "tabs" | "T" => {
            steps.push(VimiumStep::Type { text: "T".into() });
            if let Some(q) = arg_text {
                steps.push(VimiumStep::SleepMs { ms: 100 });
                steps.push(VimiumStep::Type { text: q.into() });
                if submit {
                    steps.push(VimiumStep::SleepMs { ms: 40 });
                    steps.push(VimiumStep::Key {
                        combo: "Return".into(),
                    });
                }
            }
        }
        "scroll_down" | "down" | "page_down" | "d" => steps.push(VimiumStep::Type { text: "d".into() }),
        "scroll_up" | "up" | "page_up" | "u" => steps.push(VimiumStep::Type { text: "u".into() }),
        "step_down" | "j" => steps.push(VimiumStep::Type { text: "j".into() }),
        "step_up" | "k" => steps.push(VimiumStep::Type { text: "k".into() }),
        "top" | "gg" => steps.push(VimiumStep::Type { text: "gg".into() }),
        "bottom" | "G" => steps.push(VimiumStep::Type { text: "G".into() }),
        "back" | "H" => steps.push(VimiumStep::Type { text: "H".into() }),
        "forward" | "L" => steps.push(VimiumStep::Type { text: "L".into() }),
        "prev_tab" | "tab_left" | "J" => steps.push(VimiumStep::Type { text: "J".into() }),
        "next_tab" | "tab_right" | "K" => steps.push(VimiumStep::Type { text: "K".into() }),
        "new_tab" | "t" => steps.push(VimiumStep::Type { text: "t".into() }),
        "close_tab" | "x" => steps.push(VimiumStep::Type { text: "x".into() }),
        "reopen_tab" | "restore_tab" | "X" => steps.push(VimiumStep::Type { text: "X".into() }),
        "reload" | "refresh" | "r" => steps.push(VimiumStep::Type { text: "r".into() }),
        "escape" | "normal" => {}
        "play" | "pause" | "play_pause" | "toggle" | "key=space" | "space" => bail!(
            "Vimium does not send '{head}' — call `cua_act` with {{\"action\":\"key\",\"combo\":\"space\"}} directly"
        ),
        other => bail!(
            "unsupported Vimium command '{other}' (expected hints, hints_tab, follow:<letters>, open:<url/query>, open_tab:<url/query>, focus_input, scroll_down, scroll_up, top, bottom, back, forward, next_tab, prev_tab, new_tab, close_tab, reopen_tab, reload, find:<text>, search_tabs)"
        ),
    }

    Ok(steps)
}

fn ensure_browser_focused_if_needed(target_window: Option<&str>) -> Result<Option<String>> {
    if let Some(w) = target_window.map(str::trim).filter(|s| !s.is_empty()) {
        execute_cua_action(&CuaAction::FocusWindow { target: w.into() }, CuaSafetyPolicy::AllowInput)?;
        std::thread::sleep(Duration::from_millis(70));
        return Ok(Some(w.into()));
    }
    if let Ok(clients) = query_hyprland_windows()
        && let Some(arr) = clients.as_array()
    {
        let focused = arr
            .iter()
            .find(|w| w.get("focusHistoryID").and_then(|x| x.as_i64()) == Some(0));
        let active_cls = focused
            .and_then(|w| w.get("class").and_then(|x| x.as_str()))
            .unwrap_or("")
            .to_ascii_lowercase();
        if KNOWN_BROWSER_BINS.iter().any(|b| active_cls.contains(b)) {
            return Ok(Some(active_cls));
        }
        if let Some(browser) = arr.iter().find_map(|w| {
            let cls = w.get("class").and_then(|x| x.as_str())?;
            let low = cls.to_ascii_lowercase();
            KNOWN_BROWSER_BINS.iter().any(|b| low.contains(b)).then(|| cls.to_string())
        }) {
            execute_cua_action(
                &CuaAction::FocusWindow {
                    target: browser.clone(),
                },
                CuaSafetyPolicy::AllowInput,
            )?;
            std::thread::sleep(Duration::from_millis(70));
            return Ok(Some(browser));
        }
    }
    Ok(None)
}

/// Execute (or dry-run validate) a semantic Vimium command on Firefox/Chromium.
pub fn execute_vimium_command(
    command: &str,
    text: Option<&str>,
    submit: bool,
    window: Option<&str>,
    policy: CuaSafetyPolicy,
) -> Result<serde_json::Value> {
    if policy == CuaSafetyPolicy::ReadOnly {
        bail!("ReadOnly CUA policy forbids Vimium keyboard actions");
    }
    let steps = build_vimium_plan(command, text, submit)?;
    if policy == CuaSafetyPolicy::DryRun {
        return Ok(serde_json::json!({
            "ok": true,
            "dry_run": true,
            "command": command,
            "window": window,
            "steps": steps,
        }));
    }
    let focused_browser = ensure_browser_focused_if_needed(window)?;
    let caps = detect_capabilities();
    for st in &steps {
        match st {
            VimiumStep::Key { combo } => send_serialized_key(combo, &caps)?,
            VimiumStep::Type { text } => send_serialized_type(text, &caps)?,
            VimiumStep::SleepMs { ms } => std::thread::sleep(Duration::from_millis(*ms)),
        }
    }
    let is_blind_hints = matches!(
        command.trim().to_ascii_lowercase().as_str(),
        "hints" | "show_hints" | "f" | "hints_tab" | "F" | "new_tab_hints"
    );
    let mut out = serde_json::json!({
        "ok": true,
        "command": command,
        "browser": focused_browser,
        "steps_executed": steps.len(),
    });
    if is_blind_hints {
        out["note"] = serde_json::json!(
            "Yellow Vimium hint badges are displayed on screen (no letters returned). Call `screen_locate` to visually read badges and click a target."
        );
    }
    Ok(out)
}
