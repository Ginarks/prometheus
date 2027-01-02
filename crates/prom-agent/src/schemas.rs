//! Built-in OpenAI-style function tool schemas partitioned by `ToolboxKit` and hierarchical `ToolboxTree`.

use std::collections::BTreeMap;

use anyhow::{Result, bail};
use prom_core::ToolboxKit;
use serde_json::{Value, json};

pub struct ToolboxTreeEntry {
    pub folder: &'static str,
    pub name: &'static str,
    pub schema: Value,
    pub is_core: bool,
    pub persistent_only: bool,
}

fn tool_schema(name: &str, desc: &str, props: Value, required: &[&str]) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required
            }
        }
    })
}

fn entry(
    folder: &'static str,
    name: &'static str,
    desc: &'static str,
    props: Value,
    required: &[&str],
    is_core: bool,
    persistent_only: bool,
) -> ToolboxTreeEntry {
    ToolboxTreeEntry {
        folder,
        name,
        schema: tool_schema(name, desc, props, required),
        is_core,
        persistent_only,
    }
}

pub fn all_toolbox_entries() -> Vec<ToolboxTreeEntry> {
    vec![
        entry("code/edit", "read_file", "Read a file or line range (`start_line`, `end_line`)", json!({
            "path": { "type": "string" },
            "start_line": { "type": "integer" },
            "end_line": { "type": "integer" }
        }), &["path"], true, false),
        entry("code/edit", "write_file", "Write/create a file (captures automatic undo checkpoint)", json!({
            "path": { "type": "string" },
            "content": { "type": "string" }
        }), &["path", "content"], true, false),
        entry("code/edit", "edit_file", "Replace `target` text with `replacement` in a file (captures undo checkpoint; optional exact=true, replace_all=true). IMPORTANT: `target` must include ALL existing lines being replaced—never match only a `def`/`fn` signature line when rewriting a function body, or use `write_file` for short files.", json!({
            "path": { "type": "string" },
            "target": { "type": "string" },
            "replacement": { "type": "string" },
            "exact": { "type": "boolean" },
            "replace_all": { "type": "boolean" }
        }), &["path", "target", "replacement"], true, false),
        entry("code/search", "grep_search", "Search text/regex across files in workspace", json!({
            "pattern": { "type": "string" },
            "path": { "type": "string" }
        }), &["pattern"], true, false),
        entry("code/search", "list_files", "List files in a directory (depth <= 3)", json!({
            "path": { "type": "string" }
        }), &[], true, false),
        entry("code/nav", "diag", "Run language/compiler diagnostics (cargo check / py_compile / tsc / ruff) on workspace", json!({
            "files": { "type": "array", "items": { "type": "string" } }
        }), &[], false, false),
        entry("code/nav", "read_sym", "Read exact definition block(s) of a function/struct/class/trait symbol", json!({
            "symbol": { "type": "string" },
            "path": { "type": "string" }
        }), &["symbol"], false, false),
        entry("code/nav", "refs", "Find non-comment call sites / references of a symbol across workspace", json!({
            "symbol": { "type": "string" },
            "path": { "type": "string" }
        }), &["symbol"], false, false),
        entry("shell", "session_shell", "Run command inside persistent stateful shell (keeps cwd, exported env & venvs across turns; pass reset:true to clear state)", json!({
            "cmd": { "type": "string" },
            "reset": { "type": "boolean" }
        }), &["cmd"], true, false),
        entry("shell", "bg_cmd", "Run a shell command cleanly with optional GPU lock / bwrap sandbox", json!({
            "cmd": { "type": "string" },
            "gpu": { "type": "boolean" }
        }), &["cmd"], false, false),
        entry("3d/build", "gen_world", "Generate a hydraulic-eroded multi-biome 3D world GLB + .world.json", json!({
            "out_glb": { "type": "string" },
            "biome": { "type": "string", "enum": ["island","temperate","alpine","desert","volcanic","forest","cyber"] },
            "seed": { "type": "integer" },
            "size_m": { "type": "number" }
        }), &["out_glb"], false, false),
        entry("3d/build", "compose_scene", "Ground and compose actor GLBs onto a terrain GLB losslessly", json!({
            "world_glb": { "type": "string" },
            "actor_glb": { "type": "string" },
            "out_glb": { "type": "string" },
            "x": { "type": "number" },
            "z": { "type": "number" },
            "yaw_deg": { "type": "number" }
        }), &["world_glb", "actor_glb", "out_glb"], false, false),
        entry("3d/inspect", "audit_glb", "QA-audit a 3D world or actor GLB (`$LAST_3D` supported)", json!({
            "path": { "type": "string" }
        }), &["path"], false, false),
        entry("3d/inspect", "render_4panel", "Render 4 camera angles on Vulkan GPU into a PNG (`$LAST_3D` supported)", json!({
            "glb_path": { "type": "string" },
            "out_png": { "type": "string" },
            "shader": { "type": "string" }
        }), &["glb_path", "out_png"], false, false),
        entry("3d/inspect", "see_image", "Inspect an image (.png/.jpg) or 3D .glb (auto-rendered via Vulkan) with multimodal vision", json!({
            "path": { "type": "string" },
            "question": { "type": "string" }
        }), &["path"], false, false),
        entry("web", "web_fetch", "Fetch an http/https URL headlessly and return clean readable text", json!({
            "url": { "type": "string" }
        }), &["url"], false, false),
        entry("web", "web_search", "Search the web (NanoGPT /api/web or DuckDuckGo fallback)", json!({
            "query": { "type": "string" }
        }), &["query"], false, false),
        entry("web", "scrape_urls", "Batch-scrape one or more http/https URLs via NanoGPT /api/scrape-urls", json!({
            "urls": { "type": "array", "items": { "type": "string" } }
        }), &["urls"], false, false),
        entry("web", "rerank_docs", "Rerank candidate passages/docs by relevance to a query", json!({
            "query": { "type": "string" },
            "docs": { "type": "array", "items": { "type": "string" } }
        }), &["query", "docs"], false, false),
        entry("cua", "cua_inspect", "Inspect Wayland/X11 computer-use capabilities, live windows & Dory/VL presets", json!({}), &[], false, false),
        entry("cua", "cua_act", "Execute a desktop GUI action (`{\"action\":\"focus_workspace\",\"target\":\"2\"}`, `{\"action\":\"focus_window\",\"target\":\"firefox\"}`, `{\"action\":\"type\",\"text\":\"...\"}`, `{\"action\":\"key\",\"combo\":\"Tab\"}`, `{\"action\":\"click\",\"x\":500,\"y\":400}`, `{\"action\":\"launch\",\"target\":\"...\"}`)", json!({
            "action_json": { "type": "object" }
        }), &["action_json"], false, false),
        entry("cua", "screen_locate", "Capture the focused window (showing yellow Vimium hints on browsers) to locate or click a visible button, link, or media item lacking coordinates (e.g. 'Fullscreen', 'Allow this time', video thumbnail, eye icon)", json!({
            "target": { "type": "string", "description": "Visible UI text, button, link, video item, or icon to locate (e.g. 'Fullscreen', 'Allow this time')" }
        }), &["target"], false, false),
        entry("cua", "vimium", "Control Firefox/Chromium via Vimium (`follow:<letters>` clicks an explicit hint badge like `df`, `open:<web_query_or_url>`, `open_tab:<web_query_or_url>`, `focus_input` [`gi` + `text`], `scroll_down`, `scroll_up`, `top`, `bottom`, `back`, `forward`, `next_tab`, `prev_tab`, `new_tab`, `close_tab`, `reopen_tab`, `reload`, `find:<page_text>`, `switch_tab:<open_tab_title>`)", json!({
            "command": { "type": "string", "description": "Vimium command (`follow:df`, `open:weather`, `focus_input`, `hints`, `scroll_down`, `back`, `new_tab`, `close_tab`)" },
            "text": { "type": "string", "description": "Text to type (required when typing/searching with `focus_input`, `open`, or `find`)" },
            "submit": { "type": "boolean", "description": "Press Enter after typing `text` (default true; set false when asked only to type without submitting)" },
            "window": { "type": "string", "description": "Optional target browser window (`firefox` or `chromium`)" }
        }), &["command"], false, false),
        entry("media", "speak", "Speak text aloud via local TTS (`kokoro`, `piper`, `spd-say`, or `espeak-ng`)", json!({
            "text": { "type": "string", "description": "Sentence or message to speak aloud" },
            "voice": { "type": "string", "description": "Optional voice/lang hint (`auto`, `female`, `male`, `fr`, `en`, `af_kore`, `am_onyx`, `ff_siwis`)" }
        }), &["text"], false, false),
        entry("memory/notes", "remember", "Persist a durable fact, preference, or convention in long-term FTS5 memory", json!({
            "content": { "type": "string" },
            "kind": { "type": "string", "enum": ["fact", "preference", "convention", "lesson"] },
            "scope": { "type": "string" },
            "key": { "type": "string" }
        }), &["content"], false, true),
        entry("memory/notes", "recall", "Search long-term FTS5 memories relevant to a query", json!({
            "query": { "type": "string" },
            "scope": { "type": "string" },
            "limit": { "type": "integer" }
        }), &["query"], false, true),
        entry("memory/notes", "forget", "Delete a stored memory matching an ID or text fragment", json!({
            "id_or_query": { "type": "string" }
        }), &["id_or_query"], false, true),
        entry("memory/notes", "note", "Manage persistent markdown/FTS5 project notes (`add`, `find`, `read`, `rm`)", json!({
            "action": { "type": "string", "enum": ["add", "find", "read", "rm"] },
            "slug": { "type": "string" },
            "title": { "type": "string" },
            "body": { "type": "string" },
            "query": { "type": "string" }
        }), &["action"], false, true),
        entry("memory/notes", "inventory", "Manage structured key/category/value records in `inventory.db`", json!({
            "action": { "type": "string", "enum": ["put", "get", "find", "rm"] },
            "key": { "type": "string" },
            "category": { "type": "string" },
            "value": { "type": "string" },
            "query": { "type": "string" }
        }), &["action"], false, true),
        entry("memory/kg", "teach_kg", "Manage LearnHarness pedagogical Knowledge Graph (`probe`, `upsert_concept`, `add_edge`, `add_proposition`, `review`, `due`, `plan_path`, `stats`)", json!({
            "action": { "type": "string", "enum": ["probe", "upsert_concept", "add_edge", "add_proposition", "review", "due", "plan_path", "stats"] },
            "slug": { "type": "string" },
            "title": { "type": "string" },
            "domain": { "type": "string" },
            "mastery": { "type": "number" },
            "confidence": { "type": "number" },
            "from_prereq": { "type": "string" },
            "to_target": { "type": "string" },
            "statement": { "type": "string" },
            "status": { "type": "string", "enum": ["held", "shaky", "misconception"] },
            "reasoning_chain": { "type": "string" },
            "grade": { "type": "string", "enum": ["again", "hard", "good", "easy"] }
        }), &["action"], false, true),
    ]
}

fn tree_router_schemas() -> [Value; 2] {
    [
        tool_schema(
            "toolbox_ls",
            "List nested tool folders (`3d`, `code/nav`, `web`, `cua`, `shell`, `memory`, `mcp`) or inspect exact parameter schemas inside a folder path.",
            json!({
                "path": { "type": "string", "description": "Optional folder or tool path (empty for root overview)" }
            }),
            &[],
        ),
        tool_schema(
            "toolbox_call",
            "Invoke any nested folder tool by folder path (e.g. `3d/build/gen_world`) or tool name with JSON `args`.",
            json!({
                "path": { "type": "string", "description": "Folder/tool path or leaf tool name" },
                "args": { "type": "object", "description": "JSON arguments object for the target tool" }
            }),
            &["path"],
        ),
    ]
}

pub fn builtin_tool_schemas() -> Vec<Value> {
    builtin_tool_schemas_for(ToolboxKit::All)
}

/// Return modular tool schemas filtered by `ToolboxKit` to save KV/context tokens.
pub fn builtin_tool_schemas_for(kit: ToolboxKit) -> Vec<Value> {
    let entries = all_toolbox_entries();
    let pick_folders = |folders: &[&str], names: &[&str]| -> Vec<Value> {
        entries
            .iter()
            .filter(|e| {
                folders.iter().any(|f| e.folder == *f || e.folder.starts_with(&format!("{f}/")))
                    || names.contains(&e.name)
            })
            .map(|e| e.schema.clone())
            .collect()
    };

    match kit {
        ToolboxKit::Tree => {
            let mut v: Vec<Value> = entries.into_iter().filter(|e| e.is_core).map(|e| e.schema).collect();
            v.extend(tree_router_schemas());
            v
        }
        ToolboxKit::Min => pick_folders(&[], &["read_file", "bg_cmd"]),
        ToolboxKit::Code => pick_folders(&["code", "memory"], &["session_shell", "bg_cmd"]),
        ToolboxKit::ThreeD => pick_folders(&["3d", "memory"], &["read_file"]),
        ToolboxKit::Cua => pick_folders(&["cua"], &["speak", "screen_locate"]),
        ToolboxKit::Web => pick_folders(&["web"], &[]),
        ToolboxKit::All | ToolboxKit::Auto => entries.into_iter().map(|e| e.schema).collect(),
    }
}

/// Compact static folder directory overview for `ToolboxKit::Tree` prompts (preserves immutable KV prefix).
pub fn toolbox_tree_summary(incognito: bool, mcp_names: &[&str]) -> String {
    let entries = all_toolbox_entries();
    let mut by_folder: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for e in &entries {
        if incognito && e.persistent_only {
            continue;
        }
        if !e.is_core {
            by_folder.entry(e.folder).or_default().push(e.name);
        }
    }
    let mut folders: Vec<String> = by_folder
        .into_iter()
        .map(|(f, names)| format!("{f}/{{{}}}", names.join(",")))
        .collect();
    if !mcp_names.is_empty() {
        folders.push(format!("mcp/{{{}}}", mcp_names.join(",")));
    }
    format!(
        "[TOOLBOX TREE — core tools are mounted directly (`read_file`, `write_file`, `edit_file`, `grep_search`, `list_files`, `session_shell`). Call `toolbox_ls(path)` first when you need a subfolder tool's schema, then invoke via `toolbox_call(path, args)`]\nFolders: {}",
        folders.join(" | ")
    )
}

/// Browse the hierarchical tool folder tree or inspect exact JSON parameter schemas inside a branch.
pub fn toolbox_tree_ls(raw_path: &str, incognito: bool, mcp_schemas: &[Value]) -> Value {
    let norm = raw_path.trim().trim_matches('/').to_ascii_lowercase();
    let entries = all_toolbox_entries();

    let mut folders: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for e in &entries {
        if incognito && e.persistent_only {
            continue;
        }
        folders.entry(e.folder.to_string()).or_default().push(e.schema.clone());
    }
    if !mcp_schemas.is_empty() {
        folders.insert("mcp".to_string(), mcp_schemas.to_vec());
    }

    if norm.is_empty() {
        let mut dir_map = serde_json::Map::new();
        for (folder, schemas) in &folders {
            let names: Vec<String> = schemas
                .iter()
                .filter_map(|s| s.get("function")?.get("name")?.as_str().map(str::to_string))
                .collect();
            dir_map.insert(folder.clone(), json!(names));
        }
        return json!({
            "ok": true,
            "path": "/",
            "folders": dir_map,
            "hint": "Pass a folder path like `3d`, `3d/build`, `code/nav`, `web`, or `cua` to `toolbox_ls` to inspect full parameter schemas, or invoke via `toolbox_call`."
        });
    }

    let mut matched = Vec::new();
    for (folder, schemas) in &folders {
        if *folder == norm || folder.starts_with(&format!("{norm}/")) {
            for s in schemas {
                matched.push(json!({ "folder": folder, "schema": s }));
            }
            continue;
        }
        for s in schemas {
            let name = s.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()).unwrap_or("");
            if format!("{folder}/{name}").eq_ignore_ascii_case(&norm) || name.eq_ignore_ascii_case(&norm) {
                matched.push(json!({ "folder": folder, "schema": s }));
            }
        }
    }
    if matched.is_empty() {
        let avail: Vec<&String> = folders.keys().collect();
        return json!({
            "ok": false,
            "path": norm,
            "error": format!("unknown toolbox path `{raw_path}`"),
            "folders": avail,
        });
    }
    json!({
        "ok": true,
        "path": norm,
        "tools": matched,
    })
}

/// Resolve a nested folder/tool path (`3d/build/gen_world`, `3d/gen_world`, or `gen_world`) to its canonical tool name.
pub fn resolve_toolbox_call_name(raw_path: &str, incognito: bool, mcp_names: &[&str]) -> Result<String> {
    let norm = raw_path.trim().trim_matches('/');
    if norm.is_empty() {
        bail!("toolbox_call requires non-empty `path`");
    }
    let leaf = norm.rsplit('/').next().unwrap_or(norm).trim();
    if matches!(leaf, "toolbox_ls" | "toolbox_call") {
        bail!("cannot recursively call `{leaf}` through `toolbox_call`");
    }
    let entries = all_toolbox_entries();
    if let Some(e) = entries.iter().find(|e| {
        format!("{}/{}", e.folder, e.name).eq_ignore_ascii_case(norm) || e.name.eq_ignore_ascii_case(leaf)
    }) {
        if incognito && e.persistent_only {
            bail!("tool `{}` (`{}`) is disabled in incognito mode", e.name, e.folder);
        }
        return Ok(e.name.to_string());
    }
    if let Some(&m) = mcp_names
        .iter()
        .find(|&&m| format!("mcp/{m}").eq_ignore_ascii_case(norm) || m.eq_ignore_ascii_case(leaf))
    {
        return Ok(m.to_string());
    }
    bail!("unknown toolbox path `{raw_path}` (use `toolbox_ls` to inspect folders)")
}
