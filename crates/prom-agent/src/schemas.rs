//! Built-in OpenAI-style function tool schemas partitioned by `ToolboxKit`.

use prom_core::ToolboxKit;
use serde_json::{Value, json};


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

pub fn builtin_tool_schemas() -> Vec<Value> {
    builtin_tool_schemas_for(ToolboxKit::All)
}

/// Return modular tool schemas filtered by `ToolboxKit` to save KV/context tokens.
pub fn builtin_tool_schemas_for(kit: ToolboxKit) -> Vec<Value> {
    let code_tools = vec![
        tool_schema("read_file", "Read a file or line range (`start_line`, `end_line`)", json!({
            "path": { "type": "string" },
            "start_line": { "type": "integer" },
            "end_line": { "type": "integer" }
        }), &["path"]),
        tool_schema("write_file", "Write/create a file (captures automatic undo checkpoint)", json!({
            "path": { "type": "string" },
            "content": { "type": "string" }
        }), &["path", "content"]),
        tool_schema("edit_file", "Replace `target` text with `replacement` in a file (captures undo checkpoint; optional exact=true, replace_all=true). IMPORTANT: `target` must include ALL existing lines being replaced—never match only a `def`/`fn` signature line when rewriting a function body, or use `write_file` for short files.", json!({
            "path": { "type": "string" },
            "target": { "type": "string" },
            "replacement": { "type": "string" },
            "exact": { "type": "boolean" },
            "replace_all": { "type": "boolean" }
        }), &["path", "target", "replacement"]),
        tool_schema("grep_search", "Search text/regex across files in workspace", json!({
            "pattern": { "type": "string" },
            "path": { "type": "string" }
        }), &["pattern"]),
        tool_schema("list_files", "List files in a directory (depth <= 3)", json!({
            "path": { "type": "string" }
        }), &[]),
        tool_schema("diag", "Run language/compiler diagnostics (cargo check / py_compile / tsc / ruff) on workspace", json!({
            "files": { "type": "array", "items": { "type": "string" } }
        }), &[]),
        tool_schema("read_sym", "Read exact definition block(s) of a function/struct/class/trait symbol", json!({
            "symbol": { "type": "string" },
            "path": { "type": "string" }
        }), &["symbol"]),
        tool_schema("refs", "Find non-comment call sites / references of a symbol across workspace", json!({
            "symbol": { "type": "string" },
            "path": { "type": "string" }
        }), &["symbol"]),
    ];

    let web_tools = vec![
        tool_schema("web_fetch", "Fetch an http/https URL headlessly and return clean readable text", json!({
            "url": { "type": "string" }
        }), &["url"]),
        tool_schema("web_search", "Search the web (NanoGPT /api/web or DuckDuckGo fallback)", json!({
            "query": { "type": "string" }
        }), &["query"]),
        tool_schema("scrape_urls", "Batch-scrape one or more http/https URLs via NanoGPT /api/scrape-urls", json!({
            "urls": { "type": "array", "items": { "type": "string" } }
        }), &["urls"]),
        tool_schema("rerank_docs", "Rerank candidate passages/docs by relevance to a query", json!({
            "query": { "type": "string" },
            "docs": { "type": "array", "items": { "type": "string" } }
        }), &["query", "docs"]),
    ];

    let threed_tools = vec![
        tool_schema("gen_world", "Generate a hydraulic-eroded multi-biome 3D world GLB + .world.json", json!({
            "out_glb": { "type": "string" },
            "biome": { "type": "string", "enum": ["island","temperate","alpine","desert","volcanic","forest","cyber"] },
            "seed": { "type": "integer" },
            "size_m": { "type": "number" }
        }), &["out_glb"]),
        tool_schema("compose_scene", "Ground and compose actor GLBs onto a terrain GLB losslessly", json!({
            "world_glb": { "type": "string" },
            "actor_glb": { "type": "string" },
            "out_glb": { "type": "string" },
            "x": { "type": "number" },
            "z": { "type": "number" },
            "yaw_deg": { "type": "number" }
        }), &["world_glb", "actor_glb", "out_glb"]),
        tool_schema("audit_glb", "QA-audit a 3D world or actor GLB (`$LAST_3D` supported)", json!({
            "path": { "type": "string" }
        }), &["path"]),
        tool_schema("render_4panel", "Render 4 camera angles on Vulkan GPU into a PNG (`$LAST_3D` supported)", json!({
            "glb_path": { "type": "string" },
            "out_png": { "type": "string" },
            "shader": { "type": "string" }
        }), &["glb_path", "out_png"]),
        tool_schema("see_image", "Inspect an image (.png/.jpg) or 3D .glb (auto-rendered via Vulkan) with multimodal vision", json!({
            "path": { "type": "string" },
            "question": { "type": "string" }
        }), &["path"]),
    ];

    let cua_tools = vec![
        tool_schema("cua_inspect", "Inspect Wayland/X11 computer-use capabilities, live windows & Dory/VL presets", json!({}), &[]),
        tool_schema("cua_act", "Execute a desktop GUI action (`launch`, `focus_window`, `screenshot`, `click`, `type`, `key`)", json!({
            "action_json": { "type": "object" }
        }), &["action_json"]),
    ];

    let memory_tools = vec![
        tool_schema("remember", "Persist a durable fact, preference, or convention in long-term FTS5 memory", json!({
            "content": { "type": "string" },
            "kind": { "type": "string", "enum": ["fact", "preference", "convention", "lesson"] },
            "scope": { "type": "string" },
            "key": { "type": "string" }
        }), &["content"]),
        tool_schema("recall", "Search long-term FTS5 memories relevant to a query", json!({
            "query": { "type": "string" },
            "scope": { "type": "string" },
            "limit": { "type": "integer" }
        }), &["query"]),
        tool_schema("forget", "Delete a stored memory matching an ID or text fragment", json!({
            "id_or_query": { "type": "string" }
        }), &["id_or_query"]),
        tool_schema("note", "Manage persistent markdown/FTS5 project notes (`add`, `find`, `read`, `rm`)", json!({
            "action": { "type": "string", "enum": ["add", "find", "read", "rm"] },
            "slug": { "type": "string" },
            "title": { "type": "string" },
            "body": { "type": "string" },
            "query": { "type": "string" }
        }), &["action"]),
        tool_schema("inventory", "Manage structured key/category/value records in `inventory.db`", json!({
            "action": { "type": "string", "enum": ["put", "get", "find", "rm"] },
            "key": { "type": "string" },
            "category": { "type": "string" },
            "value": { "type": "string" },
            "query": { "type": "string" }
        }), &["action"]),
        tool_schema("teach_kg", "Manage LearnHarness pedagogical Knowledge Graph (`probe`, `upsert_concept`, `add_edge`, `add_proposition`, `review`, `due`, `plan_path`, `stats`)", json!({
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
        }), &["action"]),
    ];

    let bg_tool = tool_schema("bg_cmd", "Run a shell command cleanly with optional GPU lock / bwrap sandbox", json!({
        "cmd": { "type": "string" },
        "gpu": { "type": "boolean" }
    }), &["cmd"]);
    let session_shell_tool = tool_schema(
        "session_shell",
        "Run command inside persistent stateful shell (keeps cwd, exported env & venvs across turns; pass reset:true to clear state)",
        json!({ "cmd": { "type": "string" }, "reset": { "type": "boolean" } }),
        &["cmd"],
    );

    match kit {
        ToolboxKit::Min => vec![code_tools[0].clone(), bg_tool],
        ToolboxKit::Code => {
            let mut v = code_tools;
            v.extend(memory_tools);
            v.push(bg_tool);
            v.push(session_shell_tool);
            v
        }
        ToolboxKit::ThreeD => {
            let mut v = threed_tools;
            v.push(code_tools[0].clone());
            v.extend(memory_tools);
            v
        }
        ToolboxKit::Cua => {
            let mut v = cua_tools;
            v.extend(web_tools);
            v.extend(memory_tools);
            v.push(bg_tool);
            v
        }
        ToolboxKit::Web => web_tools,
        ToolboxKit::All | ToolboxKit::Auto => {
            let mut v = Vec::new();
            v.extend(code_tools);
            v.extend(web_tools);
            v.extend(threed_tools);
            v.extend(cua_tools);
            v.extend(memory_tools);
            v.push(bg_tool);
            v.push(session_shell_tool);
            v
        }
    }
}

