use std::path::PathBuf;
use prom_core::{BackgroundTaskManager, ConvVars, MAX_CONV_VARS, TaskStatus, linkify_paths, term_link};

#[test]
fn conv_vars_denylist_and_expansion() {
    let mut vars = ConvVars::new();
    assert!(vars.set("PATH", "/tmp/evil").is_err());
    assert!(vars.set("LD_PRELOAD", "/tmp/evil.so").is_err());
    assert!(vars.set("OPENAI_API_KEY", "sk-test").is_err());
    assert!(vars.set("MY_TOKEN", "secret").is_err());
    assert!(vars.set("GIN_SECRET", "123").is_err());

    let (k, v) = vars.set("hero", " \"/tmp/hero_actor.glb\" ").unwrap();
    assert_eq!(k, "HERO");
    assert_eq!(v, "/tmp/hero_actor.glb");
    assert_eq!(vars.expand("load $HERO into ${HERO}"), "load /tmp/hero_actor.glb into /tmp/hero_actor.glb");

    vars.auto_record_asset("gen_world", "[gen_world] wrote /tmp/w.glb | preview=/tmp/p.jpg");
    assert_eq!(vars.get("LAST_3D"), Some("/tmp/w.glb"));
    assert_eq!(vars.get("LAST_PREVIEW"), Some("/tmp/p.jpg"));
}

#[test]
fn conv_vars_max_cap() {
    let mut vars = ConvVars::new();
    for i in 0..MAX_CONV_VARS {
        vars.set(&format!("VAR_{i}"), "ok").unwrap();
    }
    assert!(vars.set("OVER_CAP", "fail").is_err());
}

#[test]
fn osc8_link_and_linkify() {
    let link = term_link("file.glb", "/tmp/file.glb", Some(true));
    assert!(link.contains("\x1b]8;;file:///tmp/file.glb\x1b\\file.glb\x1b]8;;\x1b\\"));
    let out = linkify_paths("check /tmp/world.glb and /tmp/shot.jpg", Some(true), false);
    assert!(out.contains("/tmp/world.glb") && out.contains("/tmp/shot.jpg"));
}

#[tokio::test]
async fn background_task_lifecycle_and_gpu_queue() {
    let dir: PathBuf = std::env::temp_dir().join("prom_core_bg_test");
    let mgr = BackgroundTaskManager::new(&dir);

    let s1 = mgr.start_cmd("echo hello_rs && sleep 0.05", None, true, 5000).await.unwrap();
    assert_eq!(s1.status, TaskStatus::Done);
    assert_eq!(s1.rc, Some(0));
    assert!(s1.tail.contains("hello_rs"));

    // Kill test on background sleep
    let s2 = mgr.start_cmd("sleep 10", None, false, 10).await.unwrap();
    assert_eq!(s2.status, TaskStatus::Running);
    let killed = mgr.kill(&s2.task_id).unwrap();
    assert_eq!(killed.status, TaskStatus::Killed);

    let drained = mgr.drain_completed();
    assert!(drained.iter().any(|d| d.task_id == s1.task_id));
}

#[test]
fn sessions_roundtrip_and_at_file_expansion() {
    let dir = std::env::temp_dir().join("prom_rs_sessions_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let rec = prom_core::SessionRecord {
        id: "test-1".into(),
        title: "Refactor UI".into(),
        created_ts: 100,
        updated_ts: 200,
        mode: "online".into(),
        model: "TEE/qwen4-35b-a3b-uncensored".into(),
        cwd: dir.display().to_string(),
        vars: [("STYLE".into(), "crisp".into())].into_iter().collect(),
        pins: vec!["sample.txt".into()],
        plan: vec![prom_core::PlanStep {
            id: 1,
            title: "Verify layout".into(),
            status: prom_core::PlanStatus::Pending,
            note: String::new(),
        }],
        messages: vec![serde_json::json!({ "role": "user", "content": "hi" })],
    };
    prom_core::save_session(&dir, &rec).unwrap();
    let loaded = prom_core::load_session(&dir, "latest").unwrap();
    assert_eq!(loaded.id, "test-1");
    assert_eq!(loaded.pins, vec!["sample.txt"]);
    assert_eq!(loaded.plan.len(), 1);

    let sample = dir.join("sample.txt");
    std::fs::write(&sample, "line1\nline2\nline3\nline4\n").unwrap();
    let (expanded, files) = prom_core::expand_at_files("Check @sample.txt#L2-L3 please", &dir, 1000);
    assert_eq!(files, vec!["@sample.txt#L2-L3"]);
    assert!(expanded.contains("2: line2"));
    assert!(expanded.contains("3: line3"));
    assert!(!expanded.contains("4: line4"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn undo_stack_bwrap_and_power_sysfs_mock() {
    let dir = std::env::temp_dir().join("prom_rs_sys_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // UndoStack capture + restore for existing and newly created files
    let existing = dir.join("a.txt");
    let created = dir.join("b.txt");
    std::fs::write(&existing, "v1").unwrap();
    let mut undo = prom_core::UndoStack::default();
    undo.capture(&existing, "edit");
    std::fs::write(&existing, "v2").unwrap();
    undo.capture(&created, "create");
    std::fs::write(&created, "new").unwrap();
    assert_eq!(undo.len(), 2);

    undo.restore_last().unwrap();
    assert!(!created.exists());
    undo.restore_last().unwrap();
    assert_eq!(std::fs::read_to_string(&existing).unwrap(), "v1");

    // bwrap command construction
    let argv = prom_core::build_bwrap_args(&["sh", "-c", "ls"], &dir, false);
    assert_eq!(argv[0], "bwrap");
    assert!(argv.contains(&"--ro-bind".to_string()));
    assert!(argv.contains(&"--bind".to_string()));

    // Mock sysfs power snapshot
    let drm = dir.join("drm");
    let hm = drm.join("card0/device/hwmon/hwmon0");
    let cpu = dir.join("cpu");
    let cpu0 = cpu.join("cpu0/cpufreq");
    std::fs::create_dir_all(&hm).unwrap();
    std::fs::create_dir_all(&cpu0).unwrap();
    std::fs::write(hm.join("name"), "amdgpu\n").unwrap();
    std::fs::write(hm.join("power1_cap"), "212000000\n").unwrap();
    std::fs::write(hm.join("power1_average"), "45000000\n").unwrap();
    std::fs::write(hm.join("temp1_input"), "42000\n").unwrap();
    std::fs::write(cpu0.join("scaling_governor"), "powersave\n").unwrap();
    std::fs::write(cpu0.join("energy_performance_preference"), "balance_power\n").unwrap();

    let snap = prom_core::read_power_snapshot_from(&drm, &cpu).unwrap();
    assert!(snap.gpu_present);
    assert_eq!(snap.gpu_cap_w, Some(212));
    assert_eq!(snap.gpu_avg_w, Some(45));
    assert_eq!(snap.gpu_temp_edge_c, Some(42));
    assert_eq!(snap.cpu_epp, "balance_power");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn memory_notes_traces_and_instructions_work() {
    let dir = std::env::temp_dir().join(format!("prom_mem_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mem_db = dir.join("memory.db");
    let notes_db = dir.join("notes.db");
    let traces_db = dir.join("traces.db");
    let repo = dir.join("repo");
    std::fs::create_dir_all(repo.join(".prometheus/prompts")).unwrap();

    let id1 = prom_core::remember(
        &mem_db,
        "fact",
        "repo:prometheus-rs",
        "kv_cache",
        "Keep system prompt byte-identical so llama-server reuses the KV cache.",
    )
    .unwrap();
    let id2 = prom_core::remember(
        &mem_db,
        "fact",
        "global",
        "gpu_model",
        "RX 9070 XT runs llama-server with vulkan0.",
    )
    .unwrap();
    assert_ne!(id1, id2);
    assert_eq!(prom_core::memory_count(&mem_db), 2);

    let hits = prom_core::recall(&mem_db, "llama-server KV cache", Some("repo:prometheus-rs"), 5).unwrap();
    assert!(!hits.is_empty());
    assert!(hits.iter().any(|m| m.content.contains("KV cache")));

    prom_core::track_tool_outcome(&mem_db, "bash", "fail", "cargo offline").unwrap();
    prom_core::track_tool_outcome(&mem_db, "bash", "fail", "cargo offline").unwrap();
    let warns = prom_core::get_pattern_warnings(&mem_db, 5);
    assert_eq!(warns.len(), 1);
    assert_eq!(warns[0].count, 2);

    let removed = prom_core::forget_memory(&mem_db, "vulkan0").unwrap();
    assert_eq!(removed, 1);

    // Notes DB FTS5
    prom_core::upsert_note(
        &notes_db,
        "arch-notes",
        "Architecture Notes",
        "/tmp/arch.md",
        "Dual pane live TUI with nanogpt cheap models",
    )
    .unwrap();
    let found = prom_core::find_notes(&notes_db, "nanogpt", 5).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(prom_core::read_note(&notes_db, "arch-notes").unwrap().unwrap().title, "Architecture Notes");
    assert_eq!(prom_core::delete_note(&notes_db, "arch-notes").unwrap(), 1);

    // Project instructions + phase overrides + lessons
    std::fs::write(repo.join("PROMETHEUS.md"), "Always run cargo --offline.").unwrap();
    std::fs::write(repo.join(".prometheus/prompts/chat.md"), "Custom chat rule.").unwrap();
    assert!(prom_core::record_project_lesson(&repo, "Never put dynamic state in msgs[0].").unwrap());
    assert!(!prom_core::record_project_lesson(&repo, "Never put dynamic state in msgs[0].").unwrap());

    let instr = prom_core::load_project_instructions(&repo, 4000);
    assert!(instr.contains("cargo --offline"));
    assert!(instr.contains("msgs[0]"));
    assert_eq!(
        prom_core::load_phase_prompt_override("chat", &repo),
        "Custom chat rule."
    );

    // Read-only traces + consolidate watermark & duplicate merge
    {
        let tconn = rusqlite::Connection::open(&traces_db).unwrap();
        tconn
            .execute_batch(
                "CREATE TABLE verified_trajectories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    trace_hash TEXT,
                    problem TEXT NOT NULL,
                    diagnosis TEXT,
                    final_fix TEXT NOT NULL,
                    verified INTEGER DEFAULT 1
                );
                INSERT INTO verified_trajectories (trace_hash, problem, diagnosis, final_fix, verified)
                VALUES ('th1', 'Failing FTS query', 'Quotes missing', 'Sanitize FTS tokens', 1);",
            )
            .unwrap();
    }
    let _ = prom_core::remember(&mem_db, "fact", "global", "", "Duplicate note for test");
    let _ = prom_core::remember(&mem_db, "fact", "global", "dup", "Duplicate  note for test.");

    let (trajs, mems) = prom_core::collect_consolidation_inputs(&traces_db, &mem_db, 10).unwrap();
    assert_eq!(trajs.len(), 1);
    let plan = prom_core::ConsolidationPlan {
        lesson_candidates: vec![prom_core::ConsolidationLessonCandidate {
            repo: "repo".into(),
            lesson: "Sanitize FTS5 user tokens before MATCH queries.".into(),
            source_ids: vec![trajs[0].id],
        }],
        memory_merges: vec![],
    };
    let rep = prom_core::apply_consolidation_plan(&mem_db, &repo, &trajs, &mems, &plan, false, true).unwrap();
    assert_eq!(rep.new_trajectories, 1);
    assert_eq!(rep.lessons_added, 1);
    assert_eq!(rep.memories_merged, 1);

    let (trajs_after, _) = prom_core::collect_consolidation_inputs(&traces_db, &mem_db, 10).unwrap();
    assert!(trajs_after.is_empty());
    assert!(prom_core::validate_local_consolidation_url("https://api.example.com").is_err());
    assert!(prom_core::validate_local_consolidation_url("http://127.0.0.1:8080/v1/chat/completions").is_ok());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn vault_scrypt_ginvlt01_and_union_merge_work() {
    // RFC 7914 test vector #2: password="password", salt="NaCl", N=1024, r=8, p=16, dkLen=64
    let dk = prom_core::scrypt_derive(b"password", b"NaCl", 1024, 8, 16, 64).unwrap();
    let hex: String = dk.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        hex,
        "fdbabe1c9d3472007856e7190d01e9fe7c6ad7cbc8237830e77376634b373162\
         2eaf30d92e22a3886ff109279d9830dac727afb94a83ee6d8360cbdfa2cc0640"
    );

    let sample = br#"{"v":1,"memories":[{"content":"hello world","content_hash":"abc"}]}"#;
    let blob = prom_core::encrypt_vault_bytes_with_params(sample, "correct-horse", 1024, 8, 1).unwrap();
    assert_eq!(&blob[..8], prom_core::VAULT_MAGIC);
    let plain = prom_core::decrypt_vault_bytes(&blob, "correct-horse").unwrap();
    assert_eq!(plain, sample);
    assert!(prom_core::decrypt_vault_bytes(&blob, "wrong-pass").is_err());

    // Additive union merge & conflict preservation
    let local = prom_core::VaultPayload {
        memories: vec![prom_core::VaultMemoryRow {
            kind: "fact".into(),
            scope: "global".into(),
            content: "local fact".into(),
            content_hash: prom_core::sha256_hex(b"local fact"),
            ..Default::default()
        }],
        notes_rows: vec![prom_core::VaultNoteRow {
            slug: "shared".into(),
            title: "Shared".into(),
            body: "local body".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    let remote = prom_core::VaultPayload {
        memories: vec![prom_core::VaultMemoryRow {
            kind: "fact".into(),
            scope: "global".into(),
            content: "remote fact".into(),
            content_hash: prom_core::sha256_hex(b"remote fact"),
            ..Default::default()
        }],
        notes_rows: vec![prom_core::VaultNoteRow {
            slug: "shared".into(),
            title: "Shared".into(),
            body: "remote body".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    let (merged, stats) = prom_core::merge_vault_payloads(&local, &remote);
    assert_eq!(merged.memories.len(), 2);
    assert_eq!(stats.memories_added, 1);
    assert_eq!(merged.notes_rows.len(), 2);
    assert_eq!(stats.conflicts_preserved, 1);

    // Full dir: remote sync roundtrip across two simulated devices
    let vdir = std::env::temp_dir().join(format!("prom_vault_sync_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&vdir);
    let dev_a = vdir.join("dev_a");
    let dev_b = vdir.join("dev_b");
    let remote_dir = vdir.join("remote");
    std::fs::create_dir_all(&dev_a).unwrap();
    std::fs::create_dir_all(&dev_b).unwrap();
    std::fs::create_dir_all(&remote_dir).unwrap();

    prom_core::remember(&dev_a.join("memory.db"), "fact", "global", "k1", "From Device A").unwrap();
    prom_core::remember(&dev_b.join("memory.db"), "fact", "global", "k2", "From Device B").unwrap();

    let remote_spec = format!("dir:{}", remote_dir.display());
    let pass = "sync-pass-123";
    let res_a = prom_core::sync_remote_vault(&remote_spec, pass, &dev_a, None).unwrap();
    assert!(res_a.pushed);
    assert!(remote_dir.join("vault.enc").is_file());

    let res_b = prom_core::sync_remote_vault(&remote_spec, pass, &dev_b, None).unwrap();
    assert_eq!(res_b.stats.memories_added, 1);
    assert_eq!(prom_core::memory_count(&dev_b.join("memory.db")), 2);

    let res_a2 = prom_core::sync_remote_vault(&remote_spec, pass, &dev_a, None).unwrap();
    assert_eq!(res_a2.stats.memories_added, 1);
    assert_eq!(prom_core::memory_count(&dev_a.join("memory.db")), 2);

    let _ = std::fs::remove_dir_all(&vdir);
}

#[test]
fn gguf_parser_vpn_guard_repomap_policy_and_legacy_sessions_work() {
    // 1. Shell risk policy
    assert_eq!(prom_core::classify_shell_command("ls -la", prom_core::AutonomyMode::Cautious), prom_core::ShellRisk::Safe);
    assert!(matches!(prom_core::classify_shell_command("sudo rm -rf /var", prom_core::AutonomyMode::Cautious), prom_core::ShellRisk::NeedsApproval(_)));
    assert!(matches!(prom_core::classify_shell_command("rm -rf /", prom_core::AutonomyMode::Cautious), prom_core::ShellRisk::Blocked(_)));
    assert_eq!(prom_core::classify_shell_command("rm -rf /tmp/foo", prom_core::AutonomyMode::Unleashed), prom_core::ShellRisk::Safe);

    // 2. VPN mode & Tor base URL
    assert_eq!(prom_core::VpnMode::parse("socks5h"), prom_core::VpnMode::Tor);
    assert_eq!(prom_core::VpnMode::parse("mullvad"), prom_core::VpnMode::Mullvad);
    assert!(prom_core::verify_vpn_guard(prom_core::VpnMode::Off).0);

    // 3. Synthetic binary GGUF v3 header -> read_gguf_layout & compute_n_cpu_moe
    let dir = std::env::temp_dir().join(format!("prom_w2_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gguf = dir.join("tiny_moe.gguf");
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // v3
    buf.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
    let key = b"qwen2moe.block_count";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&4u32.to_le_bytes()); // uint32
    buf.extend_from_slice(&32u32.to_le_bytes()); // 32 layers
    // tensor 0: token_embd.weight @ 0
    let t0 = b"token_embd.weight";
    buf.extend_from_slice(&(t0.len() as u64).to_le_bytes());
    buf.extend_from_slice(t0);
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&4u64.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    // tensor 1: blk.0.ffn_gate_exps.weight @ 1024
    let t1 = b"blk.0.ffn_gate_exps.weight";
    buf.extend_from_slice(&(t1.len() as u64).to_le_bytes());
    buf.extend_from_slice(t1);
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&4u64.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&1024u64.to_le_bytes());
    buf.resize(4096, 0);
    std::fs::write(&gguf, &buf).unwrap();

    let layout = prom_core::read_gguf_layout(&gguf);
    assert_eq!(layout.n_layers, 32);
    assert!(layout.moe_expert_bytes > 0);
    let (n_cpu, msg) = prom_core::compute_n_cpu_moe(&gguf, 16384, 512 * 1024 * 1024, prom_core::MoEOffloadPrefer::Balanced);
    assert_eq!(n_cpu, Some(0));
    assert!(msg.contains("0/32"));

    // 4. PageRank repo map + legacy session import
    let repo = dir.join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    std::fs::write(repo.join("core.rs"), "pub struct HubCore {}\npub fn init_hub() {}\n").unwrap();
    std::fs::write(repo.join("app.rs"), "fn main() { init_hub(); }\n").unwrap();
    let rmap = prom_core::build_pagerank_repomap(&repo, 1000);
    assert!(rmap.contains("core.rs") && rmap.contains("init_hub"));

    let sdir = dir.join("sessions");
    std::fs::create_dir_all(&sdir).unwrap();
    std::fs::write(sdir.join("old.json"), r#"{"session_id":"old","messages":[{"role":"user","content":"hi"}]}"#).unwrap();
    let loaded = prom_core::load_session(&sdir, "old").unwrap();
    assert_eq!(loaded.id, "old");
    assert_eq!(loaded.messages.len(), 1);

    // 5. Inventory DB + trace recording + undo persistence + power unit + fg_lock
    let inv_db = dir.join("inventory.db");
    prom_core::inventory_put(&inv_db, "gpu", "hardware", "RX 9070 XT 16GB").unwrap();
    assert_eq!(prom_core::inventory_count(&inv_db), 1);
    assert_eq!(prom_core::inventory_get(&inv_db, "gpu").unwrap().unwrap().value, "RX 9070 XT 16GB");
    assert_eq!(prom_core::inventory_find(&inv_db, "9070", 5).unwrap().len(), 1);
    assert_eq!(prom_core::inventory_rm(&inv_db, "gpu").unwrap(), 1);

    let tr_db = dir.join("traces.db");
    let tid = prom_core::record_verified_trajectory(&tr_db, "compile err", "missing trait", "impl Serialize", r#"{"repo":"prom"}"#).unwrap();
    assert!(tid > 0);

    let mut u = prom_core::UndoStack::default();
    let fp = dir.join("u.txt");
    std::fs::write(&fp, "before").unwrap();
    u.capture(&fp, "edit");
    let uj = dir.join("undo.json");
    u.save_to_file(&uj).unwrap();
    let mut u2 = prom_core::UndoStack::load_from_file(&uj);
    std::fs::write(&fp, "after").unwrap();
    u2.restore_last().unwrap();
    assert_eq!(std::fs::read_to_string(&fp).unwrap(), "before");

    let unit = prom_core::generate_power_persist_unit("eco").unwrap();
    assert!(unit.contains("power_tune.sh eco"));
    assert!(prom_core::try_acquire_fg_lock("test"));
    prom_core::release_fg_lock();

    // 6. Symbol span, caller refs & tool analytics
    let spans = prom_core::find_symbol_span(&repo, None, "init_hub", 4);
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].start_line, 2);
    let refs = prom_core::find_symbol_refs(&repo, None, "init_hub", 10);
    assert!(refs.iter().any(|r| r.file.ends_with("app.rs")));

    let mem_stats_db = dir.join("mem_stats.db");
    prom_core::track_tool_outcome(&mem_stats_db, "read_sym", "ok", "ok").unwrap();
    prom_core::track_tool_outcome(&mem_stats_db, "bash", "fail", "missing cargo").unwrap();
    let (tools, warns, _) = prom_core::get_tool_analytics(&mem_stats_db, 5);
    assert!(tools.iter().any(|t| t.tool == "read_sym" && t.ok_count == 1));
    assert!(warns.iter().any(|w| w.tool == "bash" && w.signature.contains("missing cargo")));

    // 7. Test-guard anti-reward-hacking detector catches removed assertions in a git repo
    let tg_repo = dir.join("tg_repo");
    std::fs::create_dir_all(&tg_repo).unwrap();
    let _ = std::process::Command::new("git").args(["init", "-q"]).current_dir(&tg_repo).status();
    let _ = std::process::Command::new("git").args(["config", "user.email", "t@local"]).current_dir(&tg_repo).status();
    let _ = std::process::Command::new("git").args(["config", "user.name", "t"]).current_dir(&tg_repo).status();
    std::fs::write(tg_repo.join("lib.rs"), "#[test]\nfn ok() { assert_eq!(1, 1); }\n").unwrap();
    let _ = std::process::Command::new("git").args(["add", "."]).current_dir(&tg_repo).status();
    let _ = std::process::Command::new("git").args(["commit", "-q", "-m", "init"]).current_dir(&tg_repo).status();
    std::fs::write(tg_repo.join("lib.rs"), "#[test]\n#[ignore]\nfn ok() {}\n").unwrap();
    let tg_rep = prom_core::audit_test_weakening(&tg_repo, None);
    assert!(tg_rep.weakened);
    assert_eq!(tg_rep.assertions_removed, 1);
    assert_eq!(tg_rep.skips_added, 1);

    // 8. Philosopher's Stone Altar + TokenGain ledger
    let altar_p = dir.join("stones/altar.json");
    let gain_p = dir.join("stones/gain.json");
    let item = prom_core::add_altar_sacrifice(&altar_p, "Test Guard", "epicsagas/epic-harness", "abc", "pending").unwrap();
    assert_eq!(item.status, prom_core::AltarStatus::Pending);
    let done = prom_core::sacrifice_on_altar(&altar_p, "1", "verified").unwrap();
    assert_eq!(done.status, prom_core::AltarStatus::Sacrificed);
    prom_core::record_token_saving(&gain_p, 4000, 1000);
    let ss = prom_core::stone_status(&altar_p, &gain_p);
    assert_eq!(ss.altar_sacrificed, 1);
    assert_eq!(ss.altar_total, 1);
    assert_eq!(ss.lifetime_sacrificed, 1);
    assert_eq!(ss.gain.est_tokens_saved(), 750);

    // 8b. Failure classification & trust-weighted verdicts.jsonl
    assert_eq!(prom_core::classify_failure("error[E0308]: mismatched types"), prom_core::FailureClass::TypeError);
    assert_eq!(prom_core::classify_failure("assertion failed in test foo"), prom_core::FailureClass::TestFail);
    assert_eq!(prom_core::classify_failure("context_length_exceeded"), prom_core::FailureClass::ContextOverflow);
    let verd_p = dir.join("stones/verdicts.jsonl");
    prom_core::record_verdict(&verd_p, true, "diag", "clean pass");
    prom_core::record_verdict(&verd_p, false, "bg_cmd", "timed out after 10s");
    let vs = prom_core::load_verdict_stats(&verd_p);
    assert_eq!(vs.total, 2);
    assert_eq!(vs.verified, 1);
    assert_eq!(vs.unverified, 1);
    assert_eq!(vs.classes.get("timeout"), Some(&1));

    // 9. Consolidation lessons anchor snapshot & rollback
    let c_dir = dir.join("c_anchor");
    std::fs::create_dir_all(c_dir.join(".prometheus")).unwrap();
    std::fs::write(c_dir.join(".prometheus/lessons.md"), "- original lesson\n").unwrap();
    let _ = prom_core::snapshot_lessons_anchor(&c_dir).unwrap();
    std::fs::write(c_dir.join(".prometheus/lessons.md"), "- bad regression\n").unwrap();
    let _ = prom_core::rollback_lessons_to_anchor(&c_dir).unwrap();
    assert_eq!(std::fs::read_to_string(c_dir.join(".prometheus/lessons.md")).unwrap(), "- original lesson\n");

    // 10. Seesaw regression gate, remote USD tracking & stale memory TTL pruning
    let ss_p = dir.join("stones/seesaw.json");
    assert_eq!(prom_core::check_and_update_seesaw(&ss_p, "bench_core", 0.90, 0.10).unwrap(), 0.90);
    assert!(prom_core::check_and_update_seesaw(&ss_p, "bench_core", 0.70, 0.10).is_err());
    prom_core::record_remote_spend(&gain_p, 1000, 0.0004);
    assert_eq!(prom_core::load_token_gain(&gain_p).remote_tokens_used, 1000);
    let prune_db = dir.join("prune_mem.db");
    let _ = prom_core::remember(&prune_db, "scratch", "global", "k1", "ephemeral trace").unwrap();
    let _ = prom_core::remember(&prune_db, "rule", "global", "k2", "permanent rule").unwrap();
    assert_eq!(prom_core::prune_stale_memories(&prune_db, 0, &["rule", "fact", "lesson"]).unwrap(), 1);
    assert_eq!(prom_core::memory_count(&prune_db), 1);

    // 11. Wave 4: atomic_write_bytes & stale verdict TTL invalidation
    let atom_p = dir.join("nested/atomic_ok.txt");
    prom_core::atomic_write_bytes(&atom_p, b"atomic_payload").unwrap();
    assert_eq!(std::fs::read_to_string(&atom_p).unwrap(), "atomic_payload");
    let ttl_v = dir.join("stones/ttl_verdicts.jsonl");
    std::fs::write(
        &ttl_v,
        "{\"ts\":100,\"verified\":false,\"tool\":\"bg_cmd\",\"failure_class\":\"timeout\",\"summary\":\"old\"}\n",
    )
    .unwrap();
    prom_core::record_verdict(&ttl_v, true, "diag", "fresh");
    assert_eq!(prom_core::invalidate_stale_verdicts(&ttl_v, 3600).unwrap(), 1);
    let vs2 = prom_core::load_verdict_stats(&ttl_v);
    assert_eq!(vs2.total, 1);
    assert_eq!(vs2.verified_pct(), 100.0);

    // 12. Wave 6: .env shell approval gate + scoped UndoStack restore
    assert!(matches!(
        prom_core::classify_shell_command("cat .env", prom_core::AutonomyMode::Cautious),
        prom_core::ShellRisk::NeedsApproval(_)
    ));
    let scope_a = dir.join("scope_a");
    let scope_b = dir.join("scope_b");
    std::fs::create_dir_all(&scope_a).unwrap();
    std::fs::create_dir_all(&scope_b).unwrap();
    let f_a = scope_a.join("a.txt");
    let f_b = scope_b.join("b.txt");
    std::fs::write(&f_a, "orig_a").unwrap();
    std::fs::write(&f_b, "orig_b").unwrap();
    let mut ustack = prom_core::UndoStack::default();
    ustack.capture(&f_a, "edit_a");
    ustack.capture(&f_b, "edit_b");
    std::fs::write(&f_a, "dirty_a").unwrap();
    std::fs::write(&f_b, "dirty_b").unwrap();
    let _ = ustack.restore_last_in_scope(&scope_a).unwrap();
    assert_eq!(std::fs::read_to_string(&f_a).unwrap(), "orig_a");
    assert_eq!(std::fs::read_to_string(&f_b).unwrap(), "dirty_b");

    // 13. Wave 7: verify_and_rebuild_fts integrity recovery + root sandbox mount guard
    let rep_db = dir.join("rep_mem.db");
    let _ = prom_core::remember(&rep_db, "fact", "global", "k", "fts rebuild test").unwrap();
    let rpt = prom_core::verify_and_rebuild_fts(&rep_db).unwrap();
    assert!(rpt.contains("quick_check=ok"));
    let root_c = prom_core::build_container_args("docker", "ls", std::path::Path::new("/"), true);
    assert!(!root_c.contains(&"/:/workspace:rw".to_string()));

    // 14. Wave 9: KV-cache hit rate telemetry, structural AST call edges & evolve critic gate
    prom_core::record_cache_telemetry(&gain_p, 2000, 1500);
    assert!((prom_core::load_token_gain(&gain_p).kv_cache_hit_pct() - 75.0).abs() < 1e-6);

    let call_dir = dir.join("call_graph");
    std::fs::create_dir_all(&call_dir).unwrap();
    std::fs::write(
        call_dir.join("demo.rs"),
        "fn helper(x: i32) -> i32 { x + 1 }\nfn caller_a() -> i32 { helper(41) }\n",
    )
    .unwrap();
    let edges = prom_core::find_call_edges(&call_dir, "helper", 10);
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].caller, "caller_a");

    let ev = prom_core::evolve_review_and_gate(&c_dir, &verd_p, &ss_p);
    assert!(ev.total_verdicts >= 1);

    // 15. Wave 12: UTF-8 boundary-safe truncate + synced atomic_write_bytes + stale tmp cleanup
    let utf8 = "café🦀";
    assert_eq!(prom_core::truncate_utf8(utf8, 4), "caf");
    assert_eq!(prom_core::truncate_utf8(utf8, 5), "café");
    assert_eq!(prom_core::truncate_utf8(utf8, 8), "café");
    let aw_path = dir.join("atomic_sync.txt");
    prom_core::atomic_write_bytes(&aw_path, b"synced_ok").unwrap();
    assert_eq!(std::fs::read_to_string(&aw_path).unwrap(), "synced_ok");
    std::fs::write(dir.join(".ghost.123.tmp"), b"stale").unwrap();
    assert_eq!(prom_core::cleanup_stale_tmp_files(&dir, 0), 1);

    // 16. Wave 13: atomic fg_lock dead-PID reclamation
    let fg_p = prom_core::prom_fg_lock_path();
    let _ = std::fs::write(&fg_p, "99999999\ndead_owner\n");
    assert!(prom_core::try_acquire_fg_lock("wave13_test"));
    prom_core::release_fg_lock();

    // 17. Wave 14: safe_clamp invariant & read_file_slice NUL binary guard
    assert_eq!(prom_core::safe_clamp(50, 28, 12), 12);
    let bin_p = dir.join("blob.bin");
    std::fs::write(&bin_p, b"ELF\x00\x01\x02\x03").unwrap();
    assert!(prom_core::read_file_slice("blob.bin", &dir, 1024).is_err());

    // 18. Wave 15: resolve_gguf_shards UTF-8 boundary safety + read_gguf_layout corrupt guard
    let utf_gguf = dir.join("modèle-é-of-00004.gguf");
    std::fs::write(&utf_gguf, b"NOT_GGUF").unwrap();
    assert_eq!(prom_core::resolve_gguf_shards(&utf_gguf).len(), 1);
    assert_eq!(prom_core::read_gguf_layout(&utf_gguf).shards, 1);

    // 19. Wave 17: atomic_write_bytes_with_mode enforces private 0600 permissions
    let priv_p = dir.join("vault_secret.json");
    prom_core::atomic_write_bytes_with_mode(&priv_p, b"{\"secret\":1}", Some(0o600)).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&priv_p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    // 20. Wave 18: URL credential scrub & @.env inline secret expansion guard
    assert_eq!(
        prom_core::scrub_url_credentials("https://alice:hunter2@nano-gpt.com/api/v1"),
        "https://alice:[REDACTED]@nano-gpt.com/api/v1"
    );
    std::fs::write(dir.join(".env"), "TOKEN=top_secret_value\n").unwrap();
    assert!(prom_core::read_file_slice(".env", &dir, 1024).is_err());
    let (exp_prompt, attached) = prom_core::expand_at_files("inspect @.env", &dir, 1024);
    assert!(attached.is_empty());
    assert!(!exp_prompt.contains("top_secret_value"));

    // 21. Wave 19: repomap cyclic symlink guard & save_macro traversal guard
    #[cfg(unix)]
    {
        let sym_dir = dir.join("sym_repo");
        std::fs::create_dir_all(&sym_dir).unwrap();
        std::fs::write(sym_dir.join("ok.rs"), "pub fn ping() -> u8 { 1 }\n").unwrap();
        let _ = std::os::unix::fs::symlink(&sym_dir, sym_dir.join("self_loop"));
        let rm = prom_core::build_pagerank_repomap(&sym_dir, 1000);
        assert!(rm.contains("ok.rs"));
    }
    let bad_macro = prom_core::MacroSpec {
        name: "..".into(),
        description: "invalid".into(),
        hotkey: None,
        steps: vec![],
    };
    assert!(prom_core::save_macro(&dir, &bad_macro).is_err());

    // 22. Wave 20: load_session traversal rejection & KG self-referential edge guard
    assert!(prom_core::load_session(&dir, "../../etc/passwd").is_err());
    let kg_p = dir.join("kg_wave20.db");
    assert!(prom_core::kg_add_edge(&kg_p, "loop_node", "loop_node", "prerequisite").is_err());

    // 23. Wave 22: extract_document_text credential block & UndoStack symlink guard
    assert!(prom_core::extract_document_text(&dir.join(".env"), 1024).is_err());
    #[cfg(unix)]
    {
        let mut us = prom_core::UndoStack::default();
        let real_f = dir.join("undo_target.txt");
        let vic_f = dir.join("victim.txt");
        std::fs::write(&real_f, "v1").unwrap();
        std::fs::write(&vic_f, "untouched").unwrap();
        us.capture(&real_f, "edit");
        std::fs::remove_file(&real_f).unwrap();
        std::os::unix::fs::symlink(&vic_f, &real_f).unwrap();
        assert!(us.restore_last().is_err());
        assert_eq!(std::fs::read_to_string(&vic_f).unwrap(), "untouched");
    }

    // 24. Wave 23: sandbox env/credential masking, hardened shell policy, ConvVars control sanitization, hook timeout
    std::fs::write(dir.join(".env.production"), "PROD_KEY=secret\n").unwrap();
    std::fs::write(dir.join(".env.example"), "PROD_KEY=changeme\n").unwrap();
    let bwrap_argv = prom_core::build_bwrap_args(&["ls"], &dir, true);
    let bwrap_joined = bwrap_argv.join(" ");
    assert!(bwrap_joined.contains(".env.production"));
    assert!(!bwrap_joined.contains(".env.example"));
    let ctr_argv = prom_core::build_container_args("docker", "ls", &dir, true);
    let ctr_joined = ctr_argv.join(" ");
    assert!(ctr_joined.contains("/dev/null:/workspace/.env.production:ro"));
    assert!(!ctr_joined.contains("/dev/null:/workspace/.env.example:ro"));

    assert!(matches!(
        prom_core::classify_shell_command("ls -la > /tmp/out.txt", prom_core::AutonomyMode::Cautious),
        prom_core::ShellRisk::NeedsApproval(_)
    ));
    assert!(matches!(
        prom_core::classify_shell_command("echo $'\\x2fbin\\x2fsh'", prom_core::AutonomyMode::Cautious),
        prom_core::ShellRisk::NeedsApproval(_)
    ));
    assert!(matches!(
        prom_core::classify_shell_command("git -c core.sshCommand=id status", prom_core::AutonomyMode::Cautious),
        prom_core::ShellRisk::NeedsApproval(_)
    ));
    assert!(matches!(
        prom_core::classify_shell_command("env sh -c id", prom_core::AutonomyMode::Cautious),
        prom_core::ShellRisk::NeedsApproval(_)
    ));

    let mut vars = prom_core::ConvVars::default();
    assert!(vars.set("BAD", "abc\0def").is_err());
    let (_, clean_v) = vars.set("CLEAN", "hello\x1bworld\u{202e}!").unwrap();
    assert_eq!(clean_v, "helloworld!");

    let hook_dir = dir.join("hook_ws");
    std::fs::create_dir_all(hook_dir.join(".prometheus")).unwrap();
    std::fs::write(
        hook_dir.join(".prometheus/hooks.json"),
        r#"{"pre_tool":["sleep 5"],"post_tool":[]}"#,
    )
    .unwrap();
    // Bounded timeout kills sleeping hook cleanly instead of hanging.
    let hook_err = {
        unsafe { std::env::set_var("PROM_HOOK_TIMEOUT_SECS", "1"); }
        let res = prom_core::run_lifecycle_hook("pre_tool", "bash", "ls", &hook_dir);
        unsafe { std::env::remove_var("PROM_HOOK_TIMEOUT_SECS"); }
        res
    };
    assert!(hook_err.is_err() && hook_err.unwrap_err().to_string().contains("timed out"));

    // 25. Wave 24: private 0o600 session/undo saves & NaN/negative remote pricing sanitization
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let sess_dir = dir.join("priv_sessions");
        let rec = prom_core::SessionRecord {
            id: "priv1".into(),
            title: "Priv".into(),
            created_ts: 1,
            updated_ts: 2,
            mode: "cautious".into(),
            model: "local".into(),
            cwd: dir.display().to_string(),
            vars: Default::default(),
            pins: vec![],
            plan: vec![],
            messages: vec![],
        };
        let sp = prom_core::save_session(&sess_dir, &rec).unwrap();
        let mode = std::fs::metadata(&sp).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let u_path = dir.join("priv_undo.json");
        let u_stack = prom_core::UndoStack::default();
        u_stack.save_to_file(&u_path).unwrap();
        let u_mode = std::fs::metadata(&u_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(u_mode, 0o600);
    }
    let bad_payload: serde_json::Value = serde_json::from_str(
        r#"{"models":[
            {"id":"bad-neg","pricing":{"prompt":-1.0,"completion":-2.0}},
            {"id":"bad-nan","pricing":{"prompt":"NaN","completion":"Infinity"}},
            {"id":"good-cheap","pricing":{"prompt":0.10,"completion":0.20}}
        ]}"#,
    )
    .unwrap();
    let ranked = prom_core::parse_nanogpt_models_payload(&bad_payload, "", false, 10);
    assert_eq!(ranked[0].id, "good-cheap");
    assert!(ranked[1].combined_price().is_none());
    assert!(ranked[2].combined_price().is_none());

    // 26. Wave 25: vault scrypt parameter DoS guard rejects extreme n/r/p headers
    let dos_hdr = br#"{"salt":"AAAA","iv":"BBBB","n":1073741824,"r":64,"p":16}"#;
    let mut dos_blob = Vec::new();
    dos_blob.extend_from_slice(prom_core::VAULT_MAGIC);
    dos_blob.extend_from_slice(&(dos_hdr.len() as u32).to_be_bytes());
    dos_blob.extend_from_slice(dos_hdr);
    dos_blob.extend_from_slice(&[0u8; 48]);
    assert!(prom_core::decrypt_vault_bytes(&dos_blob, "pass").is_err());

    // 27. Wave 26: note slug traversal rejection, KG NaN clamp & empty slug guard, GGUF oversized string skip guard
    assert!(prom_core::validate_note_slug("../escape").is_err());
    assert!(prom_core::validate_note_slug("a/b").is_err());
    assert!(prom_core::validate_note_slug("valid-slug_1").is_ok());
    assert!(prom_core::kg_upsert_concept(&kg_p, "", "Empty", "gen", f64::NAN, f64::INFINITY).is_err());
    prom_core::kg_upsert_concept(&kg_p, "nan_safe", "NaN Safe", "gen", f64::NAN, f64::INFINITY).unwrap();
    let probe_nan = prom_core::kg_probe_topic(&kg_p, "nan_safe").unwrap().target.unwrap();
    assert!(probe_nan.mastery.is_finite() && probe_nan.confidence.is_finite());

    // 28. Wave 27: OSC-8 terminal escape sanitization & strict local consolidation host check
    let inj_link = prom_core::term_link("lbl\x1b]52;c;evil\x07", "https://example.com/\x1b[2J", Some(true));
    assert!(!inj_link.contains('\x07'));
    assert!(!inj_link.contains("\x1b[2J"));
    assert!(!inj_link.contains("\x1b]52"));
    assert!(prom_core::is_local_endpoint_url("http://127.0.0.1:8080/v1"));
    assert!(prom_core::is_local_endpoint_url("http://[::1]:8080/v1"));
    assert!(!prom_core::is_local_endpoint_url("http://localhost.evil.com/v1"));
    assert!(!prom_core::is_local_endpoint_url("http://127.0.0.1.nip.io/v1"));
    assert!(!prom_core::is_local_endpoint_url("http://localhost@evil.com/v1"));

    // 29. Wave 28: query `@` preservation in scrub_url_credentials, repomap external-hint rejection, & secret lesson filtering
    assert_eq!(
        prom_core::scrub_url_credentials("https://nano-gpt.com?email=alice@example.com"),
        "https://nano-gpt.com?email=alice@example.com"
    );
    assert_eq!(
        prom_core::scrub_url_credentials("https://bob:pw@nano-gpt.com?email=alice@example.com"),
        "https://bob:[REDACTED]@nano-gpt.com?email=alice@example.com"
    );
    assert!(prom_core::find_symbol_span(&dir, Some("/etc/passwd"), "root", 5).is_empty());
    let plan = prom_core::parse_consolidation_plan(
        r#"{"lesson_candidates":[
            {"lesson":"Use bounded atomic writes ghp_1234567890abcdefghij","source_ids":[]},
            {"lesson":"Always verify clippy after edits","source_ids":[]}
        ],"memory_merges":[]}"#,
    )
    .unwrap();
    let rep = prom_core::apply_consolidation_plan(&dir.join("m28.db"), &dir, &[], &[], &plan, true, false).unwrap();
    assert_eq!(rep.proposed_lessons, vec!["Always verify clippy after edits".to_string()]);

    // 30. Wave 29: Bicentennial 200+ milestone grade & verdict control-char scrubbing
    let bic = prom_core::StoneStats {
        corpora: vec![],
        altar_pending: 0,
        altar_sacrificed: 200,
        altar_skipped: 0,
        altar_total: 200,
        lifetime_sacrificed: 200,
        gain: Default::default(),
    };
    assert!(bic.milestone_grade().contains("Bicentennial 200+"));
    let v_p = dir.join("verdicts_w29.jsonl");
    prom_core::record_verdict(&v_p, true, "t\x1b[2J", "ok\x07\nline");
    let raw_v = std::fs::read_to_string(&v_p).unwrap();
    assert!(!raw_v.contains('\x1b') && !raw_v.contains('\x07'));

    // 31. Model x Harness comparison ledger & external baseline registry
    let bl_p = dir.join("ext_baselines.json");
    assert_eq!(
        prom_core::canonical_model_family("TEE/qwen4-35b-a3b-uncensored"),
        "qwen4-35b-a3b"
    );
    assert_eq!(
        prom_core::canonical_model_family("Swift-Qwen4-35B-A3B-UD-IQ4_XS.gguf"),
        "swift-qwen4-35b-a3b"
    );
    let bad_bl = prom_core::ExternalBaseline {
        model_id: "TEE/qwen4-35b-a3b-uncensored".into(),
        canonical_family: String::new(),
        external_harness: "OpenHands".into(),
        benchmark: "LiveCodeBench".into(),
        score_pct: f64::NAN,
        avg_cost_usd: None,
        tok_per_s: None,
        source: "ref".into(),
        notes: String::new(),
        updated_at: 1,
    };
    assert!(prom_core::upsert_external_baseline(&bl_p, bad_bl).is_err());
    prom_core::upsert_external_baseline(
        &bl_p,
        prom_core::ExternalBaseline {
            model_id: "TEE/qwen4-35b-a3b-uncensored".into(),
            canonical_family: String::new(),
            external_harness: "OpenHands".into(),
            benchmark: "SWE-bench Verified".into(),
            score_pct: 61.5,
            avg_cost_usd: Some(0.12),
            tok_per_s: Some(48.6),
            source: "public-report".into(),
            notes: String::new(),
            updated_at: 1,
        },
    )
    .unwrap();
    let loaded_bl = prom_core::load_external_baselines(&bl_p);
    assert!(!prom_core::match_external_baselines(&loaded_bl, "Swift-Qwen4-35B-A3B-UD-IQ4_XS").is_empty());
    let eval_rows = vec![
        prom_core::ModelEvalRunRecord {
            ts: 1,
            model: "TEE/qwen4-35b-a3b-uncensored".into(),
            mode: "raw".into(),
            is_remote: true,
            solved: 1,
            total: 3,
            pass_pct: 33.3,
            avg_steps: 1.0,
            avg_ttft_ms: 400.0,
            avg_tok_per_s: 45.0,
            prompt_tokens: 1000,
            cached_tokens: 0,
            cache_hit_pct: 0.0,
            est_cost_usd: 0.001,
            wall_ms: 500.0,
            ..Default::default()
        },
        prom_core::ModelEvalRunRecord {
            ts: 2,
            model: "TEE/qwen4-35b-a3b-uncensored".into(),
            mode: "harness".into(),
            is_remote: true,
            solved: 3,
            total: 3,
            pass_pct: 100.0,
            avg_steps: 2.3,
            avg_ttft_ms: 350.0,
            avg_tok_per_s: 48.0,
            prompt_tokens: 2000,
            cached_tokens: 1500,
            cache_hit_pct: 75.0,
            est_cost_usd: 0.002,
            wall_ms: 900.0,
            avg_infer_tok_per_s: 75.6,
            think_tokens: 120,
            spec_accept_pct: 48.0,
            ..Default::default()
        },
    ];
    let tbl = prom_core::format_eval_comparison_table(&eval_rows, &loaded_bl);
    assert!(tbl.contains("+66.7%"));
    assert!(tbl.contains("75.6"));
    assert!(tbl.contains("48%"));
    assert!(tbl.contains("OpenHands/SWE-bench Verified 61.5%"));
    // Legacy ModelEvalRunRecord JSONL line without new telemetry fields still deserializes cleanly
    let legacy_json = r#"{"ts":9,"model":"m","mode":"harness","is_remote":false,"solved":1,"total":1,"pass_pct":100.0,"avg_steps":1.0,"avg_ttft_ms":10.0,"avg_tok_per_s":20.0,"prompt_tokens":10,"cached_tokens":0,"cache_hit_pct":0.0,"est_cost_usd":0.0,"wall_ms":50.0}"#;
    let legacy_rec: prom_core::ModelEvalRunRecord = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(legacy_rec.avg_infer_tok_per_s, 0.0);
    assert_eq!(legacy_rec.think_tokens, 0);

    // Section 32: Failure-driven semantic Stone gap ranker (consensus + failure-resonance + Altar dedup)
    let commits_p = dir.join("mini_commits.jsonl");
    let lines = [
        r#"{"repo":"repo/a","sha":"sha1","date":"2026-12-20","subject":"fix(agent): guard timeout backoff on hanging stream (#12)","body_snippet":"timeout retry guard","buckets":["recovery_retries"]}"#,
        r#"{"repo":"repo/b","sha":"sha2","date":"2026-12-21","subject":"fix: guard timeout backoff on hanging stream (#99)","body_snippet":"same fix independently","buckets":["recovery_retries"]}"#,
        r#"{"repo":"repo/c","sha":"sha3","date":"2026-12-22","subject":"feat: add timeout backoff hanging stream","body_snippet":"consensus #3","buckets":["eval_benchmark"]}"#,
        r#"{"repo":"repo/d","sha":"sha4","date":"2026-12-23","subject":"chore: already done tweak","body_snippet":"misc","buckets":[]}"#,
    ];
    std::fs::write(&commits_p, lines.join("\n")).unwrap();
    let altar_p = dir.join("altar.json");
    prom_core::add_altar_sacrifice(&altar_p, "Already done tweak", "repo/d", "sha4", "").unwrap();
    let verdicts_p = dir.join("verdicts.jsonl");
    prom_core::record_verdict(&verdicts_p, false, "bg_cmd", "timed out waiting");
    let evals_p = dir.join("evals_empty.jsonl");
    let corpus = [prom_core::StoneCorpusInfo {
        name: "mini".into(),
        repos: 4,
        commits: 4,
        path: commits_p.clone(),
    }];
    let gaps = prom_core::rank_stone_gaps_in_corpora(&corpus, &altar_p, &verdicts_p, &evals_p, "", 5);
    assert_eq!(gaps.len(), 1);
    assert_eq!(gaps[0].consensus_repos, 3);
    assert!(gaps[0].matched_failures.contains(&"timeout".to_string()));

    // Non-UTF-8 text files decode cleanly via lossy UTF-8 fallback (Stone #1)
    let latin1_p = dir.join("latin1_log.txt");
    std::fs::write(&latin1_p, b"line1\ncaf\xe9 \xff ok\n").unwrap();
    let (_lbl, txt) = prom_core::read_file_slice("latin1_log.txt", &dir, 1024).unwrap();
    assert!(txt.contains("line1") && txt.contains("ok"));

    // Unified TTS language, voice prefix, and truncation helpers
    assert_eq!(prom_core::detect_speech_lang("Bonjour, c'est un test."), "fr");
    assert_eq!(prom_core::detect_speech_lang("Switch workspace and open browser."), "en");
    let (v_hint, v_body) = prom_core::parse_speak_input("female: Hello world", None);
    assert_eq!(v_hint.as_deref(), Some("af_kore"));
    assert_eq!(v_body, "Hello world");
    let (clipped, trunc) = prom_core::sanitize_tts_text(&"word ".repeat(700));
    assert!(trunc && clipped.len() <= prom_core::MAX_SPEAK_CHARS);

    let _ = std::fs::remove_dir_all(&dir);
}
