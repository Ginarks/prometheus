use prom_3d::png_enc::encode_rgb_png;
use prom_cua::{
    BackendCapabilities, CuaAction, CuaSafetyPolicy, DisplaySession, annotate_png_with_som_grid,
    build_input_commands, cua_brain_presets, detect_capabilities, draw_som_grid, execute_cua_action,
    validate_action_safety,
};

#[test]
fn som_grid_draws_anchors_and_annotates_png() {
    let w = 320u32;
    let h = 200u32;
    let mut rgb = vec![40u8; (w * h * 3) as usize];
    let anchors = draw_som_grid(&mut rgb, w, h, 4, 3);
    assert_eq!(anchors.len(), 12);
    assert_eq!(anchors[0].0, "A1");
    assert_eq!(anchors[11].0, "D3");
    assert!(rgb.as_chunks::<3>().0.contains(&[255, 224, 64]));

    let tmp = std::env::temp_dir().join("prom_cua_som_test");
    let _ = std::fs::create_dir_all(&tmp);
    let in_p = tmp.join("raw.png");
    let out_p = tmp.join("grid.png");
    std::fs::write(&in_p, encode_rgb_png(w, h, &rgb)).unwrap();
    let (a2, b64) = annotate_png_with_som_grid(&in_p, &out_p, 4, 3).unwrap();
    assert_eq!(a2.len(), 12);
    assert!(!b64.is_empty());
    assert!(out_p.exists());
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn cua_safety_policy_and_input_command_builders() {
    let rm_act = CuaAction::Type {
        text: "sudo rm -rf /".into(),
    };
    assert!(validate_action_safety(&rm_act, CuaSafetyPolicy::AllowInput).is_err());

    let click = CuaAction::Click {
        x: 100,
        y: 200,
        button: "left".into(),
    };
    assert!(validate_action_safety(&click, CuaSafetyPolicy::ReadOnly).is_err());
    let res = execute_cua_action(&click, CuaSafetyPolicy::DryRun).unwrap();
    assert_eq!(res["dry_run"], true);

    let mock_wayland = BackendCapabilities {
        session: DisplaySession::WaylandHyprland,
        capture_tool: Some("grim".into()),
        window_tool: Some("hyprctl".into()),
        input_tool: Some("ydotool".into()),
        can_capture: true,
        can_inject_input: true,
        missing_hints: vec![],
    };
    let cmds = build_input_commands(&click, &mock_wayland).unwrap();
    assert_eq!(cmds[0].0, "hyprctl");
    assert_eq!(cmds[1].0, "ydotool");

    let launch_url = CuaAction::Launch {
        target: "https://weather.com".into(),
    };
    let lcmds = build_input_commands(&launch_url, &mock_wayland).unwrap();
    assert_eq!(lcmds[0].0, "xdg-open");
    assert_eq!(lcmds[0].1[0], "https://weather.com");
    assert!(validate_action_safety(&CuaAction::Launch { target: "firefox; rm -rf /".into() }, CuaSafetyPolicy::AllowInput).is_err());
    assert!(validate_action_safety(&CuaAction::Click { x: -5, y: 10, button: "left".into() }, CuaSafetyPolicy::AllowInput).is_err());
    assert!(validate_action_safety(&CuaAction::Drag { x1: 10, y1: 10, x2: 99999, y2: 20 }, CuaSafetyPolicy::AllowInput).is_err());
    assert!(validate_action_safety(&CuaAction::Wait { ms: 60_000 }, CuaSafetyPolicy::AllowInput).is_err());
    assert!(validate_action_safety(&CuaAction::Type { text: "bad\0nul".into() }, CuaSafetyPolicy::AllowInput).is_err());
    assert!(validate_action_safety(&CuaAction::Type { text: "a".repeat(5000) }, CuaSafetyPolicy::AllowInput).is_err());
    assert!(validate_action_safety(&CuaAction::FocusWindow { target: " ".into() }, CuaSafetyPolicy::AllowInput).is_err());

    // Wave 25: Launch shell/path/file:// scheme guards, Key flag rejection, & Type `--` separation
    assert!(validate_action_safety(&CuaAction::Launch { target: "sh -c id".into() }, CuaSafetyPolicy::AllowInput).is_err());
    assert!(validate_action_safety(&CuaAction::Launch { target: "/usr/bin/python3".into() }, CuaSafetyPolicy::AllowInput).is_err());
    assert!(validate_action_safety(&CuaAction::Launch { target: "file:///etc/passwd".into() }, CuaSafetyPolicy::AllowInput).is_err());
    assert!(validate_action_safety(&CuaAction::Launch { target: "chromium file:///etc/passwd".into() }, CuaSafetyPolicy::AllowInput).is_err());
    assert!(validate_action_safety(&CuaAction::Launch { target: "chromium https://duckduckgo.com/?q=weather".into() }, CuaSafetyPolicy::AllowInput).is_ok());
    let (chr_bin, chr_args) =
        prom_cua::resolve_launch_target("chromium https://duckduckgo.com/?q=weather").unwrap();
    assert_eq!(chr_bin, "chromium");
    assert_eq!(chr_args, vec!["https://duckduckgo.com/?q=weather"]);
    assert!(validate_action_safety(&CuaAction::Key { combo: "--help".into() }, CuaSafetyPolicy::AllowInput).is_err());
    let tcmds = build_input_commands(&CuaAction::Type { text: "--flag".into() }, &mock_wayland).unwrap();
    assert_eq!(tcmds[0].1, vec!["type", "--", "--flag"]);
    let (browser_bin, browser_args) =
        prom_cua::resolve_launch_target("web browser").expect("should resolve browser alias");
    assert!(!browser_bin.is_empty());
    assert!(browser_bin != "xdg-open" || browser_args.len() == 1);

    // Hyprland 0.57+ Lua vs classic dispatcher args & .desktop parser
    assert_eq!(
        prom_cua::build_hypr_focus_args("KeePassXC", true),
        vec!["dispatch", "hl.dsp.focus({ window = \"title:KeePassXC\" })"]
    );
    assert_eq!(
        prom_cua::build_hypr_focus_args("firefox", false),
        vec!["dispatch", "focuswindow", "title:firefox"]
    );
    assert_eq!(
        prom_cua::build_hypr_workspace_args("workspace 3", true),
        vec!["dispatch", "hl.dsp.focus({ workspace = 3 })"]
    );
    assert_eq!(
        prom_cua::build_hypr_workspace_args("next", false),
        vec!["dispatch", "workspace", "e+1"]
    );
    let mock_clients = serde_json::json!([
        { "address": "0x111", "class": "firefox", "initialClass": "firefox", "title": "YouTube", "initialTitle": "Mozilla Firefox", "workspace": { "id": 1 }, "focusHistoryID": 2 },
        { "address": "0x222", "class": "kitty", "initialClass": "kitty", "title": "prom cockpit", "initialTitle": "kitty", "workspace": { "id": 3 }, "focusHistoryID": 1 }
    ]);
    assert_eq!(
        prom_cua::resolve_hypr_focus_plan("firefox", true, Some(&mock_clients)),
        vec![
            vec!["dispatch", "hl.dsp.focus({ workspace = 1 })"],
            vec!["dispatch", "hl.dsp.focus({ window = \"address:0x111\" })"],
        ]
    );
    assert_eq!(
        prom_cua::resolve_hypr_focus_plan("cockpit", false, Some(&mock_clients)),
        vec![
            vec!["dispatch", "workspace", "3"],
            vec!["dispatch", "focuswindow", "address:0x222"],
        ]
    );
    assert_eq!(
        prom_cua::resolve_hypr_focus_plan(
            "class=\"firefox\" title=\"YouTube\"",
            true,
            Some(&mock_clients)
        ),
        vec![
            vec!["dispatch", "hl.dsp.focus({ workspace = 1 })"],
            vec!["dispatch", "hl.dsp.focus({ window = \"address:0x111\" })"],
        ]
    );
    assert_eq!(
        prom_cua::build_hypr_move_args(120, 340, true),
        vec!["dispatch", "hl.dsp.cursor.move({ x = 120, y = 340 })"]
    );
    let parsed_kp = prom_cua::parse_desktop_entry(
        "[Desktop Entry]\nType=Application\nName=KeePassXC\nGenericName=Password Manager\nExec=/usr/bin/keepassxc %f\n",
    )
    .expect("should parse KeePassXC .desktop entry");
    assert_eq!(parsed_kp.exec, "keepassxc");
    assert_eq!(parsed_kp.generic, "Password Manager");
}

#[test]
fn cua_brain_presets_include_dory_and_vl() {
    let presets = cua_brain_presets();
    assert!(presets.iter().any(|p| p.name == "dory-fast-dom"));
    assert!(presets.iter().any(|p| p.name == "qwen3-vl-local"));
    let _caps = detect_capabilities();

    // Wave 22: atomic OSD status write cleans temp and populates JSON
    prom_cua::osd::write_osd_status(&prom_cua::osd::OsdStatus {
        ts_ms: prom_cua::osd::now_unix_ms(),
        mode: "online".into(),
        model: "mock".into(),
        cua_policy: "dry-run".into(),
        activity: "idle".into(),
        tok_per_s: 0.0,
        active_workers: 0,
    });
    assert!(std::path::Path::new(prom_cua::osd::DEFAULT_OSD_STATUS_PATH).is_file());
}

#[test]
fn ui_ipc_snapshot_socket_and_wgpu_cockpit_frame() {
    use std::sync::{Arc, Mutex};
    use prom_cua::{
        UiAction, UiIpcRequest, UiIpcServer, UiNode, UiNodeKind, UiSnapshot, read_ui_snapshot_from,
        render_cockpit_frame_rgb, request_ui_ipc, write_ui_snapshot_to,
    };

    let tmp = std::env::temp_dir().join(format!("prom_cua_ui_ipc_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let snap = UiSnapshot {
        ts_ms: 1,
        surface: "wgpu-cockpit".into(),
        width: 320,
        height: 200,
        layout: "split".into(),
        model: "local".into(),
        active_tab: "Models".into(),
        activity: "idle".into(),
        nodes: vec![
            UiNode {
                id: "pane.main".into(),
                kind: UiNodeKind::Pane,
                label: "Main".into(),
                bounds: [0, 0, 150, 200],
                value: Some("ready".into()),
                focused: true,
                enabled: true,
                actions: vec!["focus".into()],
            },
            UiNode {
                id: "tab.models".into(),
                kind: UiNodeKind::Tab,
                label: "3D".into(),
                bounds: [152, 0, 168, 30],
                value: None,
                focused: false,
                enabled: true,
                actions: vec!["activate".into()],
            },
            UiNode {
                id: "viewport.3d".into(),
                kind: UiNodeKind::Viewport3d,
                label: "World Viewport".into(),
                bounds: [152, 32, 168, 168],
                value: Some("shader=default;yaw=30.0;pitch=25.0;zoom=1.00".into()),
                focused: false,
                enabled: true,
                actions: vec!["orbit".into(), "set_shader".into()],
            },
        ],
    };

    let snap_path = tmp.join("ui_snap.json");
    write_ui_snapshot_to(&snap_path, &snap);
    let loaded = read_ui_snapshot_from(&snap_path).unwrap();
    assert_eq!(loaded.nodes.len(), 3);

    let sock_path = tmp.join("ui.sock");
    let shared = Arc::new(Mutex::new(snap));
    let _srv = UiIpcServer::bind(&sock_path, shared).unwrap();

    let got = request_ui_ipc(&sock_path, &UiIpcRequest::GetSnapshot).unwrap();
    assert!(got.ok);
    assert_eq!(got.snapshot.active_tab, "Models");

    let r1 = request_ui_ipc(
        &sock_path,
        &UiIpcRequest::Dispatch {
            action: UiAction::Activate {
                id: "tab.models".into(),
            },
        },
    )
    .unwrap();
    assert!(r1.ok);
    assert_eq!(r1.snapshot.active_tab, "3D");

    let r2 = request_ui_ipc(
        &sock_path,
        &UiIpcRequest::Dispatch {
            action: UiAction::SetShader {
                id: "viewport.3d".into(),
                shader: "cyber".into(),
            },
        },
    )
    .unwrap();
    assert!(r2.ok);
    let vp_val = r2.snapshot.nodes[2].value.as_deref().unwrap_or("");
    assert!(vp_val.contains("shader=cyber"));

    let glb_path = tmp.join("cockpit_world.glb");
    prom_3d::generate_world_glb(&glb_path, "alpine", 7, 32.0, 24, 64, 0.05).unwrap();
    let doc = prom_3d::parse_glb(&glb_path).unwrap();
    let mut renderer = prom_render::HeadlessRenderer::new().unwrap();
    let rgb = render_cockpit_frame_rgb(&mut renderer, &r2.snapshot, Some(&doc)).unwrap();
    assert_eq!(rgb.len(), 320 * 200 * 3);
    // Verify 3D viewport center pixels were populated by Vulkan renderer (distinct from slate panel bg [30,41,59])
    let center_off = ((116 * 320 + 236) * 3) as usize;
    assert_ne!(&rgb[center_off..center_off + 3], &[30, 41, 59]);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn argus_observation_resolves_ui_and_window_bounds_and_change_detection() {
    use prom_cua::{
        ArgusEpisode, ArgusObservation, ArgusOverlayCue, ArgusWatcher, ArgusWindow, AtspiElement,
        UiNode, UiNodeKind, UiSnapshot, append_argus_episode, build_argus_prompt_context,
        compute_observation_hash, fingerprint_rgb_bytes, parse_hyprctl_cursorpos,
        read_recent_argus_episodes, resolve_target_bounds, write_argus_overlay_cue_to,
    };
    let ui = UiSnapshot {
        ts_ms: 100,
        surface: "prom-cockpit".into(),
        layout: "cockpit".into(),
        active_tab: "Viewport3d".into(),
        activity: "ready".into(),
        model: "local".into(),
        width: 1280,
        height: 720,
        nodes: vec![
            UiNode {
                id: "viewport.3d".into(),
                kind: UiNodeKind::Viewport3d,
                label: "Vulkan Viewport".into(),
                bounds: [320, 40, 960, 680],
                value: Some("shader=default".into()),
                focused: true,
                enabled: true,
                actions: vec!["set_shader".into()],
            },
        ],
    };
    let windows = vec![ArgusWindow {
        address: "0xdeadbeef".into(),
        class: "kitty".into(),
        title: "prometheus".into(),
        workspace: 1,
        at: [10, 20],
        size: [1000, 600],
        focused: true,
    }];
    let h1 = compute_observation_hash(Some(&ui), &windows);
    let mut ui2 = ui.clone();
    ui2.nodes[0].value = Some("shader=cyber".into());
    let h2 = compute_observation_hash(Some(&ui2), &windows);
    assert_ne!(h1, h2);

    let mut watcher = ArgusWatcher::new();
    assert!(watcher.check_hash(h1));
    assert!(!watcher.check_hash(h1));
    assert!(watcher.check_hash(h2));
    assert_eq!(watcher.polls, 3);
    assert_eq!(watcher.changes_seen, 2);

    let obs = ArgusObservation {
        ts_ms: 101,
        capabilities: detect_capabilities(),
        ui_socket: "/tmp/prom_ui.sock".into(),
        ui_snapshot: Some(ui),
        active_window: Some(windows[0].clone()),
        windows,
        atspi_elements: vec![AtspiElement {
            app: "firefox".into(),
            role: "push button".into(),
            name: "New Tab".into(),
            bounds: Some([120, 44, 32, 32]),
            focused: false,
        }],
        cursor: Some([500, 300]),
        state_hash: h1,
    };
    assert_eq!(resolve_target_bounds(&obs, "viewport.3d"), Some([320, 40, 960, 680]));
    assert_eq!(resolve_target_bounds(&obs, "New Tab"), Some([120, 44, 32, 32]));
    assert_eq!(resolve_target_bounds(&obs, "kitty"), Some([10, 20, 1000, 600]));

    let ctx = build_argus_prompt_context(&obs, "Switch viewport shader to cyber");
    assert!(ctx.contains("ARGUS WATCHER GOAL: Switch viewport shader to cyber"));
    assert!(ctx.contains("viewport.3d"));
    assert!(ctx.contains("kitty"));
    assert!(ctx.contains("New Tab"));

    // Builtin uinput keymaps + Hyprland send_shortcut encoder
    assert_eq!(prom_cua::uinput::map_ascii_to_uinput_key('A'), Some((30, true)));
    assert_eq!(prom_cua::uinput::map_ascii_to_uinput_key(' '), Some((57, false)));
    assert_eq!(
        prom_cua::build_hypr_shortcut_args("ctrl+shift+t"),
        vec![
            "dispatch",
            "hl.dsp.send_shortcut({ mods = \"CTRL SHIFT\", key = \"T\" })"
        ]
    );

    // Argus 18-scenario CUA benchmark scorer
    let scenarios = prom_cua::argus_bench_scenarios();
    assert_eq!(scenarios.len(), 18);
    let vim_steps = prom_cua::vimium::build_vimium_plan("focus_input", Some("weather"), true).unwrap();
    assert_eq!(vim_steps[0], prom_cua::vimium::VimiumStep::Key { combo: "Escape".into() });
    assert!(vim_steps.contains(&prom_cua::vimium::VimiumStep::Type { text: "gi".into() }));
    assert!(vim_steps.contains(&prom_cua::vimium::VimiumStep::Type { text: "weather".into() }));
    let follow_steps = prom_cua::vimium::build_vimium_plan("follow:DF", None, true).unwrap();
    assert_eq!(follow_steps, vec![prom_cua::vimium::VimiumStep::Type { text: "df".into() }]);
    let dry_vim = prom_cua::vimium::execute_vimium_command(
        "scroll_down",
        None,
        true,
        Some("firefox"),
        CuaSafetyPolicy::DryRun,
    )
    .unwrap();
    assert_eq!(dry_vim["dry_run"], true);
    let ok_case = prom_cua::score_argus_bench_case(
        &scenarios[0],
        2,
        &[
            r#"cua_act [ok]: {"action_json":{"action":"focus_window","target":"firefox"}}"#.into(),
            r#"cua_act [ok]: {"action_json":{"action":"key","combo":"space"}}"#.into(),
        ],
        "Playing video in Firefox.",
        120.0,
        40.0,
        90.0,
    );
    assert!(ok_case.passed && ok_case.duplicates == 0);
    let dup_case = prom_cua::score_argus_bench_case(
        &scenarios[0],
        4,
        &[
            r#"cua_act [ok]: {"action_json":{"action":"focus_window","target":"firefox"}}"#.into(),
            r#"cua_act [ok]: {"action_json":{"action":"key","combo":"space"}}"#.into(),
            r#"cua_act [ok]: {"action_json":{"action":"focus_window","target":"firefox"}}"#.into(),
            r#"cua_act [ok]: {"action_json":{"action":"key","combo":"space"}}"#.into(),
        ],
        "Paused it accidentally.",
        220.0,
        40.0,
        90.0,
    );
    assert!(!dup_case.passed && dup_case.duplicates == 2);
    let nav_weather = prom_cua::score_argus_bench_case(
        &scenarios[4],
        4,
        &[
            r#"cua_act [ok]: {"action_json":{"action":"focus_window","target":"chromium"}}"#.into(),
            r#"cua_act [ok]: {"action_json":{"action":"key","combo":"ctrl+l"}}"#.into(),
            r#"cua_act [ok]: {"action_json":{"action":"type","text":"https://duckduckgo.com/?q=weather"}}"#.into(),
            r#"cua_act [ok]: {"action_json":{"action":"key","combo":"Return"}}"#.into(),
        ],
        "Weather search opened in Chromium.",
        400.0,
        50.0,
        80.0,
    );
    assert!(nav_weather.passed && nav_weather.duplicates == 0);

    let tmp = std::env::temp_dir().join(format!("prom_argus_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let cue_path = tmp.join("overlay.json");
    write_argus_overlay_cue_to(
        &cue_path,
        &ArgusOverlayCue {
            ts_ms: 101,
            active: true,
            mode: "focus".into(),
            label: "Targeting viewport.3d".into(),
            bounds: Some([320, 40, 960, 680]),
            cursor: Some([500, 300]),
            action: Some("set_shader".into()),
        },
    );
    let raw = std::fs::read_to_string(&cue_path).unwrap();
    assert!(raw.contains("Targeting viewport.3d"));
    assert_eq!(parse_hyprctl_cursorpos("412, 289\n"), Some([412, 289]));
    assert_ne!(
        fingerprint_rgb_bytes(&[10, 20, 30, 40, 50, 60], 1),
        fingerprint_rgb_bytes(&[10, 20, 99, 40, 50, 60], 1)
    );
    let ep_path = tmp.join("episodes.jsonl");
    append_argus_episode(
        &ep_path,
        &ArgusEpisode {
            ts_ms: 102,
            active_window: Some("kitty".into()),
            active_tab: Some("Viewport3d".into()),
            goal: "Open Firefox".into(),
            outcome: "launched firefox".into(),
            actions: vec![r#"cua_act [ok]: {"action_json":{"action":"focus_window","target":"firefox"}}"#.into()],
        },
    );
    let rec = read_recent_argus_episodes(&ep_path, 5);
    assert_eq!(rec.len(), 1);
    assert_eq!(rec[0].outcome, "launched firefox");
    assert_eq!(rec[0].actions.len(), 1);
    let fast_nav = prom_cua::try_fast_argus_plan(&scenarios[0].observation, "Can you switch to Firefox?").unwrap();
    assert_eq!(fast_nav.0[0].0, "cua_act");
    let fast_back = prom_cua::try_fast_argus_plan(&scenarios[0].observation, "All right, let's go back.").unwrap();
    assert_eq!(fast_back.0[0].0, "vimium");
    assert_eq!(fast_back.0[0].1["command"], "back");
    let fast_search = prom_cua::try_fast_argus_plan(&scenarios[0].observation, "Okay, now can you look up for a new video?").unwrap();
    assert_eq!(fast_search.0[0].1["command"], "open:new video");
    assert!(prom_cua::try_fast_argus_plan(&scenarios[0].observation, "How are you?").is_none());
    assert!(prom_cua::try_fast_argus_plan(&obs, "All right, let's go back.").is_none());
    let _ = std::fs::remove_dir_all(&tmp);
}
