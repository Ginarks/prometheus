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
    assert!(validate_action_safety(&CuaAction::Key { combo: "--help".into() }, CuaSafetyPolicy::AllowInput).is_err());
    let tcmds = build_input_commands(&CuaAction::Type { text: "--flag".into() }, &mock_wayland).unwrap();
    assert_eq!(tcmds[0].1, vec!["type", "--", "--flag"]);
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
