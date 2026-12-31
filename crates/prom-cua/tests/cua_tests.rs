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
