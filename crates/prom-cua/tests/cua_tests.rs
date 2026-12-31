use prom_cua::{
    CuaAction, CuaSafetyPolicy, cua_brain_presets, detect_capabilities, draw_som_grid,
    execute_cua_action, validate_action_safety,
};

#[test]
fn som_grid_draws_anchors_and_labels() {
    let w = 320u32;
    let h = 200u32;
    let mut rgb = vec![40u8; (w * h * 3) as usize];
    let anchors = draw_som_grid(&mut rgb, w, h, 4, 3);
    assert_eq!(anchors.len(), 12);
    assert_eq!(anchors[0].0, "A1");
    assert_eq!(anchors[11].0, "D3");
    // Verify yellow bitmap label pixels were drawn inside cell A1
    assert!(rgb.as_chunks::<3>().0.contains(&[255, 224, 64]));
}

#[test]
fn cua_safety_policy_blocks_dangerous_inputs_and_readonly_clicks() {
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
}

#[test]
fn cua_brain_presets_include_dory_and_vl() {
    let presets = cua_brain_presets();
    assert!(presets.iter().any(|p| p.name == "dory-fast-dom"));
    assert!(presets.iter().any(|p| p.name == "qwen3-vl-local"));
    let _caps = detect_capabilities();
}
