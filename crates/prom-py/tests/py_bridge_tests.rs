use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use _prom_rs::{
    audit_world_glb, build_placements, build_render_options, compose_scene_glb, conv_vars_expand,
    conv_vars_validate, evaluate_pose, generate_world_glb, linkify_paths, list_shaders,
    render_glb_rgb, render_world_4panel_png,
};
use serde_json::json;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "prom_py_test_{label}_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn push_f32s(buf: &mut Vec<u8>, vals: &[f32]) -> (usize, usize) {
    let off = buf.len();
    for v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let len = buf.len() - off;
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
    (off, len)
}

fn push_u16s(buf: &mut Vec<u8>, vals: &[u16]) -> (usize, usize) {
    let off = buf.len();
    for v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let len = buf.len() - off;
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
    (off, len)
}

fn write_test_actor_glb(path: &Path) {
    let mut bin = Vec::new();
    let positions: [f32; 9] = [0.0, 0.0, 0.0, 0.5, 1.7, 0.0, -0.5, 1.7, 0.0];
    let normals: [f32; 9] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let indices: [u16; 3] = [0, 1, 2];

    let (p_off, p_len) = push_f32s(&mut bin, &positions);
    let (n_off, n_len) = push_f32s(&mut bin, &normals);
    let (i_off, i_len) = push_u16s(&mut bin, &indices);

    let doc = json!({
        "asset": { "version": "2.0", "generator": "prom-py-test" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "HeroMesh", "mesh": 0 }],
        "meshes": [{
            "name": "Hero",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1 },
                "indices": 2
            }]
        }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": p_off, "byteLength": p_len },
            { "buffer": 0, "byteOffset": n_off, "byteLength": n_len },
            { "buffer": 0, "byteOffset": i_off, "byteLength": i_len }
        ],
        "accessors": [
            {
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [-0.5, 0.0, 0.0], "max": [0.5, 1.7, 0.0]
            },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR" }
        ],
        "buffers": [{ "byteLength": bin.len() }]
    });

    prom_3d::write_glb(path, &doc, &bin).expect("write test actor glb");
}

fn write_animated_glb(path: &Path) {
    let mut bin = Vec::new();
    let times: [f32; 2] = [0.0, 1.0];
    let translations: [f32; 6] = [0.0, 0.0, 0.0, 10.0, 4.0, -2.0];

    let (t_off, t_len) = push_f32s(&mut bin, &times);
    let (v_off, v_len) = push_f32s(&mut bin, &translations);

    let doc = json!({
        "asset": { "version": "2.0", "generator": "prom-py-test" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [
            { "name": "Root", "translation": [1.0, 2.0, 3.0], "children": [1] },
            { "name": "Child", "translation": [0.0, 0.0, 0.0] }
        ],
        "animations": [{
            "name": "Slide",
            "samplers": [{
                "input": 0,
                "output": 1,
                "interpolation": "LINEAR"
            }],
            "channels": [{
                "sampler": 0,
                "target": { "node": 1, "path": "translation" }
            }]
        }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
            { "buffer": 0, "byteOffset": v_off, "byteLength": v_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR" },
            { "bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3" }
        ],
        "buffers": [{ "byteLength": bin.len() }]
    });

    prom_3d::write_glb(path, &doc, &bin).expect("write animated glb");
}

#[test]
fn test_conv_vars_validate_rules() {
    assert_eq!(conv_vars_validate("hero"), (true, "HERO".to_string()));
    assert_eq!(conv_vars_validate(" $last_3d "), (true, "LAST_3D".to_string()));

    let (ok_empty, msg_empty) = conv_vars_validate("");
    assert!(!ok_empty);
    assert!(!msg_empty.is_empty());

    let (ok_bad, _) = conv_vars_validate("1BAD");
    assert!(!ok_bad);

    let (ok_path, msg_path) = conv_vars_validate("PATH");
    assert!(!ok_path);
    assert!(msg_path.contains("protected"));

    let (ok_prefix, _) = conv_vars_validate("OPENAI_FOO");
    assert!(!ok_prefix);

    let (ok_suffix, _) = conv_vars_validate("MY_SECRET");
    assert!(!ok_suffix);
}

#[test]
fn test_conv_vars_expand_and_denylist() {
    let mut vars = HashMap::new();
    vars.insert("hero".to_string(), "/tmp/hero.glb".to_string());
    vars.insert("WORLD".to_string(), "/tmp/island.glb".to_string());
    vars.insert("PATH".to_string(), "/evil/bin".to_string());
    vars.insert("API_KEY".to_string(), "leaked".to_string());

    let expanded = conv_vars_expand(
        &vars,
        "compose $HERO onto ${WORLD} keep $UNKNOWN and $PATH and $API_KEY",
    );
    assert_eq!(
        expanded,
        "compose /tmp/hero.glb onto /tmp/island.glb keep $UNKNOWN and $PATH and $API_KEY"
    );
}

#[test]
fn test_linkify_paths_modes() {
    let raw = "wrote /tmp/island_test.glb and /home/ginarks/a.png";
    assert_eq!(linkify_paths(raw, Some(false), false), raw);

    let linked_full = linkify_paths(raw, Some(true), false);
    assert!(linked_full.contains("\x1b]8;;file:///tmp/island_test.glb\x1b\\/tmp/island_test.glb\x1b]8;;\x1b\\"));

    let linked_base = linkify_paths(raw, Some(true), true);
    assert!(linked_base.contains("\x1b]8;;file:///tmp/island_test.glb\x1b\\island_test.glb\x1b]8;;\x1b\\"));
    assert!(linked_base.contains("\x1b]8;;file:///home/ginarks/a.png\x1b\\a.png\x1b]8;;\x1b\\"));
}

#[test]
fn test_generate_audit_and_compose_world_pipeline() {
    let tmp = TempDir::new("world_compose");
    let world_glb = tmp.join("island.glb");
    let actor_glb = tmp.join("hero.glb");
    let scene_glb = tmp.join("scene.glb");

    // 1. Generate procedural world GLB
    let meta = generate_world_glb(&world_glb, "island", 42, 32.0, 24, 64, 0.14)
        .expect("generate world glb");
    assert!(world_glb.is_file());
    assert!(world_glb.with_extension("world.json").is_file());
    assert_eq!(meta["biome"], "island");
    assert_eq!(meta["seed"], 42);

    // Invalid biome must fail cleanly
    assert!(generate_world_glb(&tmp.join("bad.glb"), "nonexistent_biome", 1, 16.0, 16, 64, 0.1).is_err());

    // 2. Audit standalone world GLB
    let audit = audit_world_glb(&world_glb).expect("audit world glb");
    assert!(audit.ok);
    assert_eq!(audit.kind, "world");
    assert_eq!(audit.grade, "WORLD");
    assert!(audit.tris > 0);
    assert!(audit.meshes >= 4);
    assert_eq!(audit.actors, 0);
    assert!(audit.actor_checks.is_empty());
    assert!(audit.bounds_m[0] > 0.0 && audit.bounds_m[2] > 0.0);

    // Missing file must fail cleanly
    assert!(audit_world_glb(&tmp.join("missing.glb")).is_err());

    // 3. Compose two actors onto terrain
    write_test_actor_glb(&actor_glb);
    let specs = vec![
        (
            "HeroA".to_string(),
            actor_glb.display().to_string(),
            0.0,
            0.0,
            45.0,
            1.0,
        ),
        (
            "HeroB".to_string(),
            actor_glb.display().to_string(),
            3.5,
            -2.0,
            180.0,
            1.1,
        ),
    ];
    let parsed = build_placements(&specs);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].name, "HeroA");
    assert_eq!(parsed[1].yaw_deg, 180.0);

    let comp_meta = compose_scene_glb(&world_glb, &specs, &scene_glb).expect("compose scene glb");
    assert!(scene_glb.is_file());
    assert!(scene_glb.with_extension("scene.json").is_file());
    assert_eq!(comp_meta["ok"], true);
    assert_eq!(comp_meta["actors"].as_array().map(|a| a.len()), Some(2));

    // 4. Audit composed scene GLB
    let comp_audit = audit_world_glb(&scene_glb).expect("audit composed scene");
    assert!(comp_audit.ok);
    assert_eq!(comp_audit.kind, "composed");
    assert_eq!(comp_audit.grade, "COMPOSED");
    assert_eq!(comp_audit.actors, 2);
    assert_eq!(comp_audit.actor_checks.len(), 2);
    assert_eq!(comp_audit.actor_checks[0].name, "HeroA");
    assert!(comp_audit.actor_checks[0].ground_delta_m.abs() < 0.01);
}

#[test]
fn test_evaluate_pose_interpolates_world_matrices() {
    let tmp = TempDir::new("pose");
    let anim_glb = tmp.join("anim.glb");
    write_animated_glb(&anim_glb);

    let mats0 = evaluate_pose(&anim_glb, 0, 0.0).expect("evaluate pose t=0");
    assert_eq!(mats0.len(), 2);
    // Column-major mat4 translation lives in indices 12, 13, 14
    assert!((mats0[0][12] - 1.0).abs() < 1e-4);
    assert!((mats0[0][13] - 2.0).abs() < 1e-4);
    assert!((mats0[0][14] - 3.0).abs() < 1e-4);
    assert!((mats0[1][12] - 1.0).abs() < 1e-4);
    assert!((mats0[1][13] - 2.0).abs() < 1e-4);
    assert!((mats0[1][14] - 3.0).abs() < 1e-4);

    let mats_mid = evaluate_pose(&anim_glb, 0, 0.5).expect("evaluate pose t=0.5");
    assert_eq!(mats_mid.len(), 2);
    // Root(1,2,3) + Child_lerp(5,2,-1) = (6,4,2)
    assert!((mats_mid[1][12] - 6.0).abs() < 1e-4);
    assert!((mats_mid[1][13] - 4.0).abs() < 1e-4);
    assert!((mats_mid[1][14] - 2.0).abs() < 1e-4);
}

#[test]
fn test_render_options_validation_and_shaders() {
    let opts = build_render_options(640, 480, "echo", 1.25, 0.7, 0.9).expect("valid render opts");
    assert_eq!(opts.width, 640);
    assert_eq!(opts.height, 480);
    assert_eq!(opts.shader, "echo");
    assert!((opts.time_s - 1.25).abs() < 1e-6);
    assert!((opts.audio_level - 0.7).abs() < 1e-6);
    assert!((opts.intensity - 0.9).abs() < 1e-6);

    assert!(build_render_options(0, 480, "default", 0.0, 0.5, 1.0).is_err());
    assert!(build_render_options(640, 0, "default", 0.0, 0.5, 1.0).is_err());
    assert!(build_render_options(8192, 640, "default", 0.0, 0.5, 1.0).is_err());
    assert!(build_render_options(640, 480, "default", f32::NAN, 0.5, 1.0).is_err());

    let shaders = list_shaders();
    assert_eq!(shaders.len(), 8);
    assert!(shaders.iter().any(|(name, id, _, custom)| name == "default" && *id == 0 && !custom));
    assert!(shaders.iter().any(|(name, id, _, custom)| name == "echo" && *id == 1 && !custom));
}

#[test]
fn test_render_glb_rgb_and_4panel_png() {
    let tmp = TempDir::new("render");
    let world_glb = tmp.join("island.glb");
    let out_png = tmp.join("island_4panel.png");
    generate_world_glb(&world_glb, "island", 7, 32.0, 24, 64, 0.14).expect("generate world");

    let opts = build_render_options(160, 120, "echo", 0.5, 0.65, 1.0).expect("valid opts");
    let rgb_res = render_glb_rgb(&world_glb, &opts).expect("render_glb_rgb");
    assert_eq!(rgb_res.width, 160);
    assert_eq!(rgb_res.height, 120);
    assert_eq!(rgb_res.rgb.len(), 160 * 120 * 3);
    assert_eq!(rgb_res.shader, "echo");
    assert!(!rgb_res.backend.is_empty());
    assert!(!rgb_res.adapter_name.is_empty());

    let opts4 = build_render_options(160, 120, "default", 0.0, 0.65, 1.0).expect("valid 4p opts");
    let png_res = render_world_4panel_png(&world_glb, &out_png, &opts4).expect("render 4panel png");
    assert_eq!(png_res.width, 160);
    assert_eq!(png_res.height, 120);
    assert!(out_png.is_file());
    let png_bytes = std::fs::read(&out_png).expect("read rendered png");
    assert!(png_bytes.len() > 64);
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");
}
