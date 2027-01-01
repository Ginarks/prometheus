use std::path::PathBuf;

use glam::Mat4;
use prom_3d::pose::{compute_skin_matrices, evaluate_pose, load_clips, load_skins};
use prom_3d::{
    ActorPlacement, audit_world_glb, biomes, cleanup_kitty_shm_for_pid, compose_scene_glb,
    emit_kitty_shm, generate_world_glb, parse_glb, write_glb,
};
use serde_json::json;

#[test]
fn biomes_presets_complete() {
    let all = biomes();
    let names: Vec<&str> = all.iter().map(|b| b.name.as_str()).collect();
    for req in ["island", "temperate", "alpine", "desert", "volcanic", "forest", "cyber"] {
        assert!(names.contains(&req), "missing biome {req}");
    }
}

#[test]
fn world_gen_audit_and_compose_roundtrip() {
    let tmp = std::env::temp_dir().join("prom_3d_roundtrip_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let world_glb = tmp.join("island.glb");
    let meta = generate_world_glb(&world_glb, "island", 7, 40.0, 32, 128, 0.14).unwrap();
    assert_eq!(meta["biome"], "island");
    assert!(world_glb.with_extension("world.json").exists());

    let parsed = parse_glb(&world_glb).unwrap();
    assert_eq!(parsed.doc["nodes"][0]["name"], "Terrain");

    // Build a synthetic 1.8m cube actor GLB with skin + 2-keyframe animation
    let actor_glb = tmp.join("actor.glb");
    let actor_pos: Vec<f32> = vec![
        -0.3, 0.0, -0.3,  0.3, 0.0, -0.3,  0.3, 1.8, -0.3, -0.3, 1.8, -0.3,
        -0.3, 0.0,  0.3,  0.3, 0.0,  0.3,  0.3, 1.8,  0.3, -0.3, 1.8,  0.3,
    ];
    let actor_idx: Vec<u32> = vec![
        0, 1, 2, 0, 2, 3,
        4, 6, 5, 4, 7, 6,
        0, 4, 5, 0, 5, 1,
        3, 2, 6, 3, 6, 7,
    ];
    let times: [f32; 2] = [0.0, 1.0];
    let rots: [f32; 8] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.70710677, 0.0, 0.70710677];
    let ibm = Mat4::IDENTITY.to_cols_array();

    let mut bin: Vec<u8> = Vec::new();
    let push = |bin: &mut Vec<u8>, bytes: &[u8]| -> (usize, usize) {
        let off = bin.len();
        bin.extend_from_slice(bytes);
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        (off, bytes.len())
    };
    let (p_off, p_len) = push(&mut bin, bytemuck::cast_slice(&actor_pos));
    let (i_off, i_len) = push(&mut bin, bytemuck::cast_slice(&actor_idx));
    let (t_off, t_len) = push(&mut bin, bytemuck::cast_slice(&times));
    let (r_off, r_len) = push(&mut bin, bytemuck::cast_slice(&rots));
    let (m_off, m_len) = push(&mut bin, bytemuck::cast_slice(&ibm));

    let actor_doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0, 1] }],
        "nodes": [
            { "name": "MeshNode", "mesh": 0, "skin": 0 },
            { "name": "RootJoint", "rotation": [0.0, 0.0, 0.0, 1.0] }
        ],
        "skins": [{ "name": "Rig", "joints": [1], "inverseBindMatrices": 4 }],
        "animations": [{
            "name": "spin",
            "samplers": [{ "input": 2, "output": 3, "interpolation": "LINEAR" }],
            "channels": [{ "sampler": 0, "target": { "node": 1, "path": "rotation" } }]
        }],
        "meshes": [{
            "name": "Body",
            "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }]
        }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": p_off, "byteLength": p_len },
            { "buffer": 0, "byteOffset": i_off, "byteLength": i_len },
            { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
            { "buffer": 0, "byteOffset": r_off, "byteLength": r_len },
            { "buffer": 0, "byteOffset": m_off, "byteLength": m_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5125, "count": 24, "type": "SCALAR" },
            { "bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR" },
            { "bufferView": 3, "componentType": 5126, "count": 2, "type": "VEC4" },
            { "bufferView": 4, "componentType": 5126, "count": 1, "type": "MAT4" }
        ],
        "buffers": [{ "byteLength": bin.len() }]
    });
    write_glb(&actor_glb, &actor_doc, &bin).unwrap();

    // Test pose & skinning evaluation at t=0.5s (45 deg yaw)
    let a_parsed = parse_glb(&actor_glb).unwrap();
    let clips = load_clips(&a_parsed);
    let skins = load_skins(&a_parsed);
    assert_eq!(clips.len(), 1);
    assert_eq!(skins.len(), 1);
    let mats = evaluate_pose(&a_parsed, 0, 0.5);
    assert_eq!(mats.len(), 2);
    let sm = compute_skin_matrices(&skins[0], &mats);
    assert_eq!(sm.len(), 1);

    // Compose actor onto terrain and audit
    let out_scene: PathBuf = tmp.join("scene.glb");
    let comp_meta = compose_scene_glb(
        &world_glb,
        &[ActorPlacement {
            name: "Hero".into(),
            glb: actor_glb,
            x: 2.5,
            z: -1.5,
            yaw_deg: 30.0,
            scale: 1.0,
        }],
        &out_scene,
    )
    .unwrap();
    assert_eq!(comp_meta["actors"].as_array().unwrap().len(), 1);

    let audit = audit_world_glb(&out_scene).unwrap();
    assert_eq!(audit.actors, 1);
    assert!(audit.ok, "audit failed: grade={}", audit.grade);

    // Empty-mesh GLB fails integrity audit (`ok == false`) instead of silently passing with invalid bounds.
    let empty_glb = tmp.join("empty.glb");
    let empty_doc = serde_json::json!({ "asset": { "version": "2.0" }, "meshes": [], "nodes": [], "accessors": [] });
    prom_3d::write_glb(&empty_glb, &empty_doc, &[]).unwrap();
    let empty_audit = audit_world_glb(&empty_glb).unwrap();
    assert!(!empty_audit.ok);

    // Out-of-range PBR roughnessFactor (>1.0) is flagged by Wave 11 audit guard.
    let bad_pbr_glb = tmp.join("bad_pbr.glb");
    let orig_parsed = prom_3d::parse_glb(&out_scene).unwrap();
    let mut bad_pbr_doc = orig_parsed.doc.clone();
    bad_pbr_doc["materials"] = serde_json::json!([{
        "name": "bad_mat",
        "pbrMetallicRoughness": { "roughnessFactor": 2.5, "metallicFactor": -0.2 }
    }]);
    prom_3d::write_glb(&bad_pbr_glb, &bad_pbr_doc, &orig_parsed.bin).unwrap();
    let pbr_audit = audit_world_glb(&bad_pbr_glb).unwrap();
    assert_eq!(pbr_audit.out_of_range_pbr, 2);
    assert!(!pbr_audit.ok);

    // Out-of-bounds triangle index is caught by Wave 12 mesh topology audit guard.
    let oob_glb = tmp.join("oob_idx.glb");
    let mut oob_bin = Vec::new();
    // 3 vertices (9 f32 = 36 bytes) at offset 0
    for f in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        oob_bin.extend_from_slice(&f.to_le_bytes());
    }
    // 3 u32 indices pointing to vertex 99 (out of bounds!) at offset 36
    for idx in [0u32, 1, 99] {
        oob_bin.extend_from_slice(&idx.to_le_bytes());
    }
    let oob_doc = serde_json::json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": oob_bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 12 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
            { "bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR" }
        ],
        "meshes": [{ "name": "oob_mesh", "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
        "nodes": [{ "mesh": 0 }],
        "scenes": [{ "nodes": [0] }]
    });
    prom_3d::write_glb(&oob_glb, &oob_doc, &oob_bin).unwrap();
    let oob_audit = audit_world_glb(&oob_glb).unwrap();
    assert_eq!(oob_audit.oob_indices, 1);
    assert!(!oob_audit.ok);

    // Zero-quaternion node rotation + NaN evaluation time never panic or yield NaN transforms (Wave 16).
    let zero_q_glb = tmp.join("zero_q.glb");
    let zero_q_doc = serde_json::json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "rotation": [0.0, 0.0, 0.0, 0.0] }],
        "scenes": [{ "nodes": [0] }]
    });
    prom_3d::write_glb(&zero_q_glb, &zero_q_doc, &[]).unwrap();
    let parsed_zq = prom_3d::parse_glb(&zero_q_glb).unwrap();
    let mats = prom_3d::evaluate_pose(&parsed_zq, 0, f32::NAN);
    assert_eq!(mats.len(), 1);
    assert!(mats[0].is_finite());

    // Wave 25: GLB overflow chunk length & 4B accessor count cannot OOM/panic
    let mut bad_glb = vec![0u8; 20];
    bad_glb[0..4].copy_from_slice(&prom_3d::glb::GLB_MAGIC.to_le_bytes());
    bad_glb[4..8].copy_from_slice(&2u32.to_le_bytes());
    bad_glb[8..12].copy_from_slice(&20u32.to_le_bytes());
    bad_glb[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    bad_glb[16..20].copy_from_slice(&prom_3d::glb::GLB_JSON_CHUNK.to_le_bytes());
    assert!(prom_3d::glb::parse_glb_bytes(&bad_glb).is_err());
    let huge_acc_doc = prom_3d::GlbDoc {
        doc: serde_json::json!({
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 4_000_000_000u64, "type": "VEC3" }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 12 }]
        }),
        bin: vec![0u8; 12],
    };
    assert!(prom_3d::glb::read_accessor_f32(&huge_acc_doc, 0).len() <= 12);

    // Wave 27: NaN/oversized world parameters recover and clamp cleanly
    let nan_glb = tmp.join("nan_clamp.glb");
    let nan_meta = generate_world_glb(&nan_glb, "island", 1, f32::NAN, 4, 32, f32::NAN).unwrap();
    assert_eq!(nan_meta["size_m"], 64.0);
    assert_eq!(nan_meta["grid_res"], 16);
    assert!(prom_3d::png_enc::encode_rgb_png(0, 10, &[]).is_empty());
    assert!(prom_3d::png_enc::encode_rgb_png(100, 100, &[0u8; 10]).is_empty());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn kitty_shm_writes_and_cleans_up() {
    let rgb = [10u8, 20, 30, 40, 50, 60];
    if let Some(pkt) = emit_kitty_shm(&rgb, 2, 1, 42, 1, 999, 10, 4, 3, 1) {
        assert!(pkt.contains("a=T,t=s,q=2,C=1,i=42,p=1,f=24,s=2,v=1"));
        let shm_path = format!("/dev/shm/prom_rs_{}_999", std::process::id());
        let saved = std::fs::read(&shm_path).unwrap();
        assert_eq!(saved, rgb);
        cleanup_kitty_shm_for_pid();
        assert!(!std::path::Path::new(&shm_path).exists());
    }
    assert!(emit_kitty_shm(&rgb, 10, 10, 42, 1, 1000, 10, 4, 3, 1).is_none());
}
