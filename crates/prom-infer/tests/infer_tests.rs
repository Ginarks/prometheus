use std::io::Write;
use std::path::PathBuf;

use prom_infer::{
    GgmlType, GgufTensorIndex, InferGpuEngine, dequant_q4_0_block, dequant_q8_0_block, f16_to_f32,
};

#[test]
fn f16_q8_q4_and_gguf_tensor_reader_work_accurately() {
    assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-5);
    assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-5);
    assert!((f16_to_f32(0xBC00) + 1.0).abs() < 1e-5);

    let mut q8_blk = [0u8; 34];
    q8_blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
    q8_blk[2] = 4u8;
    q8_blk[3] = (-6i8) as u8;
    let mut out8 = [0.0f32; 32];
    dequant_q8_0_block(&q8_blk, &mut out8);
    assert!((out8[0] - 2.0).abs() < 1e-4);
    assert!((out8[1] + 3.0).abs() < 1e-4);

    let mut q4_blk = [0u8; 18];
    q4_blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // 1.0
    q4_blk[2] = 0x9A; // lo=10->+2, hi=9->+1
    let mut out4 = [0.0f32; 32];
    dequant_q4_0_block(&q4_blk, &mut out4);
    assert!((out4[0] - 2.0).abs() < 1e-4);
    assert!((out4[16] - 1.0).abs() < 1e-4);

    // Build synthetic valid GGUF v3 binary with 1 Q8_0 tensor (`blk.0.attn_q.weight` [32, 1])
    let p: PathBuf = std::env::temp_dir().join("prom_infer_test.gguf");
    let _ = std::fs::remove_file(&p);
    let mut f = std::fs::File::create(&p).unwrap();
    f.write_all(b"GGUF").unwrap();
    f.write_all(&3u32.to_le_bytes()).unwrap(); // version 3
    f.write_all(&1u64.to_le_bytes()).unwrap(); // tensor_count = 1
    f.write_all(&1u64.to_le_bytes()).unwrap(); // kv_count = 1
    // KV: general.architecture = "qwen3"
    let k = b"general.architecture";
    f.write_all(&(k.len() as u64).to_le_bytes()).unwrap();
    f.write_all(k).unwrap();
    f.write_all(&8u32.to_le_bytes()).unwrap();
    let val = b"qwen3";
    f.write_all(&(val.len() as u64).to_le_bytes()).unwrap();
    f.write_all(val).unwrap();
    // Tensor info
    let tn = b"blk.0.attn_q.weight";
    f.write_all(&(tn.len() as u64).to_le_bytes()).unwrap();
    f.write_all(tn).unwrap();
    f.write_all(&2u32.to_le_bytes()).unwrap(); // ndims = 2
    f.write_all(&32u64.to_le_bytes()).unwrap();
    f.write_all(&1u64.to_le_bytes()).unwrap();
    f.write_all(&8u32.to_le_bytes()).unwrap(); // Q8_0
    f.write_all(&0u64.to_le_bytes()).unwrap(); // rel offset 0
    // Align to 32 bytes
    let pos = std::io::Seek::stream_position(&mut f).unwrap();
    let pad = (32 - (pos % 32)) % 32;
    f.write_all(&vec![0u8; pad as usize]).unwrap();
    f.write_all(&q8_blk).unwrap();
    drop(f);

    let idx = GgufTensorIndex::open(&p).unwrap();
    assert_eq!(idx.arch, "qwen3");
    assert_eq!(idx.tensors.len(), 1);
    let (meta, raw) = idx.read_tensor_bytes("blk.0.attn_q.weight").unwrap();
    assert_eq!(meta.ggml_type, GgmlType::Q8_0);
    assert_eq!(raw, q8_blk);
    let _ = std::fs::remove_file(&p);
}

#[test]
fn wgpu_amd_vulkan_compute_matches_cpu_oracle() {
    let engine = InferGpuEngine::new().expect("wgpu compute adapter should initialize");
    let rep = engine.run_parity_bench().expect("GPU parity benchmark should succeed");
    assert!(rep.parity_ok, "GPU parity failed: {rep:?}");
    assert!(rep.f32_max_abs_err < 1e-4, "f32 err {}", rep.f32_max_abs_err);
    assert!(rep.q8_max_abs_err < 1e-3, "q8 err {}", rep.q8_max_abs_err);
    assert!(rep.q4k_max_abs_err < 1e-2, "q4k err {}", rep.q4k_max_abs_err);
    assert!(rep.q6k_max_abs_err < 1e-2, "q6k err {}", rep.q6k_max_abs_err);
}

#[test]
fn qwen3_chatml_renderer_and_tool_call_parser_roundtrip() {
    let msgs = vec![
        serde_json::json!({"role": "system", "content": "Be brief."}),
        serde_json::json!({"role": "user", "content": "Read lib.rs"}),
    ];
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": { "name": "read_file", "parameters": { "type": "object" } }
    })];
    let prompt = prom_infer::render_qwen3_chatml(&msgs, &tools);
    assert!(prompt.contains("<tools>"));
    assert!(prompt.contains("read_file"));
    assert!(prompt.ends_with("<|im_start|>assistant\n"));

    let raw = "Checking now.\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"lib.rs\"}}\n</tool_call>";
    let (txt, tcs) = prom_infer::parse_qwen3_tool_calls(raw);
    assert_eq!(txt, "Checking now.");
    assert_eq!(tcs.len(), 1);
    assert_eq!(tcs[0]["function"]["name"], "read_file");
}
