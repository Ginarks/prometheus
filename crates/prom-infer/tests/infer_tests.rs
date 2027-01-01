use std::io::Write;
use std::path::PathBuf;
use std::sync::OnceLock;

use prom_infer::{
    GgmlType, GgufTensorIndex, InferGpuEngine, dequant_q4_0_block, dequant_q8_0_block, f16_to_f32,
};

fn shared_gpu_engine() -> &'static InferGpuEngine {
    static GPU: OnceLock<InferGpuEngine> = OnceLock::new();
    GPU.get_or_init(|| InferGpuEngine::new().expect("wgpu compute adapter should initialize"))
}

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
    let engine = shared_gpu_engine();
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

#[test]
fn wgpu_tiled_gemm_prefill_matches_cpu_oracle() {
    let eng = shared_gpu_engine();
    let (rows, k) = (96usize, 256usize);

    let mut q8_bytes = Vec::with_capacity(rows * (k / 32) * 34);
    for r in 0..rows {
        for b in 0..(k / 32) {
            q8_bytes.extend_from_slice(&0x3800u16.to_le_bytes());
            for i in 0..32 {
                q8_bytes.push(((((r + b + i) % 37) as i8) - 18) as u8);
            }
        }
    }

    let mut q4_bytes = vec![0u8; rows * (k / 256) * 144];
    for r in 0..rows {
        let off = r * 144;
        q4_bytes[off..off + 2].copy_from_slice(&0x3800u16.to_le_bytes());
        q4_bytes[off + 2..off + 4].copy_from_slice(&0x3400u16.to_le_bytes());
        for j in 0..12 {
            q4_bytes[off + 4 + j] = ((r + j * 3) % 251) as u8;
        }
        for j in 0..128 {
            q4_bytes[off + 16 + j] = ((r * 7 + j * 5) % 255) as u8;
        }
    }

    let mut q6_bytes = vec![0u8; rows * (k / 256) * 210];
    for r in 0..rows {
        let off = r * 210;
        for j in 0..208 {
            q6_bytes[off + j] = ((r * 11 + j * 3) % 253) as u8;
        }
        q6_bytes[off + 208..off + 210].copy_from_slice(&0x3400u16.to_le_bytes());
    }

    // Cover partial (<16), exact tile (=16), and multi-tile (>16) batch counts
    for m in [1usize, 5, 16, 23, 32] {
        let x_mat: Vec<f32> = (0..m * k).map(|i| (((i * 13) % 29) as f32 - 14.0) * 0.04).collect();
        for (ty, w_bytes, cpu_fn) in [
            (GgmlType::Q8_0, &q8_bytes, prom_infer::gemv_q8_0_cpu as fn(&[u8], &[f32], usize, usize) -> Vec<f32>),
            (GgmlType::Q4K, &q4_bytes, prom_infer::gemv_q4_k_cpu as fn(&[u8], &[f32], usize, usize) -> Vec<f32>),
            (GgmlType::Q6K, &q6_bytes, prom_infer::gemv_q6_k_cpu as fn(&[u8], &[f32], usize, usize) -> Vec<f32>),
        ] {
            let gpu_out = eng.compute_gemm_bytes(w_bytes, ty, &x_mat, m, rows, k).unwrap();
            assert_eq!(gpu_out.len(), m * rows);
            for t in 0..m {
                let cpu_row = cpu_fn(w_bytes, &x_mat[t * k..(t + 1) * k], rows, k);
                let max_err = cpu_row
                    .iter()
                    .zip(gpu_out[t * rows..(t + 1) * rows].iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_err < 1e-2, "gemm mismatch {ty:?} m={m} t={t}: err={max_err}");
            }
        }
    }
}

#[test]
fn sampling_config_greedy_repeat_penalty_and_top_p_behave_deterministically() {
    use prom_infer::{SamplingConfig, sample_from_logits};

    let logits = [1.0f32, 4.0, 3.8, 0.2, -5.0];
    let greedy = SamplingConfig::default();
    assert!(greedy.is_pure_greedy());
    assert_eq!(sample_from_logits(&logits, &[], 0, &greedy), 1);

    // Strong repeat penalty suppresses token 1 in favor of token 2
    let penalized = SamplingConfig {
        temperature: 0.0,
        repeat_penalty: 1.5,
        ..Default::default()
    };
    assert!(!penalized.is_pure_greedy());
    assert_eq!(sample_from_logits(&logits, &[1, 1], 0, &penalized), 2);

    // Stochastic top-p + min-p with fixed seed is reproducible and avoids zero-mass tail token 4
    let stoch = SamplingConfig {
        temperature: 0.7,
        top_p: 0.85,
        min_p: 0.05,
        repeat_penalty: 1.0,
        seed: 42,
        stop: vec![],
    };
    let s0 = sample_from_logits(&logits, &[], 3, &stoch);
    let s1 = sample_from_logits(&logits, &[], 3, &stoch);
    assert_eq!(s0, s1);
    assert!(s0 < 4);
}

#[test]
fn wgpu_q5k_and_iq4xs_gemv_gemm_and_moe_router_match_cpu_oracle() {
    let eng = shared_gpu_engine();
    let (rows, k) = (64usize, 256usize);

    // Deterministic synthetic Q5_K blocks (176 bytes/block)
    let mut q5_bytes = vec![0u8; rows * 176];
    for r in 0..rows {
        let off = r * 176;
        q5_bytes[off..off + 2].copy_from_slice(&0x3800u16.to_le_bytes());
        q5_bytes[off + 2..off + 4].copy_from_slice(&0x3400u16.to_le_bytes());
        for j in 0..12 {
            q5_bytes[off + 4 + j] = ((r + j * 5) % 241) as u8;
        }
        for j in 0..160 {
            q5_bytes[off + 16 + j] = ((r * 9 + j * 7) % 253) as u8;
        }
    }

    // Deterministic synthetic IQ4_XS blocks (136 bytes/block)
    let mut iq4_bytes = vec![0u8; rows * 136];
    for r in 0..rows {
        let off = r * 136;
        iq4_bytes[off..off + 2].copy_from_slice(&0x3400u16.to_le_bytes());
        iq4_bytes[off + 2..off + 4].copy_from_slice(&((r * 17) as u16).to_le_bytes());
        for j in 0..132 {
            iq4_bytes[off + 4 + j] = ((r * 11 + j * 13) % 251) as u8;
        }
    }

    let x_mat: Vec<f32> = (0..20 * k).map(|i| (((i * 7) % 23) as f32 - 11.0) * 0.03).collect();
    for (ty, bytes, cpu_fn) in [
        (GgmlType::Q5K, &q5_bytes, prom_infer::gemv_q5_k_cpu as fn(&[u8], &[f32], usize, usize) -> Vec<f32>),
        (GgmlType::IQ4XS, &iq4_bytes, prom_infer::gemv_iq4_xs_cpu as fn(&[u8], &[f32], usize, usize) -> Vec<f32>),
    ] {
        let w_buf = eng.upload_storage_bytes("moe_q_test", bytes);
        let gemv_out = eng.compute_gemv_batch_shared_x(&[(&w_buf, ty, rows, k)], &x_mat[..k]).unwrap().remove(0);
        let cpu0 = cpu_fn(bytes, &x_mat[..k], rows, k);
        let gemv_err = cpu0.iter().zip(gemv_out.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(gemv_err < 1e-2, "{ty:?} gemv err {gemv_err}");

        let gemm_out = eng.compute_gemm_buf(&w_buf, ty, &x_mat, 20, rows, k).unwrap();
        for t in 0..20 {
            let cpu_t = cpu_fn(bytes, &x_mat[t * k..(t + 1) * k], rows, k);
            let err_t = cpu_t
                .iter()
                .zip(gemm_out[t * rows..(t + 1) * rows].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_t < 1e-2, "{ty:?} gemm m=20 t={t} err {err_t}");
        }
    }

    let routed = prom_infer::moe_topk_route(&[0.1, 3.0, -1.0, 2.0, 0.5], 2);
    assert_eq!(routed.len(), 2);
    assert_eq!(routed[0].0, 1);
    assert_eq!(routed[1].0, 3);
    assert!(((routed[0].1 + routed[1].1) - 1.0).abs() < 1e-5);
}
