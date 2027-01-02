use std::io::Write;
use std::path::PathBuf;

use prom_infer::{GgmlType, GgufTensorIndex, dequant_q4_0_block, dequant_q8_0_block, f16_to_f32};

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

    let qwen4_xml = "<tool_call>\n<function=gen_world>\n<parameter=biome>\nalpine\n</parameter>\n<parameter=size_m>\n48\n</parameter>\n</function>\n</tool_call>";
    let (_t4, tc4) = prom_infer::parse_qwen3_tool_calls(qwen4_xml);
    assert_eq!(tc4.len(), 1);
    assert_eq!(tc4[0]["function"]["name"], "gen_world");
    let args4: serde_json::Value = serde_json::from_str(tc4[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args4["biome"], "alpine");
    assert_eq!(args4["size_m"], 48);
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
        ..Default::default()
    };
    let s0 = sample_from_logits(&logits, &[], 3, &stoch);
    let s1 = sample_from_logits(&logits, &[], 3, &stoch);
    assert_eq!(s0, s1);
    assert!(s0 < 4);
}


#[test]
fn qwen4_ple_hash_conv_gdn_and_gguf_row_slice_work_accurately() {
    use prom_infer::qwen4_moe::{
        PleHashSpec, gdn_recurrent_step, grouped_rmsnorm, hc_combine_inplace, ple_dilated_conv_step,
        ple_hash_row_indices,
    };

    // 1. GGUF 2D row slicer + U64Vec metadata parsing
    let p: PathBuf = std::env::temp_dir().join("prom_infer_row_slice_test.gguf");
    let _ = std::fs::remove_file(&p);
    let mut f = std::fs::File::create(&p).unwrap();
    f.write_all(b"GGUF").unwrap();
    f.write_all(&3u32.to_le_bytes()).unwrap();
    f.write_all(&1u64.to_le_bytes()).unwrap(); // tensor_count = 1
    f.write_all(&1u64.to_le_bytes()).unwrap(); // kv_count = 1
    let mk = b"qwen4exp.ple.layers";
    f.write_all(&(mk.len() as u64).to_le_bytes()).unwrap();
    f.write_all(mk).unwrap();
    f.write_all(&9u32.to_le_bytes()).unwrap(); // array
    f.write_all(&4u32.to_le_bytes()).unwrap(); // u32
    f.write_all(&1u64.to_le_bytes()).unwrap(); // len = 1
    f.write_all(&1u32.to_le_bytes()).unwrap(); // [1]
    let tn = b"per_layer_token_embd.weight";
    f.write_all(&(tn.len() as u64).to_le_bytes()).unwrap();
    f.write_all(tn).unwrap();
    f.write_all(&2u32.to_le_bytes()).unwrap();
    f.write_all(&32u64.to_le_bytes()).unwrap(); // cols = 32
    f.write_all(&2u64.to_le_bytes()).unwrap(); // rows = 2
    f.write_all(&20u32.to_le_bytes()).unwrap(); // IQ4_NL
    f.write_all(&0u64.to_le_bytes()).unwrap();
    let pos = std::io::Seek::stream_position(&mut f).unwrap();
    let pad = (32 - (pos % 32)) % 32;
    f.write_all(&vec![0u8; pad as usize]).unwrap();
    let row0 = [0x11u8; 18];
    let row1 = [0x22u8; 18];
    f.write_all(&row0).unwrap();
    f.write_all(&row1).unwrap();
    drop(f);

    let idx = GgufTensorIndex::open(&p).unwrap();
    assert_eq!(idx.meta_u64_vec("qwen4exp.ple.layers"), Some(&[1u64][..]));
    let (ty, cols, r1) = idx.read_tensor_row_slice("per_layer_token_embd.weight", 1).unwrap();
    assert_eq!(ty, GgmlType::IQ4NL);
    assert_eq!(cols, 32);
    assert_eq!(r1, row1);
    let _ = std::fs::remove_file(&p);

    // 2. PLE hash window reset at EOS + 64-bit wrapping XOR
    let mult = [3u64, 5, 7];
    let offs = [0u64, 100];
    let vocs = [17u64, 19];
    let eos = 999u32;
    let spec = PleHashSpec {
        ngram_size: 3,
        heads_per_ngram: 1,
        eos_token_id: eos,
        multipliers: &mult,
        head_offsets: &offs,
        head_vocab_sizes: &vocs,
    };
    let r_eos = ple_hash_row_indices(&[10, eos, 20], 30, &spec);
    // predecessors before 30: [20, eos] (cut at eos!)
    let exp_n2 = ((30u64 * 3) ^ (20u64 * 5)) % 17;
    let exp_n3 = ((30u64 * 3) ^ (20u64 * 5) ^ (999u64 * 7)) % 19 + 100;
    assert_eq!(r_eos, vec![exp_n2 as usize, exp_n3 as usize]);

    // 3. PLE dilated causal conv (kern=2, dil=2 -> hist_slots=2)
    let mut hist = vec![1.0, 2.0, 3.0, 4.0]; // [t-2 (c0=1,c1=2), t-1 (c0=3,c1=4)]
    let conv_w = vec![0.5, 1.0, 0.25, 2.0];
    let out_c = ple_dilated_conv_step(&mut hist, &[5.0, 6.0], &conv_w, 2, 2, 2);
    let raw0 = 0.5f32 * 1.0 + 1.0 * 5.0; // 5.5
    let raw1 = 0.25f32 * 2.0 + 2.0 * 6.0; // 12.5
    assert!((out_c[0] - raw0 / (1.0 + (-raw0).exp())).abs() < 1e-5);
    assert!((out_c[1] - raw1 / (1.0 + (-raw1).exp())).abs() < 1e-5);
    assert_eq!(hist, vec![3.0, 4.0, 5.0, 6.0]);

    // 4. Grouped RMSNorm + HC combine
    let x = vec![3.0, 4.0, 0.0, 5.0];
    let w = vec![1.0; 4];
    let gn = grouped_rmsnorm(&x, &w, 2, 2, 1e-6);
    assert!((gn[0] - 3.0 / (12.5f32).sqrt()).abs() < 1e-4);
    assert!((gn[3] - 5.0 / (12.5f32).sqrt()).abs() < 1e-4);
    let mut res_hc = vec![1.0, 2.0, 3.0, 4.0];
    hc_combine_inplace(&mut res_hc, &[10.0, 20.0], &[0.0, 0.0], 2, 2);
    assert!((res_hc[0] - 11.0).abs() < 1e-5);
    assert!((res_hc[3] - 24.0).abs() < 1e-5);

    // 5. GatedDeltaNet exact scalar matrix check (S_k=2, S_v=2, H_k=1, H_v=1)
    let mut st = vec![1.0, 0.0, 0.0, 1.0]; // I_2
    let out_gdn = gdn_recurrent_step(&mut st, &[1.0, 0.0], &[0.0, 1.0], &[2.0, 3.0], &[0.0], &[0.5], 2, 2, 1, 1);
    // decay=1: S stays [[1,0],[0,1]], sk_dot=[0,1], delta=[(2-0)*0.5=1, (3-1)*0.5=1]
    // S_new = [[1, 1], [0, 2]]; out = (1/sqrt(2)) * S_new * [1, 0] = [1/sqrt(2), 0]
    let inv_s2 = 1.0 / 2.0f32.sqrt();
    assert!((out_gdn[0] - inv_s2).abs() < 1e-5);
    assert!(out_gdn[1].abs() < 1e-5);
}

#[test]
fn nemochonk_hc_route_relu_and_gdp_cpu_oracle() {
    use prom_infer::nemochonk::{
        nemochonk_hc_read_cpu, nemochonk_hc_write_cpu, nemochonk_layernorm_cpu,
        nemochonk_moe_route_cpu, nemochonk_relu_clamp_sqr_cpu,
    };
    let mut streams = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // hc=3, d=2
    let r = nemochonk_hc_read_cpu(&streams, &[0.5, 0.25, 0.25], &[1.0, 1.0], 1e-5);
    let e0 = 0.5 * 1.0 + 0.25 * 3.0 + 0.25 * 5.0; // 2.5
    let e1 = 0.5 * 2.0 + 0.25 * 4.0 + 0.25 * 6.0; // 3.5
    let rms = ((e0 * e0 + e1 * e1) * 0.5f32 + 1e-5f32).sqrt();
    assert!((r[0] - e0 / rms).abs() < 1e-5);
    assert!((r[1] - e1 / rms).abs() < 1e-5);

    let mix = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    nemochonk_hc_write_cpu(&mut streams, &mix, &[1.0, 0.5, 0.0], &[10.0, 20.0]);
    assert!((streams[0] - 11.0).abs() < 1e-5);
    assert!((streams[3] - 14.0).abs() < 1e-5);
    assert!((streams[4] - 5.0).abs() < 1e-5);

    let mut relu_v = vec![-2.0, 0.0, 2.0, 1000.0];
    nemochonk_relu_clamp_sqr_cpu(&mut relu_v, 16.0);
    assert_eq!(relu_v[0], 0.0);
    assert_eq!(relu_v[1], 0.0);
    let exp2 = (16.0f32 * (2.0f32 / 16.0).tanh()).powi(2);
    assert!((relu_v[2] - exp2).abs() < 1e-5);
    assert!((relu_v[3] - 256.0).abs() < 1e-2);

    let ln = nemochonk_layernorm_cpu(&[1.0, 3.0], &[2.0, 2.0], &[0.5, -0.5], 1e-6);
    assert!((ln[0] - (-2.0 + 0.5)).abs() < 1e-4);
    assert!((ln[1] - (2.0 - 0.5)).abs() < 1e-4);

    let picked = nemochonk_moe_route_cpu(&[0.0, 1.0, 2.0, -1.0], Some(&[5.0, 0.0, 0.0, 0.0]), false, 2, true, 3.16);
    // bias +5 pushes exp 0 into top-2 along with exp 2, while weights use unbiased sigmoids!
    assert_eq!(picked[0].0, 0);
    assert_eq!(picked[1].0, 2);
    let s0 = 0.5f32;
    let s2 = 1.0f32 / (1.0f32 + (-2.0f32).exp());
    assert!((picked[0].1 - 3.16 * s0 / (s0 + s2)).abs() < 1e-5);

    let m_msgs = vec![
        serde_json::json!({"role": "system", "content": "Be brief."}),
        serde_json::json!({"role": "user", "content": "Hi"}),
    ];
    let mp = prom_infer::render_mistral_tekken(&m_msgs, &[], false);
    assert!(mp.contains("[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]"));
    assert!(mp.ends_with("[INST]Hi[/INST]"));
    let (mt, mc) = prom_infer::parse_qwen3_tool_calls("Calling tool.[TOOL_CALLS]read_file[ARGS]{\"path\":\"lib.rs\"}");
    assert_eq!(mt, "Calling tool.");
    assert_eq!(mc.len(), 1);
    assert_eq!(mc[0]["function"]["name"], "read_file");

    let (mt2, mc2) = prom_infer::parse_qwen3_tool_calls("[TOOL_CALLS][TOOL_CALLS]read_file[ARGS]{\"path\":\"ledger.py\"}");
    assert_eq!(mt2, "");
    assert_eq!(mc2.len(), 1);
    assert_eq!(mc2[0]["function"]["name"], "read_file");
    assert_eq!(mc2[0]["function"]["arguments"], "{\"path\":\"ledger.py\"}");

    let multi_msgs = vec![
        serde_json::json!({"role": "system", "content": "Sys"}),
        serde_json::json!({"role": "user", "content": "Read it"}),
        serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": "{\"path\":\"a.py\"}"}}]
        }),
        serde_json::json!({"role": "tool", "content": "{\"ok\":true}"}),
    ];
    let mp2 = prom_infer::render_mistral_tekken(&multi_msgs, &[], true);
    assert!(mp2.contains("[THINK][/THINK][TOOL_CALLS]read_file[ARGS]{\"path\":\"a.py\"}</s>"));
    assert!(mp2.contains("[TOOL_RESULTS]{\"ok\":true}[/TOOL_RESULTS][THINK][/THINK]"));

    let draft_ctx = vec![10, 20, 30, 40, 50, 2, 10, 20, 30];
    let d1 = prom_infer::nemochonk::draft_ngram_tokens(&draft_ctx, 3, 3, &[2]);
    assert_eq!(d1, vec![40, 50]); // stops before EOS token 2!
    let d2 = prom_infer::nemochonk::draft_ngram_tokens(&[1, 2, 3, 4, 5, 2, 3, 4], 3, 2, &[99]);
    assert_eq!(d2, vec![5, 2]);
    let d_none = prom_infer::nemochonk::draft_ngram_tokens(&[1, 2, 3, 4, 3, 4], 3, 3, &[99]);
    assert!(d_none.is_empty()); // min_gram=3 ignores 2-gram match

    // Bounded ThinkingTracker tests across Qwen4 <think> and Tekken [THINK] tags
    let cfg_off = prom_infer::qwen3::SamplingConfig {
        think_budget: Some(0),
        ..Default::default()
    };
    assert_eq!(prom_infer::qwen3::resolve_think_budget(&cfg_off), None);
    let cfg_cap = prom_infer::qwen3::SamplingConfig {
        think_budget: Some(256),
        ..Default::default()
    };
    assert_eq!(prom_infer::qwen3::resolve_think_budget(&cfg_cap), Some(256));

    let mut qwen_tr = prom_infer::qwen3::ThinkingTracker::new("sys\n<think>\n", "<think>", "</think>", Some(4));
    assert!(qwen_tr.in_think);
    assert!(!qwen_tr.observe("step1"));
    assert!(!qwen_tr.observe("step1</think>"));
    assert!(qwen_tr.closed && !qwen_tr.in_think && qwen_tr.think_tokens == 1);
    assert!(!qwen_tr.observe("step1</think> answer"));

    let mut nemo_tr = prom_infer::qwen3::ThinkingTracker::new("[INST]hi[/INST][THINK]", "[THINK]", "[/THINK]", Some(3));
    assert!(nemo_tr.in_think);
    assert_eq!(nemo_tr.capped_spec_len(5), 2);
    assert!(!nemo_tr.observe("a"));
    assert_eq!(nemo_tr.capped_spec_len(5), 1);
    assert!(!nemo_tr.observe("ab"));
    assert_eq!(nemo_tr.capped_spec_len(5), 0);
    assert!(nemo_tr.observe("abc")); // budget=3 hit -> force-close
    assert!(nemo_tr.closed && !nemo_tr.in_think && nemo_tr.think_tokens == 3);
    assert_eq!(nemo_tr.capped_spec_len(5), 5);
    assert!(!nemo_tr.observe("abc[/THINK]done"));
}

