use std::io::Write;
use std::ops::Deref;
use std::sync::{OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use prom_infer::{GgmlType, InferGpuEngine};

fn gpu_init_and_lock() -> (&'static InferGpuEngine, &'static RwLock<()>) {
    static GPU: OnceLock<InferGpuEngine> = OnceLock::new();
    static LOCK: OnceLock<RwLock<()>> = OnceLock::new();
    (
        GPU.get_or_init(|| InferGpuEngine::new().expect("wgpu compute adapter should initialize")),
        LOCK.get_or_init(|| RwLock::new(())),
    )
}

struct SharedGpuGuard(RwLockReadGuard<'static, ()>, &'static InferGpuEngine);
impl Deref for SharedGpuGuard {
    type Target = InferGpuEngine;
    fn deref(&self) -> &Self::Target {
        let _ = &self.0;
        self.1
    }
}

struct ExclusiveGpuGuard(RwLockWriteGuard<'static, ()>, &'static InferGpuEngine);
impl Deref for ExclusiveGpuGuard {
    type Target = InferGpuEngine;
    fn deref(&self) -> &Self::Target {
        let _ = &self.0;
        self.1
    }
}

fn shared_gpu_engine() -> SharedGpuGuard {
    let (eng, lock) = gpu_init_and_lock();
    SharedGpuGuard(lock.read().unwrap(), eng)
}

fn exclusive_gpu_engine() -> ExclusiveGpuGuard {
    let (eng, lock) = gpu_init_and_lock();
    ExclusiveGpuGuard(lock.write().unwrap(), eng)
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

    // Deterministic synthetic MXFP4 blocks (8 blocks/row * 17 bytes/block = 136 bytes/row for k=256)
    let mut mxfp4_bytes = vec![0u8; rows * 8 * 17];
    for r in 0..rows {
        for b in 0..8 {
            let off = (r * 8 + b) * 17;
            mxfp4_bytes[off] = (125 + ((r + b) % 5)) as u8;
            for j in 0..16 {
                mxfp4_bytes[off + 1 + j] = ((r * 7 + b * 13 + j * 19) % 251) as u8;
            }
        }
    }

    let x_mat: Vec<f32> = (0..20 * k).map(|i| (((i * 7) % 23) as f32 - 11.0) * 0.03).collect();
    for (ty, bytes, cpu_fn) in [
        (GgmlType::Q5K, &q5_bytes, prom_infer::gemv_q5_k_cpu as fn(&[u8], &[f32], usize, usize) -> Vec<f32>),
        (GgmlType::IQ4XS, &iq4_bytes, prom_infer::gemv_iq4_xs_cpu as fn(&[u8], &[f32], usize, usize) -> Vec<f32>),
        (GgmlType::MXFP4, &mxfp4_bytes, prom_infer::gemv_mxfp4_cpu as fn(&[u8], &[f32], usize, usize) -> Vec<f32>),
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


#[test]
fn wgpu_f32_gemv_gemm_and_fused_moe_ffn_match_cpu_oracle() {
    use prom_infer::GpuMoeExpert;

    let eng = shared_gpu_engine();
    let (emb_dim, ffn_dim) = (256usize, 64usize);

    let f32_mat: Vec<f32> = (0..ffn_dim * emb_dim)
        .map(|i| (((i * 17) % 31) as f32 - 15.0) * 0.02)
        .collect();
    let x_mat: Vec<f32> = (0..4 * emb_dim)
        .map(|i| (((i * 13) % 23) as f32 - 11.0) * 0.03)
        .collect();
    let f32_buf = eng.upload_storage_bytes("f32_test", bytemuck::cast_slice(&f32_mat));

    let gpu_gemv = eng
        .compute_gemv_batch_shared_x(&[(&f32_buf, GgmlType::F32, ffn_dim, emb_dim)], &x_mat[..emb_dim])
        .unwrap()
        .remove(0);
    let cpu_gemv = prom_infer::gemv_f32_cpu(bytemuck::cast_slice(&f32_mat), &x_mat[..emb_dim], ffn_dim, emb_dim);
    let err_gv = gpu_gemv
        .iter()
        .zip(&cpu_gemv)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_gv < 1e-4, "f32 gemv err {err_gv}");

    let gpu_gemm = eng
        .compute_gemm_buf(&f32_buf, GgmlType::F32, &x_mat, 4, ffn_dim, emb_dim)
        .unwrap();
    for t in 0..4 {
        let cpu_t = prom_infer::gemv_f32_cpu(
            bytemuck::cast_slice(&f32_mat),
            &x_mat[t * emb_dim..(t + 1) * emb_dim],
            ffn_dim,
            emb_dim,
        );
        let err_gm = cpu_t
            .iter()
            .zip(&gpu_gemm[t * ffn_dim..(t + 1) * ffn_dim])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_gm < 1e-4, "f32 gemm t={t} err {err_gm}");
    }

    // Fused GPU Top-2 MoE FFN parity against CPU oracle
    let mut gate_bytes = vec![vec![0u8; ffn_dim * 136]; 2];
    let mut up_bytes = vec![vec![0u8; ffn_dim * 136]; 2];
    for e in 0..2 {
        for r in 0..ffn_dim {
            let off = r * 136;
            gate_bytes[e][off..off + 2].copy_from_slice(&0x3400u16.to_le_bytes());
            up_bytes[e][off..off + 2].copy_from_slice(&0x3400u16.to_le_bytes());
            for j in 0..132 {
                gate_bytes[e][off + 4 + j] = (((e + 1) * 19 + r * 5 + j * 3) % 241) as u8;
                up_bytes[e][off + 4 + j] = (((e + 2) * 13 + r * 7 + j * 5) % 251) as u8;
            }
        }
    }
    let down_f32_0: Vec<f32> = (0..emb_dim * ffn_dim)
        .map(|i| (((i * 11) % 19) as f32 - 9.0) * 0.02)
        .collect();
    let down_f32_1: Vec<f32> = (0..emb_dim * ffn_dim)
        .map(|i| (((i * 23) % 29) as f32 - 14.0) * 0.015)
        .collect();
    let weights = [0.65f32, 0.35f32];
    let x_in = &x_mat[..emb_dim];

    let mut cpu_out = vec![0.0f32; emb_dim];
    for (e, df) in [&down_f32_0, &down_f32_1].iter().enumerate() {
        let g = prom_infer::gemv_iq4_xs_cpu(&gate_bytes[e], x_in, ffn_dim, emb_dim);
        let u = prom_infer::gemv_iq4_xs_cpu(&up_bytes[e], x_in, ffn_dim, emb_dim);
        let act = prom_infer::silu_swiglu_cpu(&g, &u);
        let d = prom_infer::gemv_f32_cpu(bytemuck::cast_slice(df), &act, emb_dim, ffn_dim);
        for i in 0..emb_dim {
            cpu_out[i] += weights[e] * d[i];
        }
    }

    let g0_b = eng.upload_storage_bytes("g0", &gate_bytes[0]);
    let u0_b = eng.upload_storage_bytes("u0", &up_bytes[0]);
    let d0_b = eng.upload_storage_bytes("d0", bytemuck::cast_slice(&down_f32_0));
    let g1_b = eng.upload_storage_bytes("g1", &gate_bytes[1]);
    let u1_b = eng.upload_storage_bytes("u1", &up_bytes[1]);
    let d1_b = eng.upload_storage_bytes("d1", bytemuck::cast_slice(&down_f32_1));

    let mut sc = eng.new_moe_scratch(4, emb_dim, ffn_dim);
    let gpu_moe = eng
        .compute_moe_ffn_gpu(
            &mut sc,
            x_in,
            &[
                GpuMoeExpert::whole(
                    weights[0],
                    &g0_b,
                    GgmlType::IQ4XS,
                    &u0_b,
                    GgmlType::IQ4XS,
                    &d0_b,
                    GgmlType::F32,
                ),
                GpuMoeExpert::whole(
                    weights[1],
                    &g1_b,
                    GgmlType::IQ4XS,
                    &u1_b,
                    GgmlType::IQ4XS,
                    &d1_b,
                    GgmlType::F32,
                ),
            ],
        )
        .unwrap();
    let max_rel_err = cpu_out
        .iter()
        .zip(&gpu_moe)
        .map(|(&a, &b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0))
        .fold(0.0f32, f32::max);
    assert!(
        max_rel_err < 1e-4,
        "fused GPU MoE FFN rel err {max_rel_err} | cpu0={:?} gpu0={:?}",
        &cpu_out[..4],
        &gpu_moe[..4]
    );
}

#[test]
fn wgpu_moe_batch_grouped_gemm_matches_per_token() {
    use prom_infer::GpuMoeExpert;

    let eng = shared_gpu_engine();
    let (emb_dim, ffn_dim, m) = (256usize, 256usize, 4usize);
    let x_mat: Vec<f32> = (0..m * emb_dim)
        .map(|i| (((i * 19) % 41) as f32 - 20.0) * 0.04)
        .collect();
    let mk_iq4 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let blocks = cols / 256;
        let mut raw = vec![0u8; rows * blocks * 136];
        for r in 0..rows {
            for b in 0..blocks {
                let off = (r * blocks + b) * 136;
                raw[off..off + 2].copy_from_slice(&0x2400u16.to_le_bytes());
                raw[off + 2..off + 4].copy_from_slice(&0xAAAAu16.to_le_bytes());
                for j in 4..8 {
                    raw[off + j] = 0x11u8;
                }
                for j in 8..136 {
                    raw[off + j] = ((r * 37 + b * 19 + j * 13 + seed * 41) & 0xFF) as u8;
                }
            }
        }
        raw
    };
    let (g0, u0, d0) = (mk_iq4(ffn_dim, emb_dim, 1), mk_iq4(ffn_dim, emb_dim, 2), mk_iq4(emb_dim, ffn_dim, 3));
    let (g1, u1, d1) = (mk_iq4(ffn_dim, emb_dim, 4), mk_iq4(ffn_dim, emb_dim, 5), mk_iq4(emb_dim, ffn_dim, 6));
    let (g2, u2, d2) = (mk_iq4(ffn_dim, emb_dim, 7), mk_iq4(ffn_dim, emb_dim, 8), mk_iq4(emb_dim, ffn_dim, 9));

    let g0_b = eng.upload_storage_bytes("bg0", &g0);
    let u0_b = eng.upload_storage_bytes("bu0", &u0);
    let d0_b = eng.upload_storage_bytes("bd0", &d0);
    let g1_b = eng.upload_storage_bytes("bg1", &g1);
    let u1_b = eng.upload_storage_bytes("bu1", &u1);
    let d1_b = eng.upload_storage_bytes("bd1", &d1);
    let g2_b = eng.upload_storage_bytes("bg2", &g2);
    let u2_b = eng.upload_storage_bytes("bu2", &u2);
    let d2_b = eng.upload_storage_bytes("bd2", &d2);

    let s0 = |w| GpuMoeExpert::whole(w, &g0_b, GgmlType::IQ4XS, &u0_b, GgmlType::IQ4XS, &d0_b, GgmlType::IQ4XS);
    let s1 = |w| GpuMoeExpert::whole(w, &g1_b, GgmlType::IQ4XS, &u1_b, GgmlType::IQ4XS, &d1_b, GgmlType::IQ4XS);
    let s2 = |w| GpuMoeExpert::whole(w, &g2_b, GgmlType::IQ4XS, &u2_b, GgmlType::IQ4XS, &d2_b, GgmlType::IQ4XS);

    let t0 = [s0(0.7), s2(0.3)];
    let t1 = [s1(0.6), s2(0.4)];
    let t2 = [s0(0.5), s1(0.5)];
    let t3 = [s0(0.8), s2(0.2)];
    let xs = [&x_mat[0..emb_dim], &x_mat[emb_dim..2 * emb_dim], &x_mat[2 * emb_dim..3 * emb_dim], &x_mat[3 * emb_dim..4 * emb_dim]];
    let slots = [t0.as_slice(), t1.as_slice(), t2.as_slice(), t3.as_slice()];

    let mut sc = eng.new_moe_scratch_batched(4, m, emb_dim, ffn_dim);
    let batched = eng.compute_moe_batch_gpu(&mut sc, &xs, &slots).unwrap();

    for (t, (&xt, &st_slice)) in xs.iter().zip(slots.iter()).enumerate() {
        let single = eng.compute_moe_ffn_gpu(&mut sc, xt, st_slice).unwrap();
        let (max_rel, max_pair) = single
            .iter()
            .zip(&batched[t * emb_dim..(t + 1) * emb_dim])
            .map(|(&a, &b)| ((a - b).abs() / a.abs().max(b.abs()).max(1.0), (a, b)))
            .fold((0.0f32, (0.0f32, 0.0f32)), |best, cur| if cur.0 > best.0 { cur } else { best });
        assert!(max_rel < 1e-4, "token {t} grouped GEMM MoE mismatch: {max_rel} pair={max_pair:?}");
    }

    // Verify transient arena sub-buffer offsets + shared-X multi-GEMM match oracle.
    let shared = eng
        .compute_gemm_batch_shared_x(
            &[
                (&g0_b, GgmlType::IQ4XS, ffn_dim, emb_dim),
                (&u0_b, GgmlType::IQ4XS, ffn_dim, emb_dim),
            ],
            &x_mat,
            m,
        )
        .unwrap();
    let sep_g = eng.compute_gemm_buf(&g0_b, GgmlType::IQ4XS, &x_mat, m, ffn_dim, emb_dim).unwrap();
    let sep_u = eng.compute_gemm_buf(&u0_b, GgmlType::IQ4XS, &x_mat, m, ffn_dim, emb_dim).unwrap();
    assert_eq!(shared[0], sep_g);
    assert_eq!(shared[1], sep_u);
}

#[test]
fn wgpu_hc_mix_and_router_fused_matches_cpu_oracle() {
    let eng = shared_gpu_engine();
    let (hc, emb_dim, low_rank, n_exp, m) = (4usize, 64usize, 32usize, 16usize, 4usize);
    let hc_dim = hc * emb_dim;
    let stride = low_rank + hc;
    let eps = 1e-6f32;
    let inv_hc = 1.0f32 / (hc as f32);

    let x_hc: Vec<f32> = (0..m * hc_dim).map(|i| (((i * 17) % 31) as f32 - 15.0) * 0.05).collect();
    let norm_w: Vec<f32> = (0..hc_dim).map(|i| 0.8 + ((i * 11) % 9) as f32 * 0.05).collect();
    let wdi_f: Vec<f32> = (0..stride * hc_dim).map(|i| (((i * 13) % 23) as f32 - 11.0) * 0.02).collect();
    let up_f: Vec<f32> = (0..hc_dim * low_rank).map(|i| (((i * 19) % 29) as f32 - 14.0) * 0.02).collect();
    let router_f: Vec<f32> = (0..n_exp * emb_dim).map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.03).collect();

    let norm_b = eng.upload_storage_bytes("hc_n", bytemuck::cast_slice(&norm_w));
    let wdi_b = eng.upload_storage_bytes("hc_wdi", bytemuck::cast_slice(&wdi_f));
    let up_b = eng.upload_storage_bytes("hc_up", bytemuck::cast_slice(&up_f));
    let rout_b = eng.upload_storage_bytes("hc_r", bytemuck::cast_slice(&router_f));

    for batch_m in [1usize, m] {
        let xs = &x_hc[..batch_m * hc_dim];
        let (gpu_mixed, gpu_inj, gpu_rout) = eng
            .compute_hc_mix_gpu(
                xs,
                batch_m,
                hc,
                emb_dim,
                low_rank,
                eps,
                &norm_b,
                &wdi_b,
                GgmlType::F32,
                true,
                &up_b,
                GgmlType::F32,
                Some((&rout_b, GgmlType::F32, n_exp)),
            )
            .unwrap();

        let mut cpu_mixed = vec![0.0f32; batch_m * emb_dim];
        let mut cpu_inj = vec![0.0f32; batch_m * hc];
        let mut cpu_rout = Vec::with_capacity(batch_m * n_exp);
        for t in 0..batch_m {
            let xt = &xs[t * hc_dim..(t + 1) * hc_dim];
            let mut xn = vec![0.0f32; hc_dim];
            for c in 0..hc {
                let s = &xt[c * emb_dim..(c + 1) * emb_dim];
                let d = &mut xn[c * emb_dim..(c + 1) * emb_dim];
                let ms = s.iter().map(|&v| v * v).sum::<f32>() / (emb_dim as f32);
                let inv = 1.0 / (ms + eps).sqrt();
                for j in 0..emb_dim {
                    d[j] = s[j] * inv * norm_w[c * emb_dim + j];
                }
            }
            let li = prom_infer::gemv_f32_cpu(bytemuck::cast_slice(&wdi_f), &xn, stride, hc_dim);
            let mut lo = vec![0.0f32; low_rank];
            for i in 0..low_rank {
                let v = li[i] * inv_hc;
                lo[i] = v / (1.0 + (-v).exp());
            }
            for i in 0..hc {
                cpu_inj[t * hc + i] = li[low_rank + i] * inv_hc;
            }
            let gate = prom_infer::gemv_f32_cpu(bytemuck::cast_slice(&up_f), &lo, hc_dim, low_rank);
            let dst = &mut cpu_mixed[t * emb_dim..(t + 1) * emb_dim];
            for c in 0..hc {
                for j in 0..emb_dim {
                    let g = gate[c * emb_dim + j];
                    dst[j] += xn[c * emb_dim + j] * (1.0 / (1.0 + (-g).exp()));
                }
            }
            for v in dst.iter_mut() {
                *v *= inv_hc;
            }
            cpu_rout.extend_from_slice(&prom_infer::gemv_f32_cpu(bytemuck::cast_slice(&router_f), dst, n_exp, emb_dim));
        }

        let err_m = cpu_mixed.iter().zip(&gpu_mixed).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_i = cpu_inj.iter().zip(&gpu_inj).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_r = cpu_rout.iter().zip(&gpu_rout).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_m < 1e-4 && err_i < 1e-4 && err_r < 1e-4, "m={batch_m} hc_mix+router err: m={err_m} i={err_i} r={err_r}");
    }
}

#[test]
fn wgpu_gdn_linear_attn_multi_token_matches_cpu_oracle() {
    use prom_infer::GdnGpuLayerWeights;
    use prom_infer::qwen4_moe::gdn_recurrent_step;

    let eng = shared_gpu_engine();
    let (emb_dim, h_k, h_v, s_k, s_v, d_conv) = (64usize, 4usize, 8usize, 32usize, 64usize, 4usize);
    let qk_dim = h_k * s_k;
    let v_dim = h_v * s_v;
    let n_qkv = 2 * qk_dim + v_dim;
    let qkvz_dim = n_qkv + v_dim;
    let ba_dim = 2 * h_v;
    let eps = 1e-6f32;
    let hist_slots = d_conv - 1;

    let mk_mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| (((i * seed + 5) % 29) as f32 - 14.0) * 0.015)
            .collect()
    };
    let qkv_w = mk_mat(qkvz_dim, emb_dim, 7);
    let ba_w = mk_mat(ba_dim, emb_dim, 11);
    let out_w = mk_mat(emb_dim, v_dim, 13);
    let conv_w = mk_mat(n_qkv, d_conv, 17);
    let dt_bias: Vec<f32> = (0..h_v).map(|h| (h as f32 - 3.0) * 0.1).collect();
    let ssm_a: Vec<f32> = (0..h_v).map(|h| -0.05 * ((h + 1) as f32)).collect();
    let ssm_norm: Vec<f32> = (0..s_v).map(|i| 0.8 + 0.01 * (i as f32)).collect();

    let mut cpu_conv_hist = vec![0.0f32; hist_slots * n_qkv];
    let mut cpu_ssm_state = vec![0.0f32; h_v * s_v * s_k];

    let qkv_buf = eng.upload_storage_bytes("gdn_qkv_w", bytemuck::cast_slice(&qkv_w));
    let ba_buf = eng.upload_storage_bytes("gdn_ba_w", bytemuck::cast_slice(&ba_w));
    let out_buf = eng.upload_storage_bytes("gdn_out_w", bytemuck::cast_slice(&out_w));
    let c1d_buf = eng.upload_storage_bytes("gdn_c1d_w", bytemuck::cast_slice(&conv_w));
    let mut meta_packed = Vec::new();
    meta_packed.extend_from_slice(&dt_bias);
    meta_packed.extend_from_slice(&ssm_a);
    meta_packed.extend_from_slice(&ssm_norm);
    let meta_buf = eng.upload_storage_bytes("gdn_meta", bytemuck::cast_slice(&meta_packed));

    let gpu_st = eng.new_gdn_layer_state(hist_slots * n_qkv, h_v * s_v * s_k);
    eng.zero_gdn_layer_state(&gpu_st);
    let mut gpu_sc = eng.new_gdn_scratch(4, emb_dim, n_qkv, v_dim, ba_dim);
    let gw = GdnGpuLayerWeights {
        qkv_gate_buf: &qkv_buf,
        qkv_gate_ty: GgmlType::F32,
        beta_alpha_buf: &ba_buf,
        beta_alpha_ty: GgmlType::F32,
        conv1d_w_buf: &c1d_buf,
        meta_buf: &meta_buf,
        ssm_out_buf: &out_buf,
        ssm_out_ty: GgmlType::F32,
    };

    // Run 3 sequential tokens through both CPU oracle and GPU pipeline and verify state recurrence parity
    for step in 0..3 {
        let x: Vec<f32> = (0..emb_dim)
            .map(|i| (((i * (step + 3) * 19) % 23) as f32 - 11.0) * 0.04)
            .collect();
        let qkvz = prom_infer::gemv_f32_cpu(bytemuck::cast_slice(&qkv_w), &x, qkvz_dim, emb_dim);
        let ba = prom_infer::gemv_f32_cpu(bytemuck::cast_slice(&ba_w), &x, ba_dim, emb_dim);

        let qkv = &qkvz[..n_qkv];
        let z = &qkvz[n_qkv..n_qkv + v_dim];
        let mut beta = vec![0.0f32; h_v];
        let mut g = vec![0.0f32; h_v];
        for h in 0..h_v {
            beta[h] = 1.0 / (1.0 + (-ba[h]).exp());
            let a_in = ba[h_v + h] + dt_bias[h];
            let sp = if a_in > 20.0 { a_in } else { (1.0 + a_in.exp()).ln() };
            g[h] = sp * ssm_a[h];
        }
        let mut conv_out = vec![0.0f32; n_qkv];
        for ch in 0..n_qkv {
            let w = &conv_w[ch * d_conv..(ch + 1) * d_conv];
            let mut acc = w[hist_slots] * qkv[ch];
            for k_i in 0..hist_slots {
                acc += w[k_i] * cpu_conv_hist[k_i * n_qkv + ch];
            }
            conv_out[ch] = acc / (1.0 + (-acc).exp());
        }
        cpu_conv_hist.copy_within(n_qkv..hist_slots * n_qkv, 0);
        cpu_conv_hist[(hist_slots - 1) * n_qkv..hist_slots * n_qkv].copy_from_slice(qkv);

        let (qs, rest) = conv_out.split_at_mut(qk_dim);
        let (ks, vs) = rest.split_at_mut(qk_dim);
        for h in 0..h_k {
            for sl in [&mut qs[h * s_k..(h + 1) * s_k], &mut ks[h * s_k..(h + 1) * s_k]] {
                let inv = 1.0 / (sl.iter().map(|&v| v * v).sum::<f32>() + eps).sqrt();
                for v in sl {
                    *v *= inv;
                }
            }
        }
        let delta_out = gdn_recurrent_step(&mut cpu_ssm_state, qs, ks, vs, &g, &beta, s_k, s_v, h_k, h_v);
        let mut nz = vec![0.0f32; v_dim];
        for h in 0..h_v {
            let base = h * s_v;
            let ds = &delta_out[base..base + s_v];
            let ms = ds.iter().map(|&v| v * v).sum::<f32>() / (s_v as f32);
            let inv = 1.0 / (ms + eps).sqrt();
            for j in 0..s_v {
                nz[base + j] = ds[j] * inv * ssm_norm[j] * (1.0 / (1.0 + (-z[base + j]).exp()));
            }
        }
        let cpu_out = prom_infer::gemv_f32_cpu(bytemuck::cast_slice(&out_w), &nz, emb_dim, v_dim);

        let gpu_out = eng
            .compute_linear_attn_gpu(&mut gpu_sc, &gpu_st, &gw, &x, 1, h_k, h_v, s_k, s_v, d_conv, eps)
            .unwrap();
        let max_err = cpu_out
            .iter()
            .zip(&gpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "GDN GPU vs CPU mismatch step={step}: err={max_err}");
    }
}

#[test]
fn linear_hc_fused_matches_unfused_oracle() {
    let eng = shared_gpu_engine();
    let (hc, emb_dim, low_rank, n_exp) = (4usize, 64usize, 8usize, 8usize);
    let hc_dim = hc * emb_dim;
    let stride = low_rank + hc;
    let (h_k, h_v, s_k, s_v, d_conv, eps) = (2usize, 2usize, 32usize, 64usize, 4usize, 1e-6f32);
    let n_qkv = 2 * h_k * s_k + h_v * s_v;
    let v_dim = h_v * s_v;
    let qkvz_dim = n_qkv + v_dim;
    let ba_dim = 2 * h_v;

    let make_f32_buf = |label: &str, len: usize, scale: f32, bias: usize| -> (Vec<f32>, wgpu::Buffer) {
        let data: Vec<f32> = (0..len)
            .map(|i| (((i * 7 + bias) % 31) as f32 - 15.0) * scale)
            .collect();
        let buf = eng.upload_storage_bytes(label, bytemuck::cast_slice(&data));
        (data, buf)
    };

    let (_, anorm_buf) = make_f32_buf("anorm", hc_dim, 0.05, 1);
    let (_, adown_buf) = make_f32_buf("adown", stride * hc_dim, 0.02, 3);
    let (_, aup_buf) = make_f32_buf("aup", hc_dim * low_rank, 0.03, 5);
    let (_, fnorm_buf) = make_f32_buf("fnorm", hc_dim, 0.05, 7);
    let (_, fdown_buf) = make_f32_buf("fdown", stride * hc_dim, 0.02, 11);
    let (_, fup_buf) = make_f32_buf("fup", hc_dim * low_rank, 0.03, 13);
    let (_, router_buf) = make_f32_buf("router", n_exp * emb_dim, 0.02, 17);
    let (_, qkv_buf) = make_f32_buf("qkv", qkvz_dim * emb_dim, 0.015, 19);
    let (_, ba_buf) = make_f32_buf("ba", ba_dim * emb_dim, 0.02, 23);
    let (_, out_buf) = make_f32_buf("out", emb_dim * v_dim, 0.015, 29);
    let (_, c1d_buf) = make_f32_buf("c1d", n_qkv * d_conv, 0.03, 31);
    let meta: Vec<f32> = (0..(2 * h_v + s_v))
        .map(|i| if i < h_v { 0.1 } else if i < 2 * h_v { -0.5 } else { 1.0 })
        .collect();
    let meta_buf = eng.upload_storage_bytes("meta", bytemuck::cast_slice(&meta));

    let gdn_w = prom_infer::GdnGpuLayerWeights {
        qkv_gate_buf: &qkv_buf,
        qkv_gate_ty: GgmlType::F32,
        beta_alpha_buf: &ba_buf,
        beta_alpha_ty: GgmlType::F32,
        conv1d_w_buf: &c1d_buf,
        meta_buf: &meta_buf,
        ssm_out_buf: &out_buf,
        ssm_out_ty: GgmlType::F32,
    };

    let attn_job = prom_infer::HcMixGpuJob {
        hc,
        emb_dim,
        low_rank,
        rms_eps: eps,
        norm_buf: &anorm_buf,
        down_buf: &adown_buf,
        down_ty: GgmlType::F32,
        has_inject: true,
        up_buf: &aup_buf,
        up_ty: GgmlType::F32,
        router: None,
    };
    let ffn_job = prom_infer::HcMixGpuJob {
        hc,
        emb_dim,
        low_rank,
        rms_eps: eps,
        norm_buf: &fnorm_buf,
        down_buf: &fdown_buf,
        down_ty: GgmlType::F32,
        has_inject: true,
        up_buf: &fup_buf,
        up_ty: GgmlType::F32,
        router: Some((&router_buf, GgmlType::F32, n_exp)),
    };

    let conv_hist_len = (d_conv - 1) * n_qkv;
    let ssm_len = h_v * s_v * s_v;
    let st_ref = eng.new_gdn_layer_state(conv_hist_len, ssm_len);
    let st_fused = eng.new_gdn_layer_state(conv_hist_len, ssm_len);
    let mut gsc = eng.new_gdn_scratch(2, emb_dim, n_qkv, v_dim, ba_dim);

    let x_hc: Vec<f32> = (0..hc_dim).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();

    // Unfused oracle
    let mut ref_res_hc = x_hc.clone();
    let (attn_in, attn_inj, _) = eng
        .compute_hc_mix_gpu(
            &ref_res_hc,
            1,
            hc,
            emb_dim,
            low_rank,
            eps,
            &anorm_buf,
            &adown_buf,
            GgmlType::F32,
            true,
            &aup_buf,
            GgmlType::F32,
            None,
        )
        .unwrap();
    let attn_out = eng
        .compute_linear_attn_gpu(&mut gsc, &st_ref, &gdn_w, &attn_in, 1, h_k, h_v, s_k, s_v, d_conv, eps)
        .unwrap();
    prom_infer::qwen4_moe::hc_combine_inplace(&mut ref_res_hc, &attn_out, &attn_inj, hc, emb_dim);
    let (ref_ffn_in, ref_ffn_inj, ref_router) = eng
        .compute_hc_mix_gpu(
            &ref_res_hc,
            1,
            hc,
            emb_dim,
            low_rank,
            eps,
            &fnorm_buf,
            &fdown_buf,
            GgmlType::F32,
            true,
            &fup_buf,
            GgmlType::F32,
            Some((&router_buf, GgmlType::F32, n_exp)),
        )
        .unwrap();

    // Fused 1-pass step
    let fused = eng
        .compute_linear_hc_fused_step(&x_hc, &attn_job, &mut gsc, &st_fused, &gdn_w, h_k, h_v, s_k, s_v, d_conv, &ffn_job)
        .unwrap();

    for (name, a, b) in [
        ("res_hc", &ref_res_hc, &fused.res_hc),
        ("ffn_in", &ref_ffn_in, &fused.ffn_in),
        ("ffn_inj", &ref_ffn_inj, &fused.ffn_inject),
        ("router", &ref_router, &fused.router_logits),
    ] {
        let err = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-4, "linear_hc_fused mismatch for {name}: max_err={err}");
    }
}

#[test]
fn gdn_batch_with_t0_snapshot_restores_exact_state() {
    let eng = shared_gpu_engine();
    let (emb_dim, h_k, h_v, s_k, s_v, d_conv, eps) = (64usize, 4usize, 32usize, 32usize, 64usize, 4usize, 1e-6f32);
    let n_qkv = 2 * h_k * s_k + h_v * s_v;
    let v_dim = h_v * s_v;
    let qkvz_dim = n_qkv + v_dim;
    let ba_dim = 2 * h_v;

    let make_f32_buf = |label: &str, len: usize, scale: f32, bias: usize| -> wgpu::Buffer {
        let data: Vec<f32> = (0..len)
            .map(|i| (((i * 11 + bias) % 29) as f32 - 14.0) * scale)
            .collect();
        eng.upload_storage_bytes(label, bytemuck::cast_slice(&data))
    };

    let qkv_buf = make_f32_buf("snap_qkv", qkvz_dim * emb_dim, 0.02, 1);
    let ba_buf = make_f32_buf("snap_ba", ba_dim * emb_dim, 0.02, 3);
    let out_buf = make_f32_buf("snap_out", emb_dim * v_dim, 0.02, 5);
    let c1d_buf = make_f32_buf("snap_c1d", n_qkv * d_conv, 0.03, 7);
    let meta: Vec<f32> = (0..(2 * h_v + s_v))
        .map(|i| if i < h_v { 0.05 } else if i < 2 * h_v { -0.4 } else { 1.0 })
        .collect();
    let meta_buf = eng.upload_storage_bytes("snap_meta", bytemuck::cast_slice(&meta));
    let gdn_w = prom_infer::GdnGpuLayerWeights {
        qkv_gate_buf: &qkv_buf,
        qkv_gate_ty: GgmlType::F32,
        beta_alpha_buf: &ba_buf,
        beta_alpha_ty: GgmlType::F32,
        conv1d_w_buf: &c1d_buf,
        meta_buf: &meta_buf,
        ssm_out_buf: &out_buf,
        ssm_out_ty: GgmlType::F32,
    };

    let conv_hist_len = (d_conv - 1) * n_qkv;
    let ssm_len = h_v * s_v * s_v;
    let st_ref = eng.new_gdn_layer_state(conv_hist_len, ssm_len);
    let st_spec = eng.new_gdn_layer_state(conv_hist_len, ssm_len);
    let snap_t0 = eng.new_gdn_layer_state(conv_hist_len, ssm_len);
    let mut gsc = eng.new_gdn_scratch(4, emb_dim, n_qkv, v_dim, ba_dim);

    let x0: Vec<f32> = (0..emb_dim).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let x1_wrong: Vec<f32> = (0..emb_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.07).collect();
    let x2_right: Vec<f32> = (0..emb_dim).map(|i| ((i % 17) as f32 - 8.0) * 0.04).collect();

    // Oracle: step x0 then x2_right
    let _ = eng
        .compute_linear_attn_gpu(&mut gsc, &st_ref, &gdn_w, &x0, 1, h_k, h_v, s_k, s_v, d_conv, eps)
        .unwrap();
    let ref_out2 = eng
        .compute_linear_attn_gpu(&mut gsc, &st_ref, &gdn_w, &x2_right, 1, h_k, h_v, s_k, s_v, d_conv, eps)
        .unwrap();

    // Speculative [x0, x1_wrong] with mid-pass t0 snapshot, rollback, then step x2_right
    let mut pair = x0.clone();
    pair.extend_from_slice(&x1_wrong);
    let _ = eng
        .compute_linear_attn_gpu_with_snaps(
            &mut gsc,
            &st_spec,
            &gdn_w,
            &pair,
            2,
            h_k,
            h_v,
            s_k,
            s_v,
            d_conv,
            eps,
            &[&snap_t0],
        )
        .unwrap();
    eng.copy_gdn_states(&[(&snap_t0, &st_spec)]);
    let spec_out2 = eng
        .compute_linear_attn_gpu(&mut gsc, &st_spec, &gdn_w, &x2_right, 1, h_k, h_v, s_k, s_v, d_conv, eps)
        .unwrap();

    let err = ref_out2
        .iter()
        .zip(&spec_out2)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err < 1e-4, "GDN snapshot rollback mismatch: max_err={err}");
}

#[test]
fn full_attn_gpu_and_fused_hc_head_match_cpu_oracle() {
    let eng = shared_gpu_engine();
    let (hc, emb_dim, low_rank, n_exp) = (4usize, 64usize, 8usize, 8usize);
    let hc_dim = hc * emb_dim;
    let stride = low_rank + hc;
    let (n_heads, n_kv_heads, head_dim, rope_dim, vocab) = (4usize, 2usize, 64usize, 32usize, 64usize);
    let q_rows = n_heads * 2 * head_dim; // gated_q = true
    let kv_dim = n_kv_heads * head_dim;
    let ctx_dim = n_heads * head_dim;
    let (eps, freq_base) = (1e-6f32, 10000.0f32);

    let make_buf = |label: &str, len: usize, scale: f32, bias: usize| -> (Vec<f32>, wgpu::Buffer) {
        let data: Vec<f32> = (0..len)
            .map(|i| (((i * 13 + bias) % 37) as f32 - 18.0) * scale)
            .collect();
        let buf = eng.upload_storage_bytes(label, bytemuck::cast_slice(&data));
        (data, buf)
    };

    let (anorm, anorm_buf) = make_buf("fa_anorm", hc_dim, 0.05, 1);
    let (adown, adown_buf) = make_buf("fa_adown", stride * hc_dim, 0.02, 2);
    let (aup, aup_buf) = make_buf("fa_aup", hc_dim * low_rank, 0.03, 3);
    let (fnorm, fnorm_buf) = make_buf("fa_fnorm", hc_dim, 0.05, 4);
    let (fdown, fdown_buf) = make_buf("fa_fdown", stride * hc_dim, 0.02, 5);
    let (fup, fup_buf) = make_buf("fa_fup", hc_dim * low_rank, 0.03, 6);
    let (router_w, router_buf) = make_buf("fa_router", n_exp * emb_dim, 0.02, 7);
    let (qw, q_buf) = make_buf("fa_q", q_rows * emb_dim, 0.02, 8);
    let (kw, k_buf) = make_buf("fa_k", kv_dim * emb_dim, 0.02, 9);
    let (vw, v_buf) = make_buf("fa_v", kv_dim * emb_dim, 0.02, 10);
    let (ow, o_buf) = make_buf("fa_o", emb_dim * ctx_dim, 0.02, 11);
    let (qk_norm, qk_norm_buf) = make_buf("fa_qkn", 2 * head_dim, 0.04, 12);
    let (hnorm, hnorm_buf) = make_buf("fa_hnorm", hc_dim, 0.05, 13);
    let (hdown, hdown_buf) = make_buf("fa_hdown", low_rank * hc_dim, 0.02, 14);
    let (hup, hup_buf) = make_buf("fa_hup", hc_dim * low_rank, 0.03, 15);
    let (out_w, out_buf) = make_buf("fa_out", vocab * emb_dim, 0.02, 16);

    let attn_job = prom_infer::HcMixGpuJob {
        hc, emb_dim, low_rank, rms_eps: eps,
        norm_buf: &anorm_buf, down_buf: &adown_buf, down_ty: GgmlType::F32, has_inject: true,
        up_buf: &aup_buf, up_ty: GgmlType::F32, router: None,
    };
    let ffn_job = prom_infer::HcMixGpuJob {
        hc, emb_dim, low_rank, rms_eps: eps,
        norm_buf: &fnorm_buf, down_buf: &fdown_buf, down_ty: GgmlType::F32, has_inject: true,
        up_buf: &fup_buf, up_ty: GgmlType::F32, router: Some((&router_buf, GgmlType::F32, n_exp)),
    };
    let head_job = prom_infer::HcMixGpuJob {
        hc, emb_dim, low_rank, rms_eps: eps,
        norm_buf: &hnorm_buf, down_buf: &hdown_buf, down_ty: GgmlType::F32, has_inject: false,
        up_buf: &hup_buf, up_ty: GgmlType::F32, router: None,
    };
    let fw = prom_infer::FullAttnGpuWeights {
        q_buf: &q_buf, q_ty: GgmlType::F32, q_rows,
        k_buf: &k_buf, k_ty: GgmlType::F32,
        v_buf: &v_buf, v_ty: GgmlType::F32,
        o_buf: &o_buf, o_ty: GgmlType::F32,
        qk_norm_buf: &qk_norm_buf,
        gated_q: true, has_q_norm: true, has_k_norm: true,
    };

    let mut fsc = eng.new_full_attn_scratch(8, emb_dim, n_heads, n_kv_heads, head_dim, rope_dim);
    let mut kv_st = eng.new_full_attn_gpu_state(64, kv_dim);

    let mut cpu_k_cache = Vec::<f32>::new();
    let mut cpu_v_cache = Vec::<f32>::new();

    for step in 0..3usize {
        let f32_gemv = |w: &[f32], x: &[f32], rows: usize, k: usize| -> Vec<f32> {
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            prom_infer::gemv_f32_cpu(&bytes, x, rows, k)
        };
        let x_hc: Vec<f32> = (0..hc_dim).map(|i| (((i + step * 7) % 23) as f32 - 11.0) * 0.04).collect();
        let cpu_hc_mix = |x: &[f32], norm: &[f32], down: &[f32], up: &[f32], has_inj: bool| -> (Vec<f32>, Vec<f32>) {
            let xn = prom_infer::qwen4_moe::grouped_rmsnorm(x, norm, hc, emb_dim, eps);
            let rows = if has_inj { low_rank + hc } else { low_rank };
            let li = f32_gemv(down, &xn, rows, hc_dim);
            let inv_hc = 1.0 / (hc as f32);
            let lo: Vec<f32> = li[..low_rank].iter().map(|&v| { let s = v * inv_hc; s / (1.0 + (-s).exp()) }).collect();
            let inj: Vec<f32> = if has_inj { li[low_rank..].iter().map(|&v| v * inv_hc).collect() } else { Vec::new() };
            let gate = f32_gemv(up, &lo, hc_dim, low_rank);
            let mut mixed = vec![0.0f32; emb_dim];
            for c in 0..hc {
                for (d, m) in mixed.iter_mut().enumerate() {
                    let i = c * emb_dim + d;
                    *m += xn[i] * (1.0 / (1.0 + (-gate[i]).exp())) * inv_hc;
                }
            }
            (mixed, inj)
        };

        let mut cpu_res = x_hc.clone();
        let (attn_in, attn_inj) = cpu_hc_mix(&cpu_res, &anorm, &adown, &aup, true);
        let qf = f32_gemv(&qw, &attn_in, q_rows, emb_dim);
        let kf = f32_gemv(&kw, &attn_in, kv_dim, emb_dim);
        let vf = f32_gemv(&vw, &attn_in, kv_dim, emb_dim);

        let mut qh = vec![0.0f32; ctx_dim];
        let mut qg = vec![0.0f32; ctx_dim];
        for h in 0..n_heads {
            let s = &qf[h * 2 * head_dim..h * 2 * head_dim + head_dim];
            let n = prom_infer::qwen4_moe::grouped_rmsnorm(s, &qk_norm[..head_dim], 1, head_dim, eps);
            let dst = &mut qh[h * head_dim..(h + 1) * head_dim];
            dst.copy_from_slice(&n);
            prom_infer::rope_neox_inplace(&mut dst[..rope_dim], step, freq_base);
            qg[h * head_dim..(h + 1) * head_dim].copy_from_slice(&qf[h * 2 * head_dim + head_dim..(h + 1) * 2 * head_dim]);
        }
        let mut k_roped = vec![0.0f32; kv_dim];
        for h in 0..n_kv_heads {
            let n = prom_infer::qwen4_moe::grouped_rmsnorm(&kf[h * head_dim..(h + 1) * head_dim], &qk_norm[head_dim..], 1, head_dim, eps);
            let dst = &mut k_roped[h * head_dim..(h + 1) * head_dim];
            dst.copy_from_slice(&n);
            prom_infer::rope_neox_inplace(&mut dst[..rope_dim], step, freq_base);
        }
        cpu_k_cache.extend_from_slice(&k_roped);
        cpu_v_cache.extend_from_slice(&vf);
        let seq_len = step + 1;
        let gqa = n_heads / n_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut ctx_cpu = vec![0.0f32; ctx_dim];
        for h in 0..n_heads {
            let kv_h = h / gqa;
            let mut sc = vec![0.0f32; seq_len];
            for (t, s_val) in sc.iter_mut().enumerate() {
                let kb = t * kv_dim + kv_h * head_dim;
                let dot: f32 = (0..head_dim).map(|d| qh[h * head_dim + d] * cpu_k_cache[kb + d]).sum();
                *s_val = dot * scale;
            }
            prom_infer::softmax_inplace(&mut sc);
            for d in 0..head_dim {
                let sum_v: f32 = (0..seq_len).map(|t| sc[t] * cpu_v_cache[t * kv_dim + kv_h * head_dim + d]).sum();
                ctx_cpu[h * head_dim + d] = sum_v * (1.0 / (1.0 + (-qg[h * head_dim + d]).exp()));
            }
        }
        let o_cpu = f32_gemv(&ow, &ctx_cpu, emb_dim, ctx_dim);
        prom_infer::qwen4_moe::hc_combine_inplace(&mut cpu_res, &o_cpu, &attn_inj, hc, emb_dim);
        let (cpu_ffn_in, cpu_ffn_inj) = cpu_hc_mix(&cpu_res, &fnorm, &fdown, &fup, true);
        let cpu_router = f32_gemv(&router_w, &cpu_ffn_in, n_exp, emb_dim);

        let gpu_out = eng
            .compute_full_hc_fused_step(&x_hc, &attn_job, &mut fsc, &mut kv_st, &fw, step, seq_len, freq_base, &ffn_job)
            .unwrap();
        for (name, a, b) in [
            ("res_hc", &cpu_res, &gpu_out.res_hc),
            ("ffn_in", &cpu_ffn_in, &gpu_out.ffn_in),
            ("ffn_inj", &cpu_ffn_inj, &gpu_out.ffn_inject),
            ("router", &cpu_router, &gpu_out.router_logits),
        ] {
            let err = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-4, "full_hc_fused step={step} {name} mismatch: err={err}");
        }

        let (head_emb, _) = cpu_hc_mix(&cpu_res, &hnorm, &hdown, &hup, false);
        let cpu_logits = f32_gemv(&out_w, &head_emb, vocab, emb_dim);
        let gpu_logits = eng
            .compute_hc_head_and_logits_gpu(&gpu_out.res_hc, &head_job, &out_buf, GgmlType::F32, vocab)
            .unwrap();
        let l_err = cpu_logits.iter().zip(&gpu_logits).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(l_err < 1e-4, "hc_head_logits step={step} mismatch: err={l_err}");
    }
}

#[test]
fn qwen4_vision_bf16_mmproj_and_imrope_gpu_match_cpu_oracle() {
    let eng = shared_gpu_engine();

    // 1. Test 3D IMROPE in compute_full_attn_batch_gpu_ex vs CPU rope_imrope_inplace oracle.
    let (n_heads, n_kv_heads, head_dim, rope_dim) = (4usize, 2usize, 16usize, 12usize);
    let sections = [2usize, 2, 2, 0];
    let kv_dim = n_kv_heads * head_dim;
    let ctx_dim = n_heads * head_dim;
    let q_rows = n_heads * 2 * head_dim;
    let eps = 1e-6f32;
    let freq_base = 10_000_000.0f32;
    let m = 3usize;
    let coords = [[0usize, 0, 0], [1, 1, 0], [1, 2, 3]];

    let q_all: Vec<f32> = (0..m * q_rows).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let k_all: Vec<f32> = (0..m * kv_dim).map(|i| ((i % 17) as f32 - 8.0) * 0.06).collect();
    let v_all: Vec<f32> = (0..m * kv_dim).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();
    let qk_norm: Vec<f32> = (0..2 * head_dim).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
    let qk_norm_buf = eng.upload_storage_bytes("imrope_qk_norm", bytemuck::cast_slice(&qk_norm));

    let mut fsc = eng.new_full_attn_scratch(8, ctx_dim, n_heads, n_kv_heads, head_dim, rope_dim);
    let mut kv_st = eng.new_full_attn_gpu_state(32, kv_dim);
    let ctx_gpu = eng
        .compute_full_attn_batch_gpu_ex(
            &mut fsc, &mut kv_st, &qk_norm_buf, true, true, true,
            &q_all, &k_all, &v_all, m, 0, eps, freq_base, Some((&coords, sections)),
        )
        .unwrap();

    let mut cpu_k_cache = vec![0.0f32; m * kv_dim];
    let mut q_h = vec![0.0f32; m * ctx_dim];
    let mut q_g = vec![0.0f32; m * ctx_dim];
    for t in 0..m {
        for h in 0..n_heads {
            let s = &q_all[t * q_rows + h * 2 * head_dim..t * q_rows + h * 2 * head_dim + head_dim];
            let n = prom_infer::qwen4_moe::grouped_rmsnorm(s, &qk_norm[..head_dim], 1, head_dim, eps);
            let d = &mut q_h[t * ctx_dim + h * head_dim..t * ctx_dim + (h + 1) * head_dim];
            d.copy_from_slice(&n);
            prom_infer::rope_imrope_inplace(&mut d[..rope_dim], coords[t], freq_base, sections);
            q_g[t * ctx_dim + h * head_dim..t * ctx_dim + (h + 1) * head_dim]
                .copy_from_slice(&q_all[t * q_rows + h * 2 * head_dim + head_dim..t * q_rows + (h + 1) * 2 * head_dim]);
        }
        for h in 0..n_kv_heads {
            let s = &k_all[t * kv_dim + h * head_dim..t * kv_dim + (h + 1) * head_dim];
            let n = prom_infer::qwen4_moe::grouped_rmsnorm(s, &qk_norm[head_dim..], 1, head_dim, eps);
            let d = &mut cpu_k_cache[t * kv_dim + h * head_dim..t * kv_dim + (h + 1) * head_dim];
            d.copy_from_slice(&n);
            prom_infer::rope_imrope_inplace(&mut d[..rope_dim], coords[t], freq_base, sections);
        }
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    let gqa = n_heads / n_kv_heads;
    let mut ctx_cpu = vec![0.0f32; m * ctx_dim];
    for t in 0..m {
        for h in 0..n_heads {
            let kv_h = h / gqa;
            let mut sc = vec![0.0f32; t + 1];
            for (tau, sc_slot) in sc.iter_mut().enumerate() {
                let kb = tau * kv_dim + kv_h * head_dim;
                *sc_slot = (0..head_dim).map(|d| q_h[t * ctx_dim + h * head_dim + d] * cpu_k_cache[kb + d]).sum::<f32>() * scale;
            }
            prom_infer::softmax_inplace(&mut sc);
            for d in 0..head_dim {
                let sv: f32 = (0..=t).map(|tau| sc[tau] * v_all[tau * kv_dim + kv_h * head_dim + d]).sum();
                ctx_cpu[t * ctx_dim + h * head_dim + d] = sv * (1.0 / (1.0 + (-q_g[t * ctx_dim + h * head_dim + d]).exp()));
            }
        }
    }
    let im_err = ctx_cpu.iter().zip(&ctx_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(im_err < 1e-4, "3D IMROPE FullAttn GPU vs CPU mismatch: {im_err}");

    // 2. Test synthetic BF16 mmproj (qwen3vl_merger) GGUF load + CPU vs GPU encode_image parity.
    let emb = 16usize;
    let ffn = 32usize;
    let n_blk = 2usize;
    let vh = 2usize;
    let ps = 2usize;
    let ms = 2usize;
    let img_sz = 8usize;
    let proj_dim = 16usize;
    let pos_side = 4usize;

    let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
    let mut kv = Vec::<u8>::new();
    let push_s = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let mut kv_n = 0u64;
    let add_str = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: &str| {
        push_s(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_s(buf, v);
        *cnt += 1;
    };
    let add_u32 = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: u32| {
        push_s(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
        *cnt += 1;
    };
    add_str(&mut kv, &mut kv_n, "general.architecture", "clip");
    add_str(&mut kv, &mut kv_n, "clip.projector_type", "qwen3vl_merger");
    add_u32(&mut kv, &mut kv_n, "clip.vision.embedding_length", emb as u32);
    add_u32(&mut kv, &mut kv_n, "clip.vision.feed_forward_length", ffn as u32);
    add_u32(&mut kv, &mut kv_n, "clip.vision.block_count", n_blk as u32);
    add_u32(&mut kv, &mut kv_n, "clip.vision.attention.head_count", vh as u32);
    add_u32(&mut kv, &mut kv_n, "clip.vision.patch_size", ps as u32);
    add_u32(&mut kv, &mut kv_n, "clip.vision.spatial_merge_size", ms as u32);
    add_u32(&mut kv, &mut kv_n, "clip.vision.image_size", img_sz as u32);
    add_u32(&mut kv, &mut kv_n, "clip.vision.projection_dim", proj_dim as u32);

    struct TenSpec {
        name: String,
        dims: Vec<u64>,
        gty: u32,
        bytes: Vec<u8>,
    }
    let mut tens = Vec::<TenSpec>::new();
    let add_f32 = |out: &mut Vec<TenSpec>, name: &str, dims: Vec<u64>, seed: usize| {
        let n: usize = dims.iter().map(|&d| d as usize).product();
        let mut b = Vec::with_capacity(n * 4);
        for i in 0..n {
            let v = if name.contains("ln") && name.ends_with(".weight") {
                1.0
            } else if name.ends_with(".bias") {
                ((i + seed) % 5) as f32 * 0.01
            } else {
                (((i + seed) % 13) as f32 - 6.0) * 0.03
            };
            b.extend_from_slice(&v.to_le_bytes());
        }
        out.push(TenSpec { name: name.to_string(), dims, gty: 0, bytes: b });
    };
    let add_bf16 = |out: &mut Vec<TenSpec>, name: &str, cols: usize, rows: usize, seed: usize| {
        let n = cols * rows;
        let mut b = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (((i * 7 + seed) % 17) as f32 - 8.0) * 0.02;
            b.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out.push(TenSpec { name: name.to_string(), dims: vec![cols as u64, rows as u64], gty: 30, bytes: b });
    };

    add_f32(&mut tens, "v.patch_embd.weight", vec![ps as u64, ps as u64, 3, emb as u64], 1);
    add_f32(&mut tens, "v.patch_embd.weight.1", vec![ps as u64, ps as u64, 3, emb as u64], 2);
    add_f32(&mut tens, "v.patch_embd.bias", vec![emb as u64], 3);
    add_f32(&mut tens, "v.position_embd.weight", vec![emb as u64, (pos_side * pos_side) as u64], 4);
    add_f32(&mut tens, "v.post_ln.weight", vec![emb as u64], 5);
    add_f32(&mut tens, "v.post_ln.bias", vec![emb as u64], 6);
    add_bf16(&mut tens, "mm.0.weight", emb * 4, emb * 4, 7);
    add_f32(&mut tens, "mm.0.bias", vec![(emb * 4) as u64], 8);
    add_bf16(&mut tens, "mm.2.weight", emb * 4, proj_dim, 9);
    add_f32(&mut tens, "mm.2.bias", vec![proj_dim as u64], 10);
    for l in 0..n_blk {
        add_f32(&mut tens, &format!("v.blk.{l}.ln1.weight"), vec![emb as u64], 20 + l);
        add_f32(&mut tens, &format!("v.blk.{l}.ln1.bias"), vec![emb as u64], 30 + l);
        add_bf16(&mut tens, &format!("v.blk.{l}.attn_qkv.weight"), emb, emb * 3, 40 + l);
        add_f32(&mut tens, &format!("v.blk.{l}.attn_qkv.bias"), vec![(emb * 3) as u64], 50 + l);
        add_bf16(&mut tens, &format!("v.blk.{l}.attn_out.weight"), emb, emb, 60 + l);
        add_f32(&mut tens, &format!("v.blk.{l}.attn_out.bias"), vec![emb as u64], 70 + l);
        add_f32(&mut tens, &format!("v.blk.{l}.ln2.weight"), vec![emb as u64], 80 + l);
        add_f32(&mut tens, &format!("v.blk.{l}.ln2.bias"), vec![emb as u64], 90 + l);
        add_bf16(&mut tens, &format!("v.blk.{l}.ffn_up.weight"), emb, ffn, 100 + l);
        add_f32(&mut tens, &format!("v.blk.{l}.ffn_up.bias"), vec![ffn as u64], 110 + l);
        add_bf16(&mut tens, &format!("v.blk.{l}.ffn_down.weight"), ffn, emb, 120 + l);
        add_f32(&mut tens, &format!("v.blk.{l}.ffn_down.bias"), vec![emb as u64], 130 + l);
    }

    let mut infos = Vec::<u8>::new();
    let mut data = Vec::<u8>::new();
    for t in &tens {
        let off = data.len() as u64;
        push_s(&mut infos, &t.name);
        infos.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            infos.extend_from_slice(&d.to_le_bytes());
        }
        infos.extend_from_slice(&t.gty.to_le_bytes());
        infos.extend_from_slice(&off.to_le_bytes());
        data.extend_from_slice(&t.bytes);
        while data.len() % 32 != 0 {
            data.push(0);
        }
    }

    let tmp_mm = std::env::temp_dir().join(format!("prom_test_mmproj_{}.gguf", std::process::id()));
    {
        let mut f = std::fs::File::create(&tmp_mm).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&(tens.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&kv_n.to_le_bytes()).unwrap();
        f.write_all(&kv).unwrap();
        f.write_all(&infos).unwrap();
        let cur = 24 + kv.len() + infos.len();
        let pad = (32 - (cur % 32)) % 32;
        f.write_all(&vec![0u8; pad]).unwrap();
        f.write_all(&data).unwrap();
    }

    let vis_cpu = prom_infer::Qwen4VisionModel::load(&tmp_mm, None).unwrap();
    let vis_gpu = prom_infer::Qwen4VisionModel::load(&tmp_mm, Some(&eng)).unwrap();
    let _ = std::fs::remove_file(&tmp_mm);

    let img = prom_infer::DecodedRgbImage {
        width: 12,
        height: 8,
        rgb: (0..12 * 8 * 3).map(|i| ((i * 37) % 255) as u8).collect(),
    };
    let enc_cpu = vis_cpu.encode_image(&img, None).unwrap();
    let enc_gpu = vis_gpu.encode_image(&img, Some(&eng)).unwrap();
    assert_eq!(enc_cpu.grid_h, enc_gpu.grid_h);
    assert_eq!(enc_cpu.grid_w, enc_gpu.grid_w);
    assert_eq!(enc_cpu.embeddings.len(), enc_gpu.embeddings.len());
    let verr = enc_cpu.embeddings.iter().zip(&enc_gpu.embeddings).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(verr < 1e-4, "Qwen4Vision BF16 GPU vs CPU mismatch: {verr}");

    // 3. Test OpenAI multimodal ChatML rendering.
    let msgs = vec![serde_json::json!({
        "role": "user",
        "content": [
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAA=" } },
            { "type": "text", "text": "What color is the square?" }
        ]
    })];
    let (rendered, imgs) = prom_infer::openai_server::render_chatml_multimodal(&msgs, &[], true, true);
    assert_eq!(imgs, vec!["data:image/png;base64,AAA="]);
    assert!(rendered.contains("<prom_image>What color is the square?"));
}

#[test]
fn chained_gpu_res_hc_and_bind_cache_match_oracle() {
    let eng = exclusive_gpu_engine();
    let (hc, emb_dim, low_rank) = (2usize, 64usize, 16usize);
    let (hc_dim, n_heads, n_kv_heads, head_dim, rope_dim) = (hc * emb_dim, 2usize, 1usize, 32usize, 16usize);
    let (ctx_dim, kv_dim, q_rows) = (n_heads * head_dim, n_kv_heads * head_dim, n_heads * 2 * head_dim);
    let (ffn_dim, n_exp, vocab, eps, freq_base) = (64usize, 4usize, 32usize, 1e-6f32, 10_000.0f32);
    let stride = low_rank + hc;

    let mk_f = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| (((i * 11 + seed) % 23) as f32 - 11.0) * 0.03).collect()
    };
    let mk_q8 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let bpr = cols / 32;
        let mut out = vec![0u8; rows * bpr * 34];
        for r in 0..rows {
            for b in 0..bpr {
                let off = (r * bpr + b) * 34;
                out[off..off + 2].copy_from_slice(&0x2E00u16.to_le_bytes());
                for j in 0..32 {
                    let q = (((r + b + j + seed) % 7) as i8) - 3;
                    out[off + 2 + j] = q as u8;
                }
            }
        }
        out
    };
    let up_w = |buf: &[f32]| eng.upload_storage_bytes("ch_f32", bytemuck::cast_slice(buf));

    let anorm = mk_f(hc_dim, 1);
    let adown = mk_f(stride * hc_dim, 2);
    let aup = mk_f(hc_dim * low_rank, 3);
    let fnorm = mk_f(hc_dim, 4);
    let fdown = mk_f(stride * hc_dim, 5);
    let fup = mk_f(hc_dim * low_rank, 6);
    let router_w = mk_f(n_exp * emb_dim, 7);
    let hnorm = mk_f(hc_dim, 8);
    let hdown = mk_f(low_rank * hc_dim, 9);
    let hup = mk_f(hc_dim * low_rank, 10);
    let out_w = mk_f(vocab * emb_dim, 11);

    let qw = mk_f(q_rows * emb_dim, 12);
    let kw = mk_f(kv_dim * emb_dim, 13);
    let vw = mk_f(kv_dim * emb_dim, 14);
    let ow = mk_f(emb_dim * ctx_dim, 15);
    let qkn = vec![1.0f32; 2 * head_dim];

    let g_q8 = mk_q8(ffn_dim, emb_dim, 16);
    let u_q8 = mk_q8(ffn_dim, emb_dim, 17);
    let d_q8 = mk_q8(emb_dim, ffn_dim, 18);
    let g_buf = eng.upload_storage_bytes("ch_g", &g_q8);
    let u_buf = eng.upload_storage_bytes("ch_u", &u_q8);
    let d_buf = eng.upload_storage_bytes("ch_d", &d_q8);

    let (anb, adb, aub) = (up_w(&anorm), up_w(&adown), up_w(&aup));
    let (fnb, fdb, fub, rbuf) = (up_w(&fnorm), up_w(&fdown), up_w(&fup), up_w(&router_w));
    let (hnb, hdb, hub, obuf_w) = (up_w(&hnorm), up_w(&hdown), up_w(&hup), up_w(&out_w));
    let (qb, kb, vb, ob, qkb) = (up_w(&qw), up_w(&kw), up_w(&vw), up_w(&ow), up_w(&qkn));

    let attn_job = prom_infer::HcMixGpuJob {
        hc, emb_dim, low_rank, rms_eps: eps, norm_buf: &anb, down_buf: &adb, down_ty: GgmlType::F32,
        has_inject: true, up_buf: &aub, up_ty: GgmlType::F32, router: None,
    };
    let ffn_job = prom_infer::HcMixGpuJob {
        hc, emb_dim, low_rank, rms_eps: eps, norm_buf: &fnb, down_buf: &fdb, down_ty: GgmlType::F32,
        has_inject: true, up_buf: &fub, up_ty: GgmlType::F32, router: Some((&rbuf, GgmlType::F32, n_exp)),
    };
    let head_job = prom_infer::HcMixGpuJob {
        hc, emb_dim, low_rank, rms_eps: eps, norm_buf: &hnb, down_buf: &hdb, down_ty: GgmlType::F32,
        has_inject: false, up_buf: &hub, up_ty: GgmlType::F32, router: None,
    };
    let fw = prom_infer::FullAttnGpuWeights {
        q_buf: &qb, q_ty: GgmlType::F32, q_rows, k_buf: &kb, k_ty: GgmlType::F32,
        v_buf: &vb, v_ty: GgmlType::F32, o_buf: &ob, o_ty: GgmlType::F32,
        qk_norm_buf: &qkb, gated_q: true, has_q_norm: true, has_k_norm: true,
    };

    let mut fsc_ref = eng.new_full_attn_scratch(8, emb_dim, n_heads, n_kv_heads, head_dim, rope_dim);
    let mut kv_ref = eng.new_full_attn_gpu_state(32, kv_dim);
    let mut moe_sc_ref = eng.new_moe_scratch_batched(2, 1, emb_dim, ffn_dim);

    let mut fsc_ch = eng.new_full_attn_scratch(8, emb_dim, n_heads, n_kv_heads, head_dim, rope_dim);
    let mut kv_ch = eng.new_full_attn_gpu_state(32, kv_dim);
    let mut moe_sc_ch = eng.new_moe_scratch_batched(2, 1, emb_dim, ffn_dim);

    let slot = prom_infer::GpuMoeExpert::whole(1.0, &g_buf, GgmlType::Q8_0, &u_buf, GgmlType::Q8_0, &d_buf, GgmlType::Q8_0);

    for step in 0..3usize {
        let x_hc = mk_f(hc_dim, 50 + step);
        // Un-chained reference path: Layer A -> MoE -> Layer B -> Head
        let o1_ref = eng.compute_full_hc_fused_step(&x_hc, &attn_job, &mut fsc_ref, &mut kv_ref, &fw, step, step + 1, freq_base, &ffn_job).unwrap();
        let moe1_ref = eng.compute_moe_batch_gpu(&mut moe_sc_ref, &[&o1_ref.ffn_in], &[std::slice::from_ref(&slot)]).unwrap();
        let mut rh_ref = o1_ref.res_hc;
        prom_infer::qwen4_moe::hc_combine_inplace(&mut rh_ref, &moe1_ref, &o1_ref.ffn_inject, hc, emb_dim);
        let logits_ref = eng.compute_hc_head_and_logits_gpu(&rh_ref, &head_job, &obuf_w, GgmlType::F32, vocab).unwrap();

        // Chained zero-copy GPU path: Layer A -> non-blocking MoE+hc_combine -> Head reading sc.x_buf directly
        let o1_ch = eng.compute_full_hc_fused_step_ex(Some(&x_hc), false, &attn_job, &mut fsc_ch, &mut kv_ch, &fw, step, step + 1, freq_base, &ffn_job).unwrap();
        assert!(o1_ch.res_hc.is_empty() && o1_ch.ffn_inject.is_empty());
        assert!((o1_ch.ffn_in.iter().zip(&o1_ref.ffn_in).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)) < 1e-5);
        eng.compute_moe_fused_chained_hc_gpu(&mut moe_sc_ch, std::slice::from_ref(&slot), hc).unwrap();
        let (logits_ch, rh_ch) = eng.compute_hc_head_and_logits_ex_gpu(None, &head_job, &obuf_w, GgmlType::F32, vocab, true).unwrap();

        let rh_err = rh_ref.iter().zip(&rh_ch).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let lg_err = logits_ref.iter().zip(&logits_ch).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(rh_err < 1e-4, "chained res_hc step={step} err={rh_err}");
        assert!(lg_err < 1e-4, "chained logits step={step} err={lg_err}");
    }
}

#[test]
fn wgpu_resident_1submit_and_batch_match_oracle() {
    use prom_infer::{
        FullAttnGpuWeights, GdnGpuLayerWeights, GgmlType, HcMixGpuJob, InferGpuEngine,
        ResidentAttnSpec, ResidentLayerSpec, ResidentSlab3, ResidentTokenConfig,
    };
    let eng = InferGpuEngine::new().expect("wgpu adapter");
    let (hc, emb_dim, ffn_dim, low_rank, n_exp, top_k, vocab) = (4usize, 256usize, 256usize, 8usize, 8usize, 2usize, 32usize);
    let (n_heads, n_kv_heads, head_dim, rope_dim) = (4usize, 2usize, 64usize, 64usize);
    let (h_k, h_v, s_k, s_v, d_conv) = (16usize, 32usize, 64usize, 64usize, 4usize);
    let n_qkv = 2 * h_k * s_k + h_v * s_v;
    let v_dim = h_v * s_v;
    let ba_dim = 2 * h_v;
    let q_rows = n_heads * head_dim * 2;
    let kv_dim = n_kv_heads * head_dim;
    let ctx_dim = n_heads * head_dim;
    let hc_dim = hc * emb_dim;
    let stride = low_rank + hc;
    let eps = 1e-6f32;
    let freq_base = 10000.0f32;

    let mk_f = |len: usize, seed: usize| -> Vec<f32> {
        (0..len).map(|i| (((i * 31 + seed * 17) % 53) as f32 - 26.0) * 0.025).collect()
    };
    let mk_q4k_bytes = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        assert!(cols % 256 == 0);
        let bpr = cols / 256;
        let mut out = vec![0u8; rows * bpr * 144];
        for r in 0..rows {
            for b in 0..bpr {
                let off = (r * bpr + b) * 144;
                let d_bits: u16 = 0x2E66;
                out[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                out[off + 2..off + 4].copy_from_slice(&0u16.to_le_bytes());
                out[off + 4..off + 16].fill(1);
                for q in 0..128 {
                    out[off + 16 + q] = (((r + q + seed) % 15) as u8) | ((((r * 3 + q + seed) % 15) as u8) << 4);
                }
            }
        }
        out
    };
    let mk_iq4xs_bytes = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        assert!(cols % 256 == 0);
        let bpr = cols / 256;
        let mut out = vec![0u8; rows * bpr * 136];
        for r in 0..rows {
            for b in 0..bpr {
                let off = (r * bpr + b) * 136;
                out[off..off + 2].copy_from_slice(&0x2E66u16.to_le_bytes());
                out[off + 2..off + 8].fill(0x21);
                for q in 0..128 {
                    out[off + 8 + q] = (((r * 5 + q + seed) % 15) as u8) | ((((r * 7 + q + seed) % 15) as u8) << 4);
                }
            }
        }
        out
    };
    let mk_q8_bytes = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        assert!(cols % 32 == 0);
        let bpr = cols / 32;
        let mut out = vec![0u8; rows * bpr * 34];
        for r in 0..rows {
            for b in 0..bpr {
                let off = (r * bpr + b) * 34;
                out[off..off + 2].copy_from_slice(&0x2E66u16.to_le_bytes());
                for q in 0..32 {
                    let v = (((r * 3 + q + seed) % 11) as i8) - 5;
                    out[off + 2 + q] = v as u8;
                }
            }
        }
        out
    };
    let up_w = |v: &[f32]| eng.upload_storage_bytes("res_w", bytemuck::cast_slice(v));

    let anorm = mk_f(hc_dim, 1);
    let adown = mk_f(stride * hc_dim, 2);
    let aup = mk_f(hc_dim * low_rank, 3);
    let fnorm = mk_f(hc_dim, 4);
    let fdown = mk_f(stride * hc_dim, 5);
    let fup = mk_f(hc_dim * low_rank, 6);
    let r_w = mk_f(n_exp * emb_dim, 7);
    let hnorm = mk_f(hc_dim, 8);
    let hdown = mk_f(low_rank * hc_dim, 9);
    let hup = mk_f(hc_dim * low_rank, 10);
    let out_w = mk_f(vocab * emb_dim, 11);

    let (anb, adb, aub) = (up_w(&anorm), up_w(&adown), up_w(&aup));
    let (fnb, fdb, fub, rbuf) = (up_w(&fnorm), up_w(&fdown), up_w(&fup), up_w(&r_w));
    let (hnb, hdb, hub, obuf_w) = (up_w(&hnorm), up_w(&hdown), up_w(&hup), up_w(&out_w));

    // Shared expert (F32) + shexp gate
    let sh_inp = mk_f(emb_dim, 40);
    let sh_g = eng.upload_storage_bytes("sh_g", &mk_q8_bytes(ffn_dim, emb_dim, 41));
    let sh_u = eng.upload_storage_bytes("sh_u", &mk_q8_bytes(ffn_dim, emb_dim, 42));
    let sh_d = eng.upload_storage_bytes("sh_d", &mk_q8_bytes(emb_dim, ffn_dim, 43));
    let (sh_inpb, sh_gb, sh_ub, sh_db) = (up_w(&sh_inp), sh_g, sh_u, sh_d);

    // GDN layer weights (Q8_0 matrices to exercise gemm_q8_0!)
    let qkvz_b = eng.upload_storage_bytes("gdn_qkv", &mk_q8_bytes(n_qkv + v_dim, emb_dim, 13));
    let ba_b = eng.upload_storage_bytes("gdn_ba", &mk_q8_bytes(ba_dim, emb_dim, 14));
    let ssm_out_b = eng.upload_storage_bytes("gdn_out", &mk_q8_bytes(emb_dim, v_dim, 15));
    let conv_w = mk_f(n_qkv * d_conv, 16);
    let meta_w: Vec<f32> = (0..2 * h_v + s_v).map(|i| if i < 2 * h_v { -0.2 } else { 1.0 }).collect();
    let (conv_b, meta_b) = (up_w(&conv_w), up_w(&meta_w));

    // Full layer weights (Q8_0!)
    let qb = eng.upload_storage_bytes("fa_q", &mk_q8_bytes(q_rows, emb_dim, 17));
    let kb = eng.upload_storage_bytes("fa_k", &mk_q8_bytes(kv_dim, emb_dim, 18));
    let vb = eng.upload_storage_bytes("fa_v", &mk_q8_bytes(kv_dim, emb_dim, 19));
    let ob = eng.upload_storage_bytes("fa_o", &mk_q8_bytes(emb_dim, ctx_dim, 20));
    let qkn = vec![1.0f32; 2 * head_dim];
    let qkb = up_w(&qkn);

    // Slab of n_layers*n_exp experts (IQ4XS gate/up + Q4K down, matching Qwen4-35B!)
    let gu_slot_bytes = ffn_dim * (emb_dim / 256) * 136;
    let d_slot_bytes = emb_dim * (ffn_dim / 256) * 144;
    let n_layers = 2usize;
    let tot_slots = n_layers * n_exp;
    let spb = 6usize;
    let mut g_banks_bytes = vec![Vec::<u8>::new(); 3];
    let mut u_banks_bytes = vec![Vec::<u8>::new(); 3];
    let mut d_banks_bytes = vec![Vec::<u8>::new(); 3];
    let mut dir = vec![0u32; tot_slots];
    for il in 0..n_layers {
        for e in 0..n_exp {
            let sid = il * n_exp + e;
            dir[sid] = sid as u32;
            let gb = mk_iq4xs_bytes(ffn_dim, emb_dim, 100 + sid);
            let ub = mk_iq4xs_bytes(ffn_dim, emb_dim, 200 + sid);
            let db = mk_q4k_bytes(emb_dim, ffn_dim, 300 + sid);
            let bank = sid / spb;
            g_banks_bytes[bank].extend_from_slice(&gb);
            u_banks_bytes[bank].extend_from_slice(&ub);
            d_banks_bytes[bank].extend_from_slice(&db);
        }
    }
    let up_b = |b: &[u8]| eng.upload_storage_bytes("slab_b", if b.is_empty() { &[0u8; 256] } else { b });
    let g_bufs = [up_b(&g_banks_bytes[0]), up_b(&g_banks_bytes[1]), up_b(&g_banks_bytes[2])];
    let u_bufs = [up_b(&u_banks_bytes[0]), up_b(&u_banks_bytes[1]), up_b(&u_banks_bytes[2])];
    let d_bufs = [up_b(&d_banks_bytes[0]), up_b(&d_banks_bytes[1]), up_b(&d_banks_bytes[2])];
    let dir_buf = eng.upload_storage_bytes("dir", bytemuck::cast_slice(&dir));
    let slab3 = ResidentSlab3 {
        slots_per_bank: spb,
        g_words: gu_slot_bytes / 4,
        u_words: gu_slot_bytes / 4,
        d_words: d_slot_bytes / 4,
        g_banks: [&g_bufs[0], &g_bufs[1], &g_bufs[2]],
        u_banks: [&u_bufs[0], &u_bufs[1], &u_bufs[2]],
        d_banks: [&d_bufs[0], &d_bufs[1], &d_bufs[2]],
        dir_buf: &dir_buf,
    };

    let mk_attn = || HcMixGpuJob {
        hc, emb_dim, low_rank, rms_eps: eps, norm_buf: &anb, down_buf: &adb, down_ty: GgmlType::F32,
        has_inject: true, up_buf: &aub, up_ty: GgmlType::F32, router: None,
    };
    let mk_ffn = || HcMixGpuJob {
        hc, emb_dim, low_rank, rms_eps: eps, norm_buf: &fnb, down_buf: &fdb, down_ty: GgmlType::F32,
        has_inject: true, up_buf: &fub, up_ty: GgmlType::F32, router: Some((&rbuf, GgmlType::F32, n_exp)),
    };
    let head_job = HcMixGpuJob {
        hc, emb_dim, low_rank, rms_eps: eps, norm_buf: &hnb, down_buf: &hdb, down_ty: GgmlType::F32,
        has_inject: false, up_buf: &hub, up_ty: GgmlType::F32, router: None,
    };

    let m = 20usize;
    let x_seq = mk_f(m * hc_dim, 77);

    // Run 20x m=1 resident passes sequentially
    let mut gdn_sc1 = eng.new_gdn_scratch(24, emb_dim, n_qkv, v_dim, ba_dim);
    let mut fsc1 = eng.new_full_attn_scratch(24, emb_dim, n_heads, n_kv_heads, head_dim, rope_dim);
    let mut moe_sc1 = eng.new_moe_scratch_batched(top_k + 1, 24, emb_dim, ffn_dim);
    let gdn_st1 = eng.new_gdn_layer_state((d_conv - 1) * n_qkv, h_v * s_v * s_k);
    let mut kv_st1 = eng.new_full_attn_gpu_state(32, kv_dim);

    let mut logits_seq = Vec::new();
    let mut headx_seq = Vec::new();
    for t in 0..m {
        let mut lspecs = vec![
            ResidentLayerSpec {
                layer_idx: 0,
                attn_hc: mk_attn(),
                ffn_hc: mk_ffn(),
                attn: ResidentAttnSpec::Linear {
                    st: &gdn_st1,
                    w: GdnGpuLayerWeights {
                        qkv_gate_buf: &qkvz_b, qkv_gate_ty: GgmlType::Q8_0,
                        beta_alpha_buf: &ba_b, beta_alpha_ty: GgmlType::Q8_0,
                        conv1d_w_buf: &conv_b, meta_buf: &meta_b,
                        ssm_out_buf: &ssm_out_b, ssm_out_ty: GgmlType::Q8_0,
                    },
                },
                gdn_snaps: &[],
                gate_ty: GgmlType::IQ4XS, up_ty: GgmlType::IQ4XS, down_ty: GgmlType::Q4K,
                shexp_gate_inp: Some(&sh_inpb),
                shexp_gu: Some((&sh_gb, GgmlType::Q8_0, &sh_ub, GgmlType::Q8_0)),
                shexp_down: Some((&sh_db, GgmlType::Q8_0)),
            },
            ResidentLayerSpec {
                layer_idx: 1,
                attn_hc: mk_attn(),
                ffn_hc: mk_ffn(),
                attn: ResidentAttnSpec::Full {
                    kv_st: &mut kv_st1,
                    w: FullAttnGpuWeights {
                        q_buf: &qb, q_ty: GgmlType::Q8_0, q_rows,
                        k_buf: &kb, k_ty: GgmlType::Q8_0,
                        v_buf: &vb, v_ty: GgmlType::Q8_0,
                        o_buf: &ob, o_ty: GgmlType::Q8_0,
                        qk_norm_buf: &qkb, gated_q: true, has_q_norm: true, has_k_norm: true,
                    },
                },
                gdn_snaps: &[],
                gate_ty: GgmlType::IQ4XS, up_ty: GgmlType::IQ4XS, down_ty: GgmlType::Q4K,
                shexp_gate_inp: Some(&sh_inpb),
                shexp_gu: Some((&sh_gb, GgmlType::Q8_0, &sh_ub, GgmlType::Q8_0)),
                shexp_down: Some((&sh_db, GgmlType::Q8_0)),
            },
        ];
        let cfg1 = ResidentTokenConfig {
            hc, emb_dim, n_experts: n_exp, top_k, h_k, h_v, s_k, s_v, d_conv,
            pos: t, kv_write_len: t + 1, freq_base, vocab_size: vocab, head_out_ty: GgmlType::F32,
            readback_x_hc: true, batch_m: 1,
        };
        let (lg, hx) = eng.execute_resident_token_pass(
            Some(&x_seq[t * hc_dim..(t + 1) * hc_dim]),
            &cfg1, &slab3, &mut lspecs, &mut gdn_sc1, &mut fsc1, &mut moe_sc1,
            Some((&head_job, &obuf_w)),
        ).unwrap();
        kv_st1.len_tokens = t + 1;
        logits_seq.extend_from_slice(&lg);
        headx_seq.extend_from_slice(&hx);
    }

    // Run 1x m=20 batched resident pass
    let mut gdn_scm = eng.new_gdn_scratch(24, emb_dim, n_qkv, v_dim, ba_dim);
    let mut fscm = eng.new_full_attn_scratch(24, emb_dim, n_heads, n_kv_heads, head_dim, rope_dim);
    let mut moe_scm = eng.new_moe_scratch_batched(top_k + 1, 24, emb_dim, ffn_dim);
    let gdn_stm = eng.new_gdn_layer_state((d_conv - 1) * n_qkv, h_v * s_v * s_k);
    let mut kv_stm = eng.new_full_attn_gpu_state(32, kv_dim);
    let mut lspecsm = vec![
        ResidentLayerSpec {
            layer_idx: 0,
            attn_hc: mk_attn(),
            ffn_hc: mk_ffn(),
            attn: ResidentAttnSpec::Linear {
                st: &gdn_stm,
                w: GdnGpuLayerWeights {
                    qkv_gate_buf: &qkvz_b, qkv_gate_ty: GgmlType::Q8_0,
                    beta_alpha_buf: &ba_b, beta_alpha_ty: GgmlType::Q8_0,
                    conv1d_w_buf: &conv_b, meta_buf: &meta_b,
                    ssm_out_buf: &ssm_out_b, ssm_out_ty: GgmlType::Q8_0,
                },
            },
            gdn_snaps: &[],
            gate_ty: GgmlType::IQ4XS, up_ty: GgmlType::IQ4XS, down_ty: GgmlType::Q4K,
            shexp_gate_inp: Some(&sh_inpb),
            shexp_gu: Some((&sh_gb, GgmlType::Q8_0, &sh_ub, GgmlType::Q8_0)),
            shexp_down: Some((&sh_db, GgmlType::Q8_0)),
        },
        ResidentLayerSpec {
            layer_idx: 1,
            attn_hc: mk_attn(),
            ffn_hc: mk_ffn(),
            attn: ResidentAttnSpec::Full {
                kv_st: &mut kv_stm,
                w: FullAttnGpuWeights {
                    q_buf: &qb, q_ty: GgmlType::Q8_0, q_rows,
                    k_buf: &kb, k_ty: GgmlType::Q8_0,
                    v_buf: &vb, v_ty: GgmlType::Q8_0,
                    o_buf: &ob, o_ty: GgmlType::Q8_0,
                    qk_norm_buf: &qkb, gated_q: true, has_q_norm: true, has_k_norm: true,
                },
            },
            gdn_snaps: &[],
            gate_ty: GgmlType::IQ4XS, up_ty: GgmlType::IQ4XS, down_ty: GgmlType::Q4K,
            shexp_gate_inp: Some(&sh_inpb),
            shexp_gu: Some((&sh_gb, GgmlType::Q8_0, &sh_ub, GgmlType::Q8_0)),
            shexp_down: Some((&sh_db, GgmlType::Q8_0)),
        },
    ];
    let cfgm = ResidentTokenConfig {
        hc, emb_dim, n_experts: n_exp, top_k, h_k, h_v, s_k, s_v, d_conv,
        pos: 0, kv_write_len: m, freq_base, vocab_size: vocab, head_out_ty: GgmlType::F32,
        readback_x_hc: true, batch_m: m,
    };
    let (logits_bat, headx_bat) = eng.execute_resident_token_pass(
        Some(&x_seq),
        &cfgm, &slab3, &mut lspecsm, &mut gdn_scm, &mut fscm, &mut moe_scm,
        Some((&head_job, &obuf_w)),
    ).unwrap();

    let hx_scale = headx_seq.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    let lg_scale = logits_seq.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    let hx_err = headx_seq.iter().zip(&headx_bat).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let lg_err = logits_seq.iter().zip(&logits_bat).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(hx_err <= 1e-4 * hx_scale.max(1.0), "resident batch vs seq head_x err={hx_err} scale={hx_scale}");
    assert!(lg_err <= 1e-4 * lg_scale.max(1.0), "resident batch vs seq logits err={lg_err} scale={lg_scale}");

    // Also verify GPU AllArgmax across m=3 batch rows matches CPU row-by-row argmax of logits_bat.
    let gdn_st_am = eng.new_gdn_layer_state((d_conv - 1) * n_qkv, h_v * s_v * s_k);
    let mut kv_st_am = eng.new_full_attn_gpu_state(32, kv_dim);
    let mut lspecs_am = vec![
        ResidentLayerSpec {
            layer_idx: 0,
            attn_hc: mk_attn(),
            ffn_hc: mk_ffn(),
            attn: ResidentAttnSpec::Linear {
                st: &gdn_st_am,
                w: GdnGpuLayerWeights {
                    qkv_gate_buf: &qkvz_b, qkv_gate_ty: GgmlType::Q8_0,
                    beta_alpha_buf: &ba_b, beta_alpha_ty: GgmlType::Q8_0,
                    conv1d_w_buf: &conv_b, meta_buf: &meta_b,
                    ssm_out_buf: &ssm_out_b, ssm_out_ty: GgmlType::Q8_0,
                },
            },
            gdn_snaps: &[],
            gate_ty: GgmlType::IQ4XS, up_ty: GgmlType::IQ4XS, down_ty: GgmlType::Q4K,
            shexp_gate_inp: Some(&sh_inpb),
            shexp_gu: Some((&sh_gb, GgmlType::Q8_0, &sh_ub, GgmlType::Q8_0)),
            shexp_down: Some((&sh_db, GgmlType::Q8_0)),
        },
        ResidentLayerSpec {
            layer_idx: 1,
            attn_hc: mk_attn(),
            ffn_hc: mk_ffn(),
            attn: ResidentAttnSpec::Full {
                kv_st: &mut kv_st_am,
                w: FullAttnGpuWeights {
                    q_buf: &qb, q_ty: GgmlType::Q8_0, q_rows,
                    k_buf: &kb, k_ty: GgmlType::Q8_0,
                    v_buf: &vb, v_ty: GgmlType::Q8_0,
                    o_buf: &ob, o_ty: GgmlType::Q8_0,
                    qk_norm_buf: &qkb, gated_q: true, has_q_norm: true, has_k_norm: true,
                },
            },
            gdn_snaps: &[],
            gate_ty: GgmlType::IQ4XS, up_ty: GgmlType::IQ4XS, down_ty: GgmlType::Q4K,
            shexp_gate_inp: Some(&sh_inpb),
            shexp_gu: Some((&sh_gb, GgmlType::Q8_0, &sh_ub, GgmlType::Q8_0)),
            shexp_down: Some((&sh_db, GgmlType::Q8_0)),
        },
    ];
    let (lg_am_empty, _, bat_args) = eng.execute_resident_token_pass_argmaxes(
        Some(&x_seq),
        &cfgm, &slab3, &mut lspecs_am, &mut gdn_scm, &mut fscm, &mut moe_scm,
        Some((&head_job, &obuf_w)),
        true,
    ).unwrap();
    if !bat_args.is_empty() {
        assert!(lg_am_empty.is_empty());
        assert_eq!(bat_args.len(), m);
        for (t, &got_idx) in bat_args.iter().enumerate() {
            let exp_idx = logits_bat[t * vocab..(t + 1) * vocab]
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap();
            assert_eq!(got_idx, exp_idx, "batch all_argmax mismatch at token {t}");
        }
    }

    // Also verify GDN snapshot capture inside 1-submit MTP verify batch (m=3, rollback to snap[0] matches pos=1!)
    let snap0 = eng.new_gdn_layer_state((d_conv - 1) * n_qkv, h_v * s_v * s_k);
    let snap1 = eng.new_gdn_layer_state((d_conv - 1) * n_qkv, h_v * s_v * s_k);
    let gdn_st_snap = eng.new_gdn_layer_state((d_conv - 1) * n_qkv, h_v * s_v * s_k);
    let mut kv_st_snap = eng.new_full_attn_gpu_state(32, kv_dim);
    let snap_refs = [&snap0, &snap1];
    let mut lspecs_snap = vec![
        ResidentLayerSpec {
            layer_idx: 0,
            attn_hc: mk_attn(),
            ffn_hc: mk_ffn(),
            attn: ResidentAttnSpec::Linear {
                st: &gdn_st_snap,
                w: GdnGpuLayerWeights {
                    qkv_gate_buf: &qkvz_b, qkv_gate_ty: GgmlType::Q8_0,
                    beta_alpha_buf: &ba_b, beta_alpha_ty: GgmlType::Q8_0,
                    conv1d_w_buf: &conv_b, meta_buf: &meta_b,
                    ssm_out_buf: &ssm_out_b, ssm_out_ty: GgmlType::Q8_0,
                },
            },
            gdn_snaps: &snap_refs,
            gate_ty: GgmlType::IQ4XS, up_ty: GgmlType::IQ4XS, down_ty: GgmlType::Q4K,
            shexp_gate_inp: Some(&sh_inpb),
            shexp_gu: Some((&sh_gb, GgmlType::Q8_0, &sh_ub, GgmlType::Q8_0)),
            shexp_down: Some((&sh_db, GgmlType::Q8_0)),
        },
        ResidentLayerSpec {
            layer_idx: 1,
            attn_hc: mk_attn(),
            ffn_hc: mk_ffn(),
            attn: ResidentAttnSpec::Full {
                kv_st: &mut kv_st_snap,
                w: FullAttnGpuWeights {
                    q_buf: &qb, q_ty: GgmlType::Q8_0, q_rows,
                    k_buf: &kb, k_ty: GgmlType::Q8_0,
                    v_buf: &vb, v_ty: GgmlType::Q8_0,
                    o_buf: &ob, o_ty: GgmlType::Q8_0,
                    qk_norm_buf: &qkb, gated_q: true, has_q_norm: true, has_k_norm: true,
                },
            },
            gdn_snaps: &[],
            gate_ty: GgmlType::IQ4XS, up_ty: GgmlType::IQ4XS, down_ty: GgmlType::Q4K,
            shexp_gate_inp: Some(&sh_inpb),
            shexp_gu: Some((&sh_gb, GgmlType::Q8_0, &sh_ub, GgmlType::Q8_0)),
            shexp_down: Some((&sh_db, GgmlType::Q8_0)),
        },
    ];
    let cfgs = ResidentTokenConfig {
        hc, emb_dim, n_experts: n_exp, top_k, h_k, h_v, s_k, s_v, d_conv,
        pos: 0, kv_write_len: 3, freq_base, vocab_size: vocab, head_out_ty: GgmlType::F32,
        readback_x_hc: true, batch_m: 3,
    };
    let (logits_s, _) = eng.execute_resident_token_pass(
        Some(&x_seq[..3 * hc_dim]),
        &cfgs, &slab3, &mut lspecs_snap, &mut gdn_scm, &mut fscm, &mut moe_scm,
        Some((&head_job, &obuf_w)),
    ).unwrap();
    let lg_s_err = logits_seq[..3 * vocab].iter().zip(&logits_s).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(lg_s_err <= 1e-4 * lg_scale.max(1.0), "resident snap batch logits err={lg_s_err}");

    // Rollback to snap0 (after tok 0) & snap1 (after tok 1) and run tok 2 -> must match logits_seq[2]
    eng.copy_gdn_states(&[(&snap1, &gdn_st_snap)]);
    kv_st_snap.len_tokens = 2;
    let mut lspecs_post = vec![
        ResidentLayerSpec {
            layer_idx: 0,
            attn_hc: mk_attn(),
            ffn_hc: mk_ffn(),
            attn: ResidentAttnSpec::Linear {
                st: &gdn_st_snap,
                w: GdnGpuLayerWeights {
                    qkv_gate_buf: &qkvz_b, qkv_gate_ty: GgmlType::Q8_0,
                    beta_alpha_buf: &ba_b, beta_alpha_ty: GgmlType::Q8_0,
                    conv1d_w_buf: &conv_b, meta_buf: &meta_b,
                    ssm_out_buf: &ssm_out_b, ssm_out_ty: GgmlType::Q8_0,
                },
            },
            gdn_snaps: &[],
            gate_ty: GgmlType::IQ4XS, up_ty: GgmlType::IQ4XS, down_ty: GgmlType::Q4K,
            shexp_gate_inp: Some(&sh_inpb),
            shexp_gu: Some((&sh_gb, GgmlType::Q8_0, &sh_ub, GgmlType::Q8_0)),
            shexp_down: Some((&sh_db, GgmlType::Q8_0)),
        },
        ResidentLayerSpec {
            layer_idx: 1,
            attn_hc: mk_attn(),
            ffn_hc: mk_ffn(),
            attn: ResidentAttnSpec::Full {
                kv_st: &mut kv_st_snap,
                w: FullAttnGpuWeights {
                    q_buf: &qb, q_ty: GgmlType::Q8_0, q_rows,
                    k_buf: &kb, k_ty: GgmlType::Q8_0,
                    v_buf: &vb, v_ty: GgmlType::Q8_0,
                    o_buf: &ob, o_ty: GgmlType::Q8_0,
                    qk_norm_buf: &qkb, gated_q: true, has_q_norm: true, has_k_norm: true,
                },
            },
            gdn_snaps: &[],
            gate_ty: GgmlType::IQ4XS, up_ty: GgmlType::IQ4XS, down_ty: GgmlType::Q4K,
            shexp_gate_inp: Some(&sh_inpb),
            shexp_gu: Some((&sh_gb, GgmlType::Q8_0, &sh_ub, GgmlType::Q8_0)),
            shexp_down: Some((&sh_db, GgmlType::Q8_0)),
        },
    ];
    let cfg_post = ResidentTokenConfig {
        hc, emb_dim, n_experts: n_exp, top_k, h_k, h_v, s_k, s_v, d_conv,
        pos: 2, kv_write_len: 3, freq_base, vocab_size: vocab, head_out_ty: GgmlType::F32,
        readback_x_hc: false, batch_m: 1,
    };
    let (lg_post, _, _) = eng.execute_resident_token_pass_ex(
        Some(&x_seq[2 * hc_dim..3 * hc_dim]),
        &cfg_post, &slab3, &mut lspecs_post, &mut gdn_scm, &mut fscm, &mut moe_scm,
        Some((&head_job, &obuf_w)),
        false,
    ).unwrap();
    let lg_rb_err = logits_seq[2 * vocab..3 * vocab].iter().zip(&lg_post).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(lg_rb_err <= 1e-4 * lg_scale.max(1.0), "resident snap rollback logits err={lg_rb_err}");

    // Verify GPU argmax (4-byte readback) matches CPU max over logits at pos=2
    drop(lspecs_post);
    eng.copy_gdn_states(&[(&snap1, &gdn_st_snap)]);
    kv_st_snap.len_tokens = 2;
    let mut lspecs_arg = vec![
        ResidentLayerSpec {
            layer_idx: 0,
            attn_hc: mk_attn(),
            ffn_hc: mk_ffn(),
            attn: ResidentAttnSpec::Linear {
                st: &gdn_st_snap,
                w: GdnGpuLayerWeights {
                    qkv_gate_buf: &qkvz_b, qkv_gate_ty: GgmlType::Q8_0,
                    beta_alpha_buf: &ba_b, beta_alpha_ty: GgmlType::Q8_0,
                    conv1d_w_buf: &conv_b, meta_buf: &meta_b,
                    ssm_out_buf: &ssm_out_b, ssm_out_ty: GgmlType::Q8_0,
                },
            },
            gdn_snaps: &[],
            gate_ty: GgmlType::IQ4XS, up_ty: GgmlType::IQ4XS, down_ty: GgmlType::Q4K,
            shexp_gate_inp: Some(&sh_inpb),
            shexp_gu: Some((&sh_gb, GgmlType::Q8_0, &sh_ub, GgmlType::Q8_0)),
            shexp_down: Some((&sh_db, GgmlType::Q8_0)),
        },
        ResidentLayerSpec {
            layer_idx: 1,
            attn_hc: mk_attn(),
            ffn_hc: mk_ffn(),
            attn: ResidentAttnSpec::Full {
                kv_st: &mut kv_st_snap,
                w: FullAttnGpuWeights {
                    q_buf: &qb, q_ty: GgmlType::Q8_0, q_rows,
                    k_buf: &kb, k_ty: GgmlType::Q8_0,
                    v_buf: &vb, v_ty: GgmlType::Q8_0,
                    o_buf: &ob, o_ty: GgmlType::Q8_0,
                    qk_norm_buf: &qkb, gated_q: true, has_q_norm: true, has_k_norm: true,
                },
            },
            gdn_snaps: &[],
            gate_ty: GgmlType::IQ4XS, up_ty: GgmlType::IQ4XS, down_ty: GgmlType::Q4K,
            shexp_gate_inp: Some(&sh_inpb),
            shexp_gu: Some((&sh_gb, GgmlType::Q8_0, &sh_ub, GgmlType::Q8_0)),
            shexp_down: Some((&sh_db, GgmlType::Q8_0)),
        },
    ];
    let (lg_empty, _, arg_tok) = eng.execute_resident_token_pass_ex(
        Some(&x_seq[2 * hc_dim..3 * hc_dim]),
        &cfg_post, &slab3, &mut lspecs_arg, &mut gdn_scm, &mut fscm, &mut moe_scm,
        Some((&head_job, &obuf_w)),
        true,
    ).unwrap();
    assert!(lg_empty.is_empty());
    let expected_arg = lg_post
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap();
    assert_eq!(arg_tok, Some(expected_arg), "GPU argmax mismatch");
}

#[test]
fn wgpu_nemochonk_gdp_and_hc_and_mxfp4_match_cpu_oracle() {
    use prom_infer::nemochonk::{
        nemochonk_gdp_step_cpu, nemochonk_hc_read_cpu, nemochonk_hc_write_cpu,
        nemochonk_relu_clamp_sqr_cpu,
    };
    use prom_infer::wgsl_compute::{NemoGemvDims, NemoHcDims, UniformDims};
    use prom_infer::{gemv_any_cpu, rmsnorm_cpu};

    let eng = shared_gpu_engine();

    // 1. 3-step Householder GDP (`h=4, d=128, v=64, r=3, m=3`) vs exact CPU oracle
    let (h, d, v, r, m) = (4usize, 128usize, 64usize, 3usize, 3usize);
    let n_qkv = h * (d + r * (d + v));
    let hv = h * v;
    let ab_stride = h * (1 + r);
    let eps = 1e-5f32;
    let qkv_silu: Vec<f32> = (0..m * n_qkv)
        .map(|i| (((i * 17) % 41) as f32 - 20.0) * 0.04)
        .collect();
    let mut qkvg = vec![0.0f32; m * (n_qkv + hv)];
    for t in 0..m {
        for ch in 0..hv {
            qkvg[t * (n_qkv + hv) + n_qkv + ch] = (((t * 13 + ch * 7) % 29) as f32 - 14.0) * 0.08;
        }
    }
    let ab: Vec<f32> = (0..m * ab_stride)
        .map(|i| (((i * 11) % 23) as f32 - 11.0) * 0.06)
        .collect();
    let dt_bias: Vec<f32> = (0..h).map(|i| (i as f32) * 0.05 - 0.1).collect();
    let ssm_a: Vec<f32> = (0..h).map(|i| -0.4 - (i as f32) * 0.05).collect();
    let ssm_norm: Vec<f32> = (0..hv).map(|i| 0.7 + ((i * 5) % 11) as f32 * 0.05).collect();
    let st_init: Vec<f32> = (0..h * v * d)
        .map(|i| (((i * 19) % 37) as f32 - 18.0) * 0.01)
        .collect();

    let mut st_cpu = st_init.clone();
    let mut cpu_out = Vec::with_capacity(m * hv);
    for t in 0..m {
        let gate_t = &qkvg[t * (n_qkv + hv) + n_qkv..t * (n_qkv + hv) + n_qkv + hv];
        let o_t = nemochonk_gdp_step_cpu(
            &qkv_silu[t * n_qkv..(t + 1) * n_qkv],
            gate_t,
            &ab[t * ab_stride..t * ab_stride + h],
            &ab[t * ab_stride + h..(t + 1) * ab_stride],
            &dt_bias,
            &ssm_a,
            &ssm_norm,
            &mut st_cpu,
            h,
            d,
            v,
            r,
            eps,
        );
        cpu_out.extend_from_slice(&o_t);
    }

    let mut st_gpu = st_init;
    let gpu_out = eng
        .compute_nemo_gdp_test(
            &qkv_silu,
            &qkvg,
            &ab,
            &dt_bias,
            &ssm_a,
            &ssm_norm,
            &mut st_gpu,
            h,
            d,
            v,
            r,
            m,
            eps,
        )
        .unwrap();
    let max_out_err = cpu_out
        .iter()
        .zip(&gpu_out)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_st_err = st_cpu
        .iter()
        .zip(&st_gpu)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_out_err < 1e-4, "nemochonk GPU GDP out err {max_out_err}");
    assert!(max_st_err < 1e-4, "nemochonk GPU GDP state err {max_st_err}");

    // 2. Static HC read + write & multi-bank MXFP4 MoE up(act)+down+sum_norm parity
    let emb = 64usize;
    let hc = 3usize;
    let lat = 64usize;
    let exp_ff = 64usize;
    let top_k = 2usize;

    let streams: Vec<f32> = (0..hc * emb).map(|i| (((i * 23) % 31) as f32 - 15.0) * 0.1).collect();
    let w_read = [0.4f32, 0.35, 0.25];
    let norm_w: Vec<f32> = (0..emb).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
    let mut wn_pack = vec![w_read[0], w_read[1], w_read[2], 0.0];
    wn_pack.extend_from_slice(&norm_w);

    let mix = [0.8f32, 0.1, 0.1, 0.05, 0.9, 0.05, 0.1, 0.2, 0.7];
    let w_write = [0.5f32, -0.3, 0.8];
    let mut mw_pack = Vec::from(mix.as_slice());
    mw_pack.extend_from_slice(&w_write);
    let upd_a: Vec<f32> = (0..emb).map(|i| ((i % 13) as f32 - 6.0) * 0.2).collect();
    let upd_b: Vec<f32> = (0..emb).map(|i| ((i % 9) as f32 - 4.0) * 0.15).collect();

    let cpu_read = nemochonk_hc_read_cpu(&streams, &w_read, &norm_w, eps);
    let mut cpu_streams = streams.clone();
    let upd_ab: Vec<f32> = upd_a.iter().zip(&upd_b).map(|(&a, &b)| a + b).collect();
    nemochonk_hc_write_cpu(&mut cpu_streams, &mix, &w_write, &upd_ab);

    let u_hr = eng.create_uniform_bytes("uhr", bytemuck::bytes_of(&NemoHcDims { emb_dim: emb as u32, hc: hc as u32, val_bits: eps.to_bits(), m: 1 }));
    let u_hw = eng.create_uniform_bytes("uhw", bytemuck::bytes_of(&NemoHcDims { emb_dim: emb as u32, hc: hc as u32, val_bits: 1, m: 1 }));
    let s_b = eng.create_rw_buffer("st", (streams.len() * 4) as u64);
    eng.queue_write(&s_b, 0, bytemuck::cast_slice(&streams));
    let wn_b = eng.upload_storage_bytes("wn", bytemuck::cast_slice(&wn_pack));
    let mw_b = eng.upload_storage_bytes("mw", bytemuck::cast_slice(&mw_pack));
    let hr_out_b = eng.create_rw_buffer("hro", (emb * 4) as u64);
    let ua_b = eng.upload_storage_bytes("ua", bytemuck::cast_slice(&upd_a));
    let ub_b = eng.upload_storage_bytes("ub", bytemuck::cast_slice(&upd_b));

    let bg_hr = eng.bind_nemo_hc_read(&u_hr, &s_b, &wn_b, &hr_out_b);
    let bg_hw = eng.bind_nemo_hc_write(&u_hw, &s_b, &mw_b, &ua_b, &ub_b);

    // MXFP4 MoE up -> act -> down -> sum_norm
    let mk_mxfp4 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let blks = cols / 32;
        let mut raw = vec![0u8; rows * blks * 17];
        for row in 0..rows {
            for b in 0..blks {
                let o = (row * blks + b) * 17;
                raw[o] = 125u8 + ((row + b + seed) % 3) as u8;
                for j in 0..16 {
                    raw[o + 1 + j] = (((row * 7 + b * 11 + j * 13 + seed) & 0x77) | 0x12) as u8;
                }
            }
        }
        raw
    };
    let lat_x: Vec<f32> = (0..lat).map(|i| ((i % 15) as f32 - 7.0) * 0.1).collect();
    let e0_u = mk_mxfp4(exp_ff, lat, 1);
    let e1_u = mk_mxfp4(exp_ff, lat, 2);
    let e0_d = mk_mxfp4(lat, exp_ff, 3);
    let e1_d = mk_mxfp4(lat, exp_ff, 4);
    let routed_norm: Vec<f32> = (0..lat).map(|i| 0.9 + (i % 5) as f32 * 0.05).collect();
    let ew = [1.8f32, 1.36];

    let mut u0_cpu = gemv_any_cpu(GgmlType::MXFP4, &e0_u, &lat_x, exp_ff, lat).unwrap();
    let mut u1_cpu = gemv_any_cpu(GgmlType::MXFP4, &e1_u, &lat_x, exp_ff, lat).unwrap();
    nemochonk_relu_clamp_sqr_cpu(&mut u0_cpu, 16.0);
    nemochonk_relu_clamp_sqr_cpu(&mut u1_cpu, 16.0);
    let d0_cpu = gemv_any_cpu(GgmlType::MXFP4, &e0_d, &u0_cpu, lat, exp_ff).unwrap();
    let d1_cpu = gemv_any_cpu(GgmlType::MXFP4, &e1_d, &u1_cpu, lat, exp_ff).unwrap();
    let y_sum: Vec<f32> = (0..lat).map(|i| ew[0] * d0_cpu[i] + ew[1] * d1_cpu[i]).collect();
    let cpu_moe = rmsnorm_cpu(&y_sum, &routed_norm, eps);

    let stride_b = (e0_u.len() as u64).next_multiple_of(256);
    let u_bank = eng.new_storage_buffer("ubnk", 2 * stride_b + 16);
    let d_bank = eng.new_storage_buffer("dbnk", 2 * stride_b + 16);
    eng.write_buffer_region(&u_bank, 0, &e0_u);
    eng.write_buffer_region(&u_bank, stride_b, &e1_u);
    eng.write_buffer_region(&d_bank, 0, &e0_d);
    eng.write_buffer_region(&d_bank, stride_b, &e1_d);

    let lx_b = eng.upload_storage_bytes("lx", bytemuck::cast_slice(&lat_x));
    let act_b = eng.create_rw_buffer("mact", (top_k * exp_ff * 4) as u64);
    let mdn_b = eng.create_rw_buffer("mdn", (top_k * lat * 4) as u64);
    let mout_b = eng.create_rw_buffer("mout", (lat * 4) as u64);
    let rn_b = eng.upload_storage_bytes("rn", bytemuck::cast_slice(&routed_norm));
    let ew_b = eng.upload_storage_bytes("ew", bytemuck::cast_slice(&ew));
    let su_b = eng.upload_storage_bytes(
        "su",
        bytemuck::cast_slice(&[
            [0u32, 0u32, 0u32, 0u32],
            [0u32, (stride_b / 4) as u32, 0u32, exp_ff as u32],
        ]),
    );
    let sd_b = eng.upload_storage_bytes(
        "sd",
        bytemuck::cast_slice(&[
            [0u32, 0u32, 0u32, 0u32],
            [0u32, (stride_b / 4) as u32, exp_ff as u32, lat as u32],
        ]),
    );
    let u_mup = eng.create_uniform_bytes("umup", bytemuck::bytes_of(&NemoGemvDims { rows: exp_ff as u32, k: lat as u32, blocks_per_row: (lat / 32) as u32, limit_bits: 16.0f32.to_bits() }));
    let u_mdn = eng.create_uniform_bytes("umdn", bytemuck::bytes_of(&NemoGemvDims { rows: lat as u32, k: exp_ff as u32, blocks_per_row: (exp_ff / 32) as u32, limit_bits: 0 }));
    let u_msn = eng.create_uniform_bytes("umsn", bytemuck::bytes_of(&UniformDims { a: lat as u32, b: top_k as u32, c: eps.to_bits(), pad: 1 }));
    let bg_u0 = eng.bind_nemo_moe_mxfp4_g0(true, &u_mup, &lx_b, &act_b, &su_b);
    let bg_d0 = eng.bind_nemo_moe_mxfp4_g0(false, &u_mdn, &act_b, &mdn_b, &sd_b);
    let bg_ub = eng.bind_nemo_moe_mxfp4_banks(true, &[u_bank]).unwrap();
    let bg_db = eng.bind_nemo_moe_mxfp4_banks(false, &[d_bank]).unwrap();
    let bg_sn = eng.bind_nemo_moe_sum_norm(&u_msn, &mdn_b, &ew_b, &rn_b, &mout_b);

    let tot_bytes = ((emb + hc * emb + lat) * 4) as u64;
    let stg = eng.create_staging_buffer("nstg", tot_bytes);
    let mut enc = eng.create_encoder();
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        eng.record_nemo_hc_read(&mut pass, &bg_hr, 1);
        eng.record_nemo_hc_write(&mut pass, &bg_hw, 1);
        eng.record_nemo_moe_mxfp4(&mut pass, true, &bg_u0, &bg_ub, exp_ff as u32, top_k as u32);
        eng.record_nemo_moe_mxfp4(&mut pass, false, &bg_d0, &bg_db, lat as u32, top_k as u32);
        eng.record_nemo_moe_sum_norm(&mut pass, &bg_sn, 1);
    }
    enc.copy_buffer_to_buffer(&hr_out_b, 0, &stg, 0, (emb * 4) as u64);
    enc.copy_buffer_to_buffer(&s_b, 0, &stg, (emb * 4) as u64, (hc * emb * 4) as u64);
    enc.copy_buffer_to_buffer(&mout_b, 0, &stg, ((emb + hc * emb) * 4) as u64, (lat * 4) as u64);
    let raw = eng.submit_and_read_staging(enc, &stg, tot_bytes).unwrap();
    let all_f: &[f32] = bytemuck::cast_slice(&raw);
    let gpu_read = &all_f[..emb];
    let gpu_streams = &all_f[emb..emb + hc * emb];
    let gpu_moe = &all_f[emb + hc * emb..];

    let read_err = cpu_read.iter().zip(gpu_read).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    let write_err = cpu_streams.iter().zip(gpu_streams).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    let moe_err = cpu_moe.iter().zip(gpu_moe).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(read_err < 1e-5, "hc_read err {read_err}");
    assert!(write_err < 1e-5, "hc_write err {write_err}");
    assert!(moe_err < 1e-4, "moe_mxfp4 err {moe_err}");

    // 2b. Vectorized 8-block MXFP4 (lat=256, exp_ff=256 -> blocks_per_row=8)
    let (lat_v, exp_v) = (256usize, 256usize);
    let lx_v: Vec<f32> = (0..lat_v).map(|i| ((i % 19) as f32 - 9.0) * 0.08).collect();
    let e0_uv = mk_mxfp4(exp_v, lat_v, 7);
    let e0_dv = mk_mxfp4(lat_v, exp_v, 8);
    let rn_v: Vec<f32> = vec![1.0f32; lat_v];
    let mut u_cv = gemv_any_cpu(GgmlType::MXFP4, &e0_uv, &lx_v, exp_v, lat_v).unwrap();
    nemochonk_relu_clamp_sqr_cpu(&mut u_cv, 16.0);
    let d_cv = gemv_any_cpu(GgmlType::MXFP4, &e0_dv, &u_cv, lat_v, exp_v).unwrap();
    let y_cv: Vec<f32> = d_cv.iter().map(|&v| v * 1.5).collect();
    let cpu_mv = rmsnorm_cpu(&y_cv, &rn_v, eps);
    let stride_v = (e0_uv.len() as u64).next_multiple_of(256);
    let ubv = eng.new_storage_buffer("ubv", stride_v + 16);
    let dbv = eng.new_storage_buffer("dbv", stride_v + 16);
    eng.write_buffer_region(&ubv, 0, &e0_uv);
    eng.write_buffer_region(&dbv, 0, &e0_dv);
    let lxv_b = eng.upload_storage_bytes("lxv", bytemuck::cast_slice(&lx_v));
    let actv_b = eng.create_rw_buffer("actv", (exp_v * 4) as u64);
    let mdnv_b = eng.create_rw_buffer("mdnv", (lat_v * 4) as u64);
    let outv_b = eng.create_rw_buffer("outv", (lat_v * 4) as u64);
    let rnv_b = eng.upload_storage_bytes("rnv", bytemuck::cast_slice(&rn_v));
    let ewv_b = eng.upload_storage_bytes("ewv", bytemuck::cast_slice(&[1.5f32]));
    let sv_b = eng.upload_storage_bytes("sv", bytemuck::cast_slice(&[0u32, 0u32, 0u32, 0u32]));
    let u_upv = eng.create_uniform_bytes("upv", bytemuck::bytes_of(&NemoGemvDims { rows: exp_v as u32, k: lat_v as u32, blocks_per_row: (lat_v / 32) as u32, limit_bits: 16.0f32.to_bits() }));
    let u_dnv = eng.create_uniform_bytes("dnv", bytemuck::bytes_of(&NemoGemvDims { rows: lat_v as u32, k: exp_v as u32, blocks_per_row: (exp_v / 32) as u32, limit_bits: 0 }));
    let u_snv = eng.create_uniform_bytes("snv", bytemuck::bytes_of(&UniformDims { a: lat_v as u32, b: 1, c: eps.to_bits(), pad: 1 }));
    let bgu0v = eng.bind_nemo_moe_mxfp4_g0(true, &u_upv, &lxv_b, &actv_b, &sv_b);
    let bgd0v = eng.bind_nemo_moe_mxfp4_g0(false, &u_dnv, &actv_b, &mdnv_b, &sv_b);
    let bgubv = eng.bind_nemo_moe_mxfp4_banks(true, &[ubv]).unwrap();
    let bgdbv = eng.bind_nemo_moe_mxfp4_banks(false, &[dbv]).unwrap();
    let bgsnv = eng.bind_nemo_moe_sum_norm(&u_snv, &mdnv_b, &ewv_b, &rnv_b, &outv_b);
    let stgv = eng.create_staging_buffer("stgv", (lat_v * 4) as u64);
    let mut encv = eng.create_encoder();
    {
        let mut pass = encv.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        eng.record_nemo_moe_mxfp4(&mut pass, true, &bgu0v, &bgubv, exp_v as u32, 1);
        eng.record_nemo_moe_mxfp4(&mut pass, false, &bgd0v, &bgdbv, lat_v as u32, 1);
        eng.record_nemo_moe_sum_norm(&mut pass, &bgsnv, 1);
    }
    encv.copy_buffer_to_buffer(&outv_b, 0, &stgv, 0, (lat_v * 4) as u64);
    let rawv = eng.submit_and_read_staging(encv, &stgv, (lat_v * 4) as u64).unwrap();
    let gpuv: &[f32] = bytemuck::cast_slice(&rawv);
    let vec_err = cpu_mv.iter().zip(gpuv).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(vec_err < 1e-4, "vectorized 8-block MXFP4 err {vec_err}");
}

#[test]
fn wgpu_nemochonk_fused_q8_and_mxfp4_gemm_match_cpu_oracle() {
    use prom_infer::nemochonk::nemochonk_relu_clamp_sqr_cpu;
    use prom_infer::wgsl_compute::{NemoGemvDims, UniformDims};
    use prom_infer::{gemv_any_cpu, gemv_q8_0_cpu};

    let eng = shared_gpu_engine();

    // 1. Fused Q8_0 GEMV + relu(16 * tanh(x / 16))^2 (covering 4-block vectorized + 1-block tail)
    let (rows, k) = (96usize, 160usize);
    let mut q8_bytes = Vec::with_capacity(rows * (k / 32) * 34);
    for r in 0..rows {
        for b in 0..(k / 32) {
            q8_bytes.extend_from_slice(&0x3800u16.to_le_bytes());
            for i in 0..32 {
                q8_bytes.push(((((r * 5 + b * 7 + i) % 37) as i8) - 18) as u8);
            }
        }
    }
    let x: Vec<f32> = (0..k).map(|i| (((i * 11) % 29) as f32 - 14.0) * 0.08).collect();
    let mut cpu_q8 = gemv_q8_0_cpu(&q8_bytes, &x, rows, k);
    nemochonk_relu_clamp_sqr_cpu(&mut cpu_q8, 16.0);

    let dims_q8 = eng.create_uniform_bytes(
        "uq8rel",
        bytemuck::bytes_of(&UniformDims {
            a: rows as u32,
            b: k as u32,
            c: (k / 32) as u32,
            pad: 16.0f32.to_bits(),
        }),
    );
    let w_b = eng.upload_storage_bytes("wq8", &q8_bytes);
    let x_b = eng.upload_storage_bytes("xq8", bytemuck::cast_slice(&x));
    let y_b = eng.create_rw_buffer("yq8", (rows * 4) as u64);
    let bg_q8 = eng.bind_nemo_gemv_q8_relu_sqr(&dims_q8, &w_b, &x_b, &y_b);
    let stg_q8 = eng.create_staging_buffer("sq8", (rows * 4) as u64);
    let mut enc = eng.create_encoder();
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        eng.record_nemo_gemv_q8_relu_sqr(&mut pass, &bg_q8, rows as u32);
    }
    enc.copy_buffer_to_buffer(&y_b, 0, &stg_q8, 0, (rows * 4) as u64);
    let raw_q8 = eng.submit_and_read_staging(enc, &stg_q8, (rows * 4) as u64).unwrap();
    let gpu_q8: &[f32] = bytemuck::cast_slice(&raw_q8);
    let q8_err = cpu_q8.iter().zip(gpu_q8).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(q8_err < 1e-4, "fused q8_relu_sqr err {q8_err}");

    // 2. Grouped multi-bank MXFP4 GEMM (`is_up=true` + `is_up=false`) with <=8 and >8 tasks/expert
    let mk_mxfp4 = |r_n: usize, c_n: usize, seed: usize| -> Vec<u8> {
        let blks = c_n / 32;
        let mut raw = vec![0u8; r_n * blks * 17];
        for r in 0..r_n {
            for b in 0..blks {
                let o = (r * blks + b) * 17;
                raw[o] = 124u8 + ((r + b + seed) % 3) as u8;
                for j in 0..16 {
                    raw[o + 1 + j] = (((r * 7 + b * 11 + j * 13 + seed) & 0x77) | 0x12) as u8;
                }
            }
        }
        raw
    };
    let (lat, exp_ff) = (288usize, 96usize); // lat=288 -> 9 blocks/row (8 vec + 1 tail!)
    let m = 5usize;
    let x_mat: Vec<f32> = (0..m * lat).map(|i| (((i * 19) % 31) as f32 - 15.0) * 0.06).collect();
    let e0_u = mk_mxfp4(exp_ff, lat, 1);
    let e1_u = mk_mxfp4(exp_ff, lat, 2);
    let e0_d = mk_mxfp4(lat, exp_ff, 3);
    let e1_d = mk_mxfp4(lat, exp_ff, 4);

    // Build 11 tasks for expert 0 across m tokens (tests chunking into 8 + 3) + 2 tasks for expert 1 on bank 1
    let mut cpu_act = vec![0.0f32; 13 * exp_ff];
    let mut cpu_dn = vec![0.0f32; 13 * lat];
    let mut tasks_e0 = Vec::new();
    let mut tasks_e1 = Vec::new();
    for task_i in 0..13usize {
        let t = task_i % m;
        let is_e1 = task_i >= 11;
        let (wu, wd) = if is_e1 { (&e1_u, &e1_d) } else { (&e0_u, &e0_d) };
        let mut u = gemv_any_cpu(GgmlType::MXFP4, wu, &x_mat[t * lat..(t + 1) * lat], exp_ff, lat).unwrap();
        nemochonk_relu_clamp_sqr_cpu(&mut u, 16.0);
        let d = gemv_any_cpu(GgmlType::MXFP4, wd, &u, lat, exp_ff).unwrap();
        cpu_act[task_i * exp_ff..(task_i + 1) * exp_ff].copy_from_slice(&u);
        cpu_dn[task_i * lat..(task_i + 1) * lat].copy_from_slice(&d);
        if is_e1 {
            tasks_e1.push((t as u32, task_i as u32));
        } else {
            tasks_e0.push((t as u32, task_i as u32));
        }
    }

    let u_stride = (e0_u.len() as u64).next_multiple_of(256);
    let d_stride = (e0_d.len() as u64).next_multiple_of(256);
    let u_b0 = eng.new_storage_buffer("gub0", u_stride + 16);
    let u_b1 = eng.new_storage_buffer("gub1", u_stride + 16);
    let d_b0 = eng.new_storage_buffer("gdb0", d_stride + 16);
    let d_b1 = eng.new_storage_buffer("gdb1", d_stride + 16);
    eng.write_buffer_region(&u_b0, 0, &e0_u);
    eng.write_buffer_region(&u_b1, 0, &e1_u);
    eng.write_buffer_region(&d_b0, 0, &e0_d);
    eng.write_buffer_region(&d_b1, 0, &e1_d);

    let mut hdr_up = Vec::new();
    let mut tok_up = Vec::new();
    let mut hdr_dn = Vec::new();
    let mut tok_dn = Vec::new();
    for (bank, tasks) in [(0u32, &tasks_e0), (1u32, &tasks_e1)] {
        for ch in tasks.chunks(8) {
            hdr_up.push([bank, 0, ch.len() as u32, 0]);
            hdr_dn.push([bank, 0, ch.len() as u32, 0]);
            for i in 0..8 {
                if let Some(&(t, ti)) = ch.get(i) {
                    tok_up.push([t * (lat as u32), ti * (exp_ff as u32)]);
                    tok_dn.push([ti * (exp_ff as u32), ti * (lat as u32)]);
                } else {
                    tok_up.push([0, 0]);
                    tok_dn.push([0, 0]);
                }
            }
        }
    }
    let xm_b = eng.upload_storage_bytes("gxm", bytemuck::cast_slice(&x_mat));
    let act_b = eng.create_rw_buffer("gact", (13 * exp_ff * 4) as u64);
    let dn_b = eng.create_rw_buffer("gdn", (13 * lat * 4) as u64);
    let hu_b = eng.upload_storage_bytes("ghu", bytemuck::cast_slice(&hdr_up));
    let tu_b = eng.upload_storage_bytes("gtu", bytemuck::cast_slice(&tok_up));
    let hd_b = eng.upload_storage_bytes("ghd", bytemuck::cast_slice(&hdr_dn));
    let td_b = eng.upload_storage_bytes("gtd", bytemuck::cast_slice(&tok_dn));
    let uu_b = eng.create_uniform_bytes("guu", bytemuck::bytes_of(&NemoGemvDims { rows: exp_ff as u32, k: lat as u32, blocks_per_row: (lat / 32) as u32, limit_bits: 16.0f32.to_bits() }));
    let ud_b = eng.create_uniform_bytes("gud", bytemuck::bytes_of(&NemoGemvDims { rows: lat as u32, k: exp_ff as u32, blocks_per_row: (exp_ff / 32) as u32, limit_bits: 0 }));
    let bg_u0 = eng.bind_nemo_moe_mxfp4_gemm_g0(true, &uu_b, &xm_b, &act_b, &hu_b, &tu_b);
    let bg_d0 = eng.bind_nemo_moe_mxfp4_gemm_g0(false, &ud_b, &act_b, &dn_b, &hd_b, &td_b);
    let bg_ub = eng.bind_nemo_moe_mxfp4_gemm_banks(true, &[u_b0, u_b1]).unwrap();
    let bg_db = eng.bind_nemo_moe_mxfp4_gemm_banks(false, &[d_b0, d_b1]).unwrap();
    let stg = eng.create_staging_buffer("gstg", (13 * lat * 4) as u64);
    let mut enc2 = eng.create_encoder();
    {
        let mut pass = enc2.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        eng.record_nemo_moe_mxfp4_gemm(&mut pass, true, &bg_u0, &bg_ub, exp_ff as u32, hdr_up.len() as u32);
        eng.record_nemo_moe_mxfp4_gemm(&mut pass, false, &bg_d0, &bg_db, lat as u32, hdr_dn.len() as u32);
    }
    enc2.copy_buffer_to_buffer(&dn_b, 0, &stg, 0, (13 * lat * 4) as u64);
    let raw_g = eng.submit_and_read_staging(enc2, &stg, (13 * lat * 4) as u64).unwrap();
    let gpu_dn: &[f32] = bytemuck::cast_slice(&raw_g);
    let dn_err = cpu_dn.iter().zip(gpu_dn).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    let rel_err = cpu_dn
        .iter()
        .zip(gpu_dn)
        .map(|(&a, &b)| (a - b).abs() / a.abs().max(1.0))
        .fold(0.0f32, f32::max);
    assert!(dn_err < 5e-3 && rel_err < 1e-4, "grouped mxfp4 gemm err abs={dn_err} rel={rel_err}");
}

#[test]
fn wgpu_nemochonk_indexer_and_sparse_attn_match_cpu_oracle() {
    use prom_infer::nemochonk::nemochonk_layernorm_cpu;
    use prom_infer::wgsl_compute::{NemoIndexerScoreDims, NemoSparseAttnDims, UniformDims};

    let eng = shared_gpu_engine();

    // 1. LayerNorm (`d=128`) + Indexer Score (`m=3`, `kv_len=43`, `pos_start=40`) with causal masking
    let (m, kv_len, pos_start, idx_nh, idx_hd) = (3usize, 43usize, 40usize, 4usize, 128usize);
    let ln_eps = 1e-6f32;
    let x_ln: Vec<f32> = (0..m * idx_hd).map(|i| (((i * 17) % 37) as f32 - 18.0) * 0.1).collect();
    let ln_w: Vec<f32> = (0..idx_hd).map(|i| 0.7 + (i % 5) as f32 * 0.1).collect();
    let ln_b: Vec<f32> = (0..idx_hd).map(|i| ((i % 9) as f32 - 4.0) * 0.05).collect();
    let mut cpu_ln = Vec::with_capacity(m * idx_hd);
    for t in 0..m {
        cpu_ln.extend_from_slice(&nemochonk_layernorm_cpu(
            &x_ln[t * idx_hd..(t + 1) * idx_hd],
            &ln_w,
            &ln_b,
            ln_eps,
        ));
    }

    let q_b: Vec<f32> = (0..m * idx_nh * idx_hd).map(|i| (((i * 13) % 29) as f32 - 14.0) * 0.05).collect();
    let idx_k: Vec<f32> = (0..kv_len * idx_hd).map(|i| (((i * 7) % 23) as f32 - 11.0) * 0.07).collect();
    let weights: Vec<f32> = (0..m * idx_nh).map(|i| ((i % 7) as f32 - 2.0) * 0.3).collect();
    let w_scale = 1.0f32 / ((idx_nh * idx_hd) as f32).sqrt();

    let mut cpu_scores = vec![-1e30f32; m * kv_len];
    for t in 0..m {
        let q_pos = pos_start + t;
        for ik in 0..=q_pos.min(kv_len - 1) {
            let kv = &idx_k[ik * idx_hd..(ik + 1) * idx_hd];
            let mut s = 0.0f32;
            for h in 0..idx_nh {
                let qv = &q_b[(t * idx_nh + h) * idx_hd..(t * idx_nh + h + 1) * idx_hd];
                let dot: f32 = qv.iter().zip(kv).map(|(&a, &b)| a * b).sum();
                s += dot.max(0.0) * weights[t * idx_nh + h] * w_scale;
            }
            cpu_scores[t * kv_len + ik] = s;
        }
    }

    let mut wb_pack = ln_w.clone();
    wb_pack.extend_from_slice(&ln_b);
    let u_ln = eng.create_uniform_bytes("uln", bytemuck::bytes_of(&UniformDims { a: idx_hd as u32, b: ln_eps.to_bits(), c: m as u32, pad: 0 }));
    let u_sc = eng.create_uniform_bytes("usc", bytemuck::bytes_of(&NemoIndexerScoreDims {
        kv_len: kv_len as u32, n_heads: idx_nh as u32, head_dim: idx_hd as u32, m: m as u32,
        pos_start: pos_start as u32, w_scale_bits: w_scale.to_bits(), _p0: 0, _p1: 0,
    }));
    let xln_b = eng.upload_storage_bytes("xln", bytemuck::cast_slice(&x_ln));
    let wbln_b = eng.upload_storage_bytes("wbln", bytemuck::cast_slice(&wb_pack));
    let oln_b = eng.create_rw_buffer("oln", (m * idx_hd * 4) as u64);
    let qb_b = eng.upload_storage_bytes("qb", bytemuck::cast_slice(&q_b));
    let ik_b = eng.upload_storage_bytes("ik", bytemuck::cast_slice(&idx_k));
    let w_b = eng.upload_storage_bytes("iw", bytemuck::cast_slice(&weights));
    let sc_b = eng.create_rw_buffer("isc", (m * kv_len * 4) as u64);
    let bg_ln = eng.bind_nemo_layernorm(&u_ln, &xln_b, &wbln_b, &oln_b);
    let bg_sc = eng.bind_nemo_indexer_score(&u_sc, &qb_b, &ik_b, &w_b, &sc_b);

    // 2. Sparse MQA Attention (`n_heads=8`, `n_kv_heads=1`, `head_dim=256`, `top_k=16`, `m=3`) including `u32::MAX` padding
    let (nh, hd, top_k) = (8usize, 256usize, 16usize);
    let q_sp: Vec<f32> = (0..m * nh * hd).map(|i| (((i * 11) % 31) as f32 - 15.0) * 0.05).collect();
    let k_sp: Vec<f32> = (0..kv_len * hd).map(|i| (((i * 17) % 29) as f32 - 14.0) * 0.06).collect();
    let v_sp: Vec<f32> = (0..kv_len * hd).map(|i| (((i * 23) % 37) as f32 - 18.0) * 0.04).collect();
    let mut top_idx = vec![u32::MAX; m * top_k];
    for t in 0..m {
        let valid_n = if t == 0 { 11 } else { top_k };
        for s in 0..valid_n {
            top_idx[t * top_k + s] = ((s * 3 + t) % (pos_start + t + 1)) as u32;
        }
    }
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut cpu_ctx = vec![0.0f32; m * nh * hd];
    for t in 0..m {
        for h in 0..nh {
            let qv = &q_sp[(t * nh + h) * hd..(t * nh + h + 1) * hd];
            let mut logits = Vec::new();
            let mut idxs = Vec::new();
            let mut mx = f32::NEG_INFINITY;
            for s in 0..top_k {
                let ik = top_idx[t * top_k + s];
                if ik == u32::MAX { continue; }
                let ik_u = ik as usize;
                let dot: f32 = qv.iter().zip(&k_sp[ik_u * hd..(ik_u + 1) * hd]).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                mx = mx.max(dot);
                logits.push(dot);
                idxs.push(ik_u);
            }
            let mut sum = 0.0f32;
            for l in &mut logits { *l = (*l - mx).exp(); sum += *l; }
            let out_h = &mut cpu_ctx[(t * nh + h) * hd..(t * nh + h + 1) * hd];
            for (l, ik_u) in logits.iter().zip(idxs) {
                let w = *l / sum;
                for (o, &vi) in out_h.iter_mut().zip(&v_sp[ik_u * hd..(ik_u + 1) * hd]) {
                    *o += w * vi;
                }
            }
        }
    }

    let u_sp = eng.create_uniform_bytes("usp", bytemuck::bytes_of(&NemoSparseAttnDims {
        n_heads: nh as u32, n_kv_heads: 1, head_dim: hd as u32, top_k: top_k as u32, m: m as u32,
        scale_bits: scale.to_bits(), _p0: 0, _p1: 0,
    }));
    let qsp_b = eng.upload_storage_bytes("qsp", bytemuck::cast_slice(&q_sp));
    let ksp_b = eng.upload_storage_bytes("ksp", bytemuck::cast_slice(&k_sp));
    let vsp_b = eng.upload_storage_bytes("vsp", bytemuck::cast_slice(&v_sp));
    let top_b = eng.upload_storage_bytes("top", bytemuck::cast_slice(&top_idx));
    let ctx_b = eng.create_rw_buffer("ctx", (m * nh * hd * 4) as u64);
    let bg_sp = eng.bind_nemo_mqa_sparse_attn(&u_sp, &qsp_b, &ksp_b, &vsp_b, &top_b, &ctx_b);

    let b_ln = (m * idx_hd * 4) as u64;
    let b_sc = (m * kv_len * 4) as u64;
    let b_ctx = (m * nh * hd * 4) as u64;
    let stg = eng.create_staging_buffer("idstg", b_ln + b_sc + b_ctx);
    let mut enc = eng.create_encoder();
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        eng.record_nemo_layernorm(&mut pass, &bg_ln, m as u32);
        eng.record_nemo_indexer_score(&mut pass, &bg_sc, kv_len as u32, m as u32);
        eng.record_nemo_mqa_sparse_attn(&mut pass, &bg_sp, nh as u32, m as u32);
    }
    enc.copy_buffer_to_buffer(&oln_b, 0, &stg, 0, b_ln);
    enc.copy_buffer_to_buffer(&sc_b, 0, &stg, b_ln, b_sc);
    enc.copy_buffer_to_buffer(&ctx_b, 0, &stg, b_ln + b_sc, b_ctx);
    let raw = eng.submit_and_read_staging(enc, &stg, b_ln + b_sc + b_ctx).unwrap();
    let out_f: &[f32] = bytemuck::cast_slice(&raw);
    let gpu_ln = &out_f[..m * idx_hd];
    let gpu_sc = &out_f[m * idx_hd..m * idx_hd + m * kv_len];
    let gpu_ctx = &out_f[m * idx_hd + m * kv_len..];

    let ln_err = cpu_ln.iter().zip(gpu_ln).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(ln_err < 1e-5, "layernorm err {ln_err}");
    for (i, (&c, &g)) in cpu_scores.iter().zip(gpu_sc).enumerate() {
        if c <= -1e29 {
            assert!(g <= -1e29, "expected causal mask at idx {i}, got {g}");
        } else {
            assert!((c - g).abs() < 1e-4, "indexer score mismatch at {i}: cpu={c} gpu={g}");
        }
    }
    let ctx_err = cpu_ctx.iter().zip(gpu_ctx).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(ctx_err < 1e-5, "sparse mqa attn err {ctx_err}");
}

#[test]
fn wgpu_nemochonk_route_lut_matches_cpu_oracle() {
    use prom_infer::nemochonk::nemochonk_moe_route_cpu;
    use prom_infer::wgsl_compute::NemoMoeRouteDims;

    let eng = shared_gpu_engine();
    let (n_experts, top_k, exp_ff, lat) = (512usize, 10usize, 4096usize, 768usize);
    let scale = 3.16f32;
    let logits: Vec<f32> = (0..n_experts)
        .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.08)
        .collect();
    let bias: Vec<f32> = (0..n_experts)
        .map(|i| (((i * 19) % 29) as f32 - 14.0) * 0.01)
        .collect();
    let cpu_picked = nemochonk_moe_route_cpu(&logits, Some(&bias), false, top_k, true, scale);

    // Populate slot_lut for all 512 experts on layer 1
    let mut lut = vec![[0u32; 4]; 2 * n_experts];
    for e in 0..n_experts {
        lut[n_experts + e] = [(e % 4) as u32, (e * 100) as u32, (e * 200) as u32, 1u32];
    }

    let u_r = eng.create_uniform_bytes(
        "urlut",
        bytemuck::bytes_of(&NemoMoeRouteDims {
            n_experts: n_experts as u32,
            top_k: top_k as u32,
            exp_ff: exp_ff as u32,
            lat: lat as u32,
            layer_idx: 1,
            flags: 2, // norm_w=true, bias_on_logits=false
            scale_bits: scale.to_bits(),
            _pad: 0,
        }),
    );
    let r_b = eng.upload_storage_bytes("rl", bytemuck::cast_slice(&logits));
    let eb_b = eng.upload_storage_bytes("eb", bytemuck::cast_slice(&bias));
    let lut_b = eng.create_rw_buffer("lut", (lut.len() * 16) as u64);
    eng.write_buffer_region(&lut_b, 0, bytemuck::cast_slice(&lut));
    let su_b = eng.create_rw_buffer("rsu", (top_k * 16) as u64);
    let sd_b = eng.create_rw_buffer("rsd", (top_k * 16) as u64);
    let w_b = eng.create_rw_buffer("rw", (top_k * 4) as u64);
    let mf_b = eng.create_rw_buffer("rmf", 16);
    let bg = eng.bind_nemo_moe_route_lut(&u_r, &r_b, &eb_b, &lut_b, &su_b, &sd_b, &w_b, &mf_b);

    let stg = eng.create_staging_buffer("rlstg", (top_k * (16 + 16 + 4) + 4) as u64);
    let mut enc = eng.create_encoder();
    enc.clear_buffer(&mf_b, 0, Some(4));
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        eng.record_nemo_moe_route_lut(&mut pass, &bg, 1);
    }
    let su_bytes = (top_k * 16) as u64;
    let sd_bytes = (top_k * 16) as u64;
    let w_bytes = (top_k * 4) as u64;
    enc.copy_buffer_to_buffer(&su_b, 0, &stg, 0, su_bytes);
    enc.copy_buffer_to_buffer(&sd_b, 0, &stg, su_bytes, sd_bytes);
    enc.copy_buffer_to_buffer(&w_b, 0, &stg, su_bytes + sd_bytes, w_bytes);
    enc.copy_buffer_to_buffer(&mf_b, 0, &stg, su_bytes + sd_bytes + w_bytes, 4);
    let raw = eng.submit_and_read_staging(enc, &stg, su_bytes + sd_bytes + w_bytes + 4).unwrap();
    let gpu_su: &[[u32; 4]] = bytemuck::cast_slice(&raw[..su_bytes as usize]);
    let gpu_w: &[f32] = bytemuck::cast_slice(&raw[(su_bytes + sd_bytes) as usize..(su_bytes + sd_bytes + w_bytes) as usize]);
    let miss_hit = u32::from_le_bytes(raw[(su_bytes + sd_bytes + w_bytes) as usize..].try_into().unwrap());
    assert_eq!(miss_hit, 0, "all experts should hit LUT");
    for (k_i, &(eid, cw)) in cpu_picked.iter().enumerate() {
        assert_eq!(gpu_su[k_i][0], (eid % 4) as u32, "bank mismatch at {k_i}");
        assert_eq!(gpu_su[k_i][1], (eid * 100) as u32, "u_off mismatch at {k_i}");
        assert!((cw - gpu_w[k_i]).abs() < 1e-5, "weight mismatch at {k_i}: cpu={cw} gpu={}", gpu_w[k_i]);
    }

    // Verify miss detection when top-0 expert is invalidated in LUT
    let miss_eid = cpu_picked[0].0;
    eng.queue_write(&lut_b, ((n_experts + miss_eid) * 16) as u64, bytemuck::bytes_of(&[0u32; 4]));
    let mut enc2 = eng.create_encoder();
    enc2.clear_buffer(&mf_b, 0, Some(4));
    {
        let mut pass = enc2.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        eng.record_nemo_moe_route_lut(&mut pass, &bg, 1);
    }
    enc2.copy_buffer_to_buffer(&mf_b, 0, &stg, 0, 4);
    let raw2 = eng.submit_and_read_staging(enc2, &stg, 4).unwrap();
    assert_eq!(u32::from_le_bytes(raw2[..4].try_into().unwrap()), 1, "expected miss_flag=1");
}

#[test]
fn wgpu_nemochonk_batch_argmax_parity() {
    use prom_infer::wgsl_compute::UniformDims;
    let Ok(eng) = InferGpuEngine::new() else {
        return;
    };
    let m = 4usize;
    let vocab = 2048usize;
    let mut logits = vec![-5.0f32; m * vocab];
    let expected = [13u32, 511, 1029, 2047];
    for (t, &idx) in expected.iter().enumerate() {
        logits[t * vocab + idx as usize] = 42.5;
    }
    let batch_b = eng.create_rw_buffer("bat_logits", (m * vocab * 4) as u64);
    eng.queue_write(&batch_b, 0, bytemuck::cast_slice(&logits));
    let row_b = eng.create_rw_buffer("row_logits", (vocab * 4) as u64);
    let u_am = eng.create_uniform_bytes("u_am", bytemuck::bytes_of(&UniformDims { a: vocab as u32, b: 0, c: 0, pad: 0 }));
    let am_v = eng.create_rw_buffer("am_v", 256 * 4);
    let am_i = eng.create_rw_buffer("am_i", 256 * 4);
    let (bg1, bg2) = eng.bind_nemo_argmax(&u_am, &row_b, &am_v, &am_i);
    let stg = eng.create_staging_buffer("am_stg", (m * 4) as u64);

    let row_bytes = (vocab * 4) as u64;
    let mut enc = eng.create_encoder();
    for t in 0..m {
        enc.copy_buffer_to_buffer(&batch_b, (t as u64) * row_bytes, &row_b, 0, row_bytes);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            eng.record_nemo_argmax(&mut pass, &bg1, &bg2);
        }
        enc.copy_buffer_to_buffer(&am_i, 0, &stg, (t * 4) as u64, 4);
    }
    let raw = eng.submit_and_read_staging(enc, &stg, (m * 4) as u64).unwrap();
    let got: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert_eq!(got, expected);
}
