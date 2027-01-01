use std::collections::HashSet;

use prom_3d::glb::parse_glb;
use prom_3d::png_enc::encode_rgb_png;
use prom_3d::world::generate_world_glb;
use prom_render::png_dec::decode_png;
use prom_render::shaders::{POST_VS_WGSL, POST_WGSL, SCENE_WGSL};
use prom_render::{
    HeadlessRenderer, RenderOptions, ShaderRegistry, builtin_shaders, validate_wgsl,
};

#[test]
fn test_builtin_shaders_and_wgsl_validation() {
    let shaders = builtin_shaders();
    assert_eq!(shaders.len(), 8);
    let expected = [
        ("default", 0u32),
        ("echo", 1),
        ("wave", 2),
        ("cel", 3),
        ("pixel", 4),
        ("crt", 5),
        ("noir", 6),
        ("cyber", 7),
    ];
    for (info, (name, id)) in shaders.iter().zip(expected.iter()) {
        assert_eq!(info.name, *name);
        assert_eq!(info.mode_id, *id);
        assert!(!info.desc.is_empty());
        assert!(!info.custom);
    }

    // Validate all built-in WGSL shaders with naga 27
    validate_wgsl(SCENE_WGSL).expect("SCENE_WGSL must be valid WGSL");
    validate_wgsl(POST_VS_WGSL).expect("POST_VS_WGSL must be valid WGSL");
    validate_wgsl(POST_WGSL).expect("POST_WGSL must be valid WGSL");

    // Valid minimal custom WGSL
    let valid_custom = r#"
@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(uv.x, uv.y, 0.5, 1.0);
}
"#;
    validate_wgsl(valid_custom).expect("valid custom WGSL should pass");

    // Invalid WGSL cases must fail cleanly
    assert!(validate_wgsl("").is_err());
    assert!(validate_wgsl("not valid wgsl syntax {{{{").is_err());
    assert!(
        validate_wgsl(
            r#"
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    let bad: f32 = vec3<f32>(1.0, 2.0, 3.0);
    return vec4<f32>(bad);
}
"#
        )
        .is_err()
    );

    // ShaderRegistry custom WGSL registration + file loading
    let mut reg = ShaderRegistry::new();
    assert_eq!(reg.list().len(), 8);
    assert_eq!(reg.resolve_mode("ECHO"), Some(1));
    assert_eq!(reg.resolve_mode("cyber"), Some(7));
    assert!(reg.register_custom_wgsl("default", "nope", valid_custom).is_err());

    let custom_info = reg
        .register_custom_wgsl("uv_debug", "UV debug view", valid_custom)
        .expect("custom WGSL registration should succeed");
    assert!(custom_info.custom);
    assert_eq!(custom_info.name, "uv_debug");
    assert_eq!(reg.list().len(), 9);
    assert!(reg.custom_source("UV_DEBUG").is_some());

    let tmp_wgsl = std::env::temp_dir().join("prom_render_custom_test.wgsl");
    std::fs::write(&tmp_wgsl, valid_custom).unwrap();
    let file_info = reg.load_custom_file(&tmp_wgsl).unwrap();
    assert_eq!(file_info.name, "prom_render_custom_test");
    assert!(file_info.custom);
    let _ = std::fs::remove_file(&tmp_wgsl);
}

#[test]
fn test_png_decode_roundtrip_pixel_exact() {
    // Test both small odd dimensions and >64KB multi-block stored deflate stream
    for (w, h) in [(17u32, 13u32), (192u32, 144u32)] {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb.push(((x * 7 + y * 3) & 0xFF) as u8);
                rgb.push(((y * 11 + x) & 0xFF) as u8);
                rgb.push((((x ^ y) * 5) & 0xFF) as u8);
            }
        }
        let png = encode_rgb_png(w, h, &rgb);
        let decoded = decode_png(&png).expect("decode_png must decode encode_rgb_png output");
        assert_eq!(decoded.width, w);
        assert_eq!(decoded.height, h);
        assert_eq!(decoded.rgba.len(), (w * h * 4) as usize);

        for i in 0..(w * h) as usize {
            assert_eq!(decoded.rgba[i * 4], rgb[i * 3], "R mismatch at pixel {i}");
            assert_eq!(decoded.rgba[i * 4 + 1], rgb[i * 3 + 1], "G mismatch at pixel {i}");
            assert_eq!(decoded.rgba[i * 4 + 2], rgb[i * 3 + 2], "B mismatch at pixel {i}");
            assert_eq!(decoded.rgba[i * 4 + 3], 255, "A mismatch at pixel {i}");
        }
    }
}

#[test]
fn test_png_decode_all_filters_and_fixed_huffman() {
    // Build a 4x5 RGB PNG with one scanline per PNG filter (0=None, 1=Sub, 2=Up, 3=Avg, 4=Paeth)
    // compressed inside a fixed-Huffman deflate block!
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let m = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & m);
            }
        }
        !crc
    }
    fn adler32(data: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &x in data {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }
    fn paeth(a: u8, b: u8, c: u8) -> u8 {
        let (a, b, c) = (a as i32, b as i32, c as i32);
        let p = a + b - c;
        let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
        if pa <= pb && pa <= pc {
            a as u8
        } else if pb <= pc {
            b as u8
        } else {
            c as u8
        }
    }
    fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(payload);
        out.extend_from_slice(&crc32(&out[start..]).to_be_bytes());
    }

    let w = 4usize;
    let h = 5usize;
    let mut img = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * 3;
            img[p] = (20 + x * 45 + y * 17) as u8;
            img[p + 1] = (10 + x * 23 + y * 39) as u8;
            img[p + 2] = (50 + x * 31 + y * 13) as u8;
        }
    }

    let stride = w * 3;
    let bpp = 3usize;
    let mut raw = Vec::new();
    for y in 0..h {
        let f = y as u8; // 0, 1, 2, 3, 4
        raw.push(f);
        for i in 0..stride {
            let cur = img[y * stride + i];
            let a = if i >= bpp { img[y * stride + i - bpp] } else { 0 };
            let b = if y > 0 { img[(y - 1) * stride + i] } else { 0 };
            let c = if y > 0 && i >= bpp {
                img[(y - 1) * stride + i - bpp]
            } else {
                0
            };
            let enc = match f {
                0 => cur,
                1 => cur.wrapping_sub(a),
                2 => cur.wrapping_sub(b),
                3 => cur.wrapping_sub(((a as u16 + b as u16) >> 1) as u8),
                4 => cur.wrapping_sub(paeth(a, b, c)),
                _ => unreachable!(),
            };
            raw.push(enc);
        }
    }

    // Encode `raw` using RFC 1951 Fixed Huffman (BFINAL=1, BTYPE=01)
    let mut bit_buf = 0u64;
    let mut bit_cnt = 0u32;
    let mut deflate = Vec::new();
    let mut push_bits = |val: u32, n: u32| {
        bit_buf |= (val as u64) << bit_cnt;
        bit_cnt += n;
        while bit_cnt >= 8 {
            deflate.push((bit_buf & 0xFF) as u8);
            bit_buf >>= 8;
            bit_cnt -= 8;
        }
    };
    let push_huff = |code_msb: u32, len: u32, push_bits: &mut dyn FnMut(u32, u32)| {
        let mut rev = 0u32;
        for i in 0..len {
            rev = (rev << 1) | ((code_msb >> (len - 1 - i)) & 1);
        }
        // RFC 1951: Huffman code MSB comes first in LSB-first stream => reverse bits
        let mut lsb_first = 0u32;
        for i in 0..len {
            lsb_first |= ((code_msb >> (len - 1 - i)) & 1) << i;
        }
        let _ = rev;
        push_bits(lsb_first, len);
    };

    push_bits(1, 1); // BFINAL = 1
    push_bits(1, 2); // BTYPE = 01 (fixed Huffman)
    for &byte in &raw {
        let sym = byte as u32;
        if sym <= 143 {
            push_huff(0b0011_0000 + sym, 8, &mut push_bits);
        } else {
            push_huff(0b1_1001_0000 + (sym - 144), 9, &mut push_bits);
        }
    }
    push_huff(0, 7, &mut push_bits); // EOB symbol 256 -> 7-bit code 0000000
    if bit_cnt > 0 {
        deflate.push((bit_buf & 0xFF) as u8);
    }

    let mut zlib = vec![0x78, 0x9C];
    zlib.extend_from_slice(&deflate);
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);

    let dec = decode_png(&png).expect("fixed-Huffman + all-5-filters PNG must decode cleanly");
    assert_eq!(dec.width, w as u32);
    assert_eq!(dec.height, h as u32);
    for i in 0..(w * h) {
        assert_eq!(dec.rgba[i * 4], img[i * 3]);
        assert_eq!(dec.rgba[i * 4 + 1], img[i * 3 + 1]);
        assert_eq!(dec.rgba[i * 4 + 2], img[i * 3 + 2]);
        assert_eq!(dec.rgba[i * 4 + 3], 255);
    }
}

#[test]
fn test_png_decode_dynamic_huffman_rgba() {
    // Real zlib level-9 BTYPE=2 (dynamic Huffman + LZ77) 16x16 RGBA PNG fixture
    const PNG_BYTES: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 16, 0, 0, 0, 16,
        8, 6, 0, 0, 0, 31, 243, 255, 97, 0, 0, 2, 149, 73, 68, 65, 84, 120, 218, 13, 206, 121,
        108, 11, 112, 28, 134, 241, 95, 28, 17, 132, 168, 16, 130, 84, 84, 196, 17, 115, 100,
        174, 196, 48, 148, 160, 110, 234, 232, 156, 67, 173, 174, 185, 182, 22, 115, 109, 104,
        231, 218, 230, 40, 101, 115, 205, 176, 186, 134, 218, 80, 115, 117, 174, 169, 99, 117,
        31, 69, 17, 103, 84, 37, 174, 196, 241, 245, 252, 255, 121, 243, 188, 74, 137, 146, 232,
        64, 53, 49, 231, 213, 19, 151, 173, 169, 248, 13, 237, 68, 180, 221, 69, 23, 26, 40, 70,
        79, 92, 172, 195, 158, 32, 94, 83, 146, 132, 163, 82, 69, 19, 201, 16, 189, 47, 91, 172,
        206, 124, 113, 91, 10, 37, 24, 227, 19, 101, 244, 84, 2, 213, 2, 53, 2, 181, 2, 117, 6,
        245, 1, 25, 65, 241, 160, 68, 18, 41, 68, 210, 137, 56, 137, 228, 18, 41, 32, 82, 76,
        164, 84, 148, 219, 82, 29, 84, 31, 212, 12, 212, 30, 212, 3, 52, 8, 52, 6, 100, 1, 37,
        243, 36, 141, 72, 38, 145, 28, 34, 110, 34, 69, 68, 74, 136, 148, 177, 211, 214, 6, 233,
        64, 173, 65, 49, 160, 190, 160, 17, 160, 73, 160, 217, 160, 197, 60, 89, 77, 100, 11,
        120, 47, 145, 99, 68, 206, 17, 185, 65, 228, 145, 40, 189, 175, 1, 168, 57, 168, 3, 168,
        39, 104, 48, 104, 44, 104, 26, 200, 10, 90, 193, 147, 44, 34, 59, 136, 28, 36, 114, 138,
        200, 101, 34, 1, 34, 47, 68, 185, 108, 141, 65, 109, 64, 93, 64, 253, 64, 35, 65, 147,
        65, 115, 64, 75, 64, 107, 120, 178, 149, 72, 30, 145, 227, 68, 206, 19, 241, 19, 121,
        76, 228, 173, 168, 112, 84, 11, 80, 71, 144, 30, 52, 4, 52, 14, 52, 29, 100, 3, 173, 4,
        109, 224, 201, 78, 34, 135, 136, 156, 38, 114, 133, 200, 93, 34, 47, 137, 124, 22, 21,
        29, 104, 11, 234, 10, 50, 128, 70, 129, 166, 128, 230, 130, 150, 130, 214, 130, 92, 60,
        217, 71, 228, 4, 145, 11, 68, 110, 18, 121, 66, 228, 29, 145, 111, 162, 28, 246, 78,
        160, 94, 160, 161, 160, 241, 160, 25, 160, 5, 160, 85, 160, 141, 160, 93, 60, 57, 76,
        228, 12, 145, 171, 68, 238, 17, 9, 17, 9, 19, 249, 29, 171, 130, 49, 221, 64, 253, 65,
        163, 65, 102, 208, 60, 208, 50, 208, 58, 208, 54, 208, 126, 158, 120, 136, 92, 36, 114,
        139, 200, 83, 34, 239, 137, 124, 39, 82, 78, 148, 46, 212, 27, 52, 12, 52, 1, 52, 19,
        180, 16, 100, 7, 109, 2, 237, 6, 29, 225, 137, 151, 200, 53, 34, 247, 137, 188, 34, 242,
        133, 200, 31, 34, 149, 69, 89, 157, 3, 64, 38, 208, 84, 208, 124, 208, 114, 208, 122,
        208, 118, 208, 1, 208, 73, 158, 92, 34, 114, 155, 200, 51, 34, 31, 136, 252, 32, 82,
        158, 72, 13, 81, 126, 195, 112, 208, 68, 208, 44, 208, 34, 144, 3, 180, 25, 180, 7, 116,
        20, 116, 150, 39, 215, 137, 60, 32, 242, 154, 72, 132, 200, 95, 34, 85, 136, 212, 17,
        165, 137, 196, 129, 18, 64, 73, 160, 84, 80, 6, 40, 27, 148, 15, 42, 4, 249, 120, 114,
        135, 72, 144, 200, 71, 34, 63, 137, 84, 32, 162, 33, 162, 21, 101, 206, 139, 7, 37, 130,
        82, 64, 233, 32, 39, 40, 23, 84, 0, 42, 6, 149, 242, 228, 33, 145, 55, 68, 190, 18, 249,
        71, 164, 42, 145, 186, 68, 154, 136, 242, 154, 44, 160, 100, 80, 26, 40, 19, 148, 3,
        114, 131, 138, 64, 37, 160, 50, 158, 60, 39, 242, 137, 200, 47, 34, 21, 137, 212, 36,
        210, 144, 72, 75, 249, 15, 103, 153, 135, 47, 169, 67, 7, 66, 0, 0, 0, 0, 73, 69, 78,
        68, 174, 66, 96, 130,
    ];
    let dec = decode_png(PNG_BYTES).expect("dynamic Huffman RGBA PNG should decode");
    assert_eq!(dec.width, 16);
    assert_eq!(dec.height, 16);
    for y in 0..16usize {
        for x in 0..16usize {
            let m = (x * 3 + y * 5) % 16;
            let p = (y * 16 + x) * 4;
            assert_eq!(dec.rgba[p], ((m * 17) & 0xFF) as u8);
            assert_eq!(dec.rgba[p + 1], ((255 - m * 15) & 0xFF) as u8);
            assert_eq!(dec.rgba[p + 2], ((x * 13 + y * 7) & 0xFF) as u8);
            assert_eq!(dec.rgba[p + 3], if m != 5 { 255 } else { 64 });
        }
    }
}

fn unique_rgb_colors(rgb: &[u8]) -> usize {
    let mut set = HashSet::new();
    for &px in rgb.as_chunks::<3>().0 {
        set.insert(px);
    }
    set.len()
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y) as u64)
        .sum();
    sum as f64 / a.len().max(1) as f64
}

#[test]
fn test_headless_world_render_shaders_and_4panel() {
    let mut renderer = match HeadlessRenderer::new() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIPPING GPU render test (no adapter in environment): {e}");
            return;
        }
    };
    let (backend, adapter) = renderer.backend_info();
    eprintln!("HeadlessRenderer initialized: backend={backend}, adapter={adapter}");

    let tmp_dir = std::env::temp_dir().join("prom_render_test_world");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let world_glb = tmp_dir.join("island_small.glb");
    generate_world_glb(&world_glb, "island", 42, 48.0, 32, 128, 0.14)
        .expect("generate_world_glb should succeed");
    let glb = parse_glb(&world_glb).expect("parse_glb should succeed");

    // 1. Render default, echo, pixel (plus all other built-in modes)
    let base_opts = RenderOptions {
        width: 256,
        height: 192,
        shader: "default".into(),
        time_s: 1.25,
        audio_level: 0.75,
        intensity: 1.0,
        ..Default::default()
    };

    let res_default = renderer
        .render_glb(&glb, &base_opts)
        .expect("default shader render should succeed");
    assert_eq!(res_default.width, 256);
    assert_eq!(res_default.height, 192);
    assert_eq!(res_default.rgb.len(), 256 * 192 * 3);
    assert_eq!(res_default.shader, "default");
    let uniq_default = unique_rgb_colors(&res_default.rgb);
    assert!(
        uniq_default > 100,
        "default render should have rich non-uniform RGB colors, got {uniq_default}"
    );

    let mut echo_opts = base_opts.clone();
    echo_opts.shader = "echo".into();
    let res_echo = renderer
        .render_glb(&glb, &echo_opts)
        .expect("echo shader render should succeed");
    assert_eq!(res_echo.rgb.len(), 256 * 192 * 3);
    assert_eq!(res_echo.shader, "echo");
    let uniq_echo = unique_rgb_colors(&res_echo.rgb);
    assert!(
        uniq_echo > 50,
        "echo render should be non-uniform, got {uniq_echo}"
    );
    let diff_echo = mean_abs_diff(&res_default.rgb, &res_echo.rgb);
    assert!(
        diff_echo > 5.0,
        "echo shader should visibly differ from default, diff={diff_echo:.2}"
    );

    let mut pixel_opts = base_opts.clone();
    pixel_opts.shader = "pixel".into();
    let res_pixel = renderer
        .render_glb(&glb, &pixel_opts)
        .expect("pixel shader render should succeed");
    assert_eq!(res_pixel.rgb.len(), 256 * 192 * 3);
    assert_eq!(res_pixel.shader, "pixel");
    let uniq_pixel = unique_rgb_colors(&res_pixel.rgb);
    assert!(
        uniq_pixel > 10,
        "pixel render should be non-uniform, got {uniq_pixel}"
    );
    let diff_pixel = mean_abs_diff(&res_default.rgb, &res_pixel.rgb);
    assert!(
        diff_pixel > 2.0,
        "pixel shader should visibly differ from default, diff={diff_pixel:.2}"
    );

    // Exercise remaining 5 built-in modes to ensure zero WGSL/pipeline issues across all 8 modes
    for mode_name in ["wave", "cel", "crt", "noir", "cyber"] {
        let mut o = base_opts.clone();
        o.shader = mode_name.into();
        let r = renderer
            .render_glb(&glb, &o)
            .unwrap_or_else(|e| panic!("shader '{mode_name}' failed: {e}"));
        assert_eq!(r.rgb.len(), 256 * 192 * 3);
        assert!(unique_rgb_colors(&r.rgb) > 15);
    }

    // 2. Register and render a custom fragment-only WGSL post-process shader
    let custom_sepia = r#"
struct PostUniforms {
    resolution: vec4<f32>,
    params: vec4<f32>,
    cam_planes: vec4<f32>,
    flags: vec4<u32>,
};
@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_samp: sampler;
@group(0) @binding(2) var depth_tex: texture_depth_2d;
@group(0) @binding(3) var<uniform> post: PostUniforms;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let c = textureSample(scene_tex, scene_samp, uv).rgb;
    let d = textureLoad(depth_tex, vec2<i32>(0, 0), 0);
    let l = dot(c, vec3<f32>(0.299, 0.587, 0.114)) + d * 0.0001;
    let sepia = vec3<f32>(l * 1.15, l * 0.92, l * 0.68);
    return vec4<f32>(mix(c, sepia, clamp(post.params.z, 0.0, 1.0)), 1.0);
}
"#;
    renderer
        .register_custom_shader("sepia_custom", "Custom warm sepia filter", custom_sepia)
        .expect("register custom shader");
    let mut custom_opts = base_opts.clone();
    custom_opts.shader = "sepia_custom".into();
    let res_custom = renderer
        .render_glb(&glb, &custom_opts)
        .expect("custom WGSL post shader render should succeed");
    assert_eq!(res_custom.shader, "sepia_custom");
    assert!(unique_rgb_colors(&res_custom.rgb) > 20);
    assert!(mean_abs_diff(&res_default.rgb, &res_custom.rgb) > 2.0);

    // Wave 17: degenerate Camera (eye == target) never panics in Mat4::look_at_rh
    let mut degen_opts = base_opts.clone();
    degen_opts.camera = Some(prom_render::Camera {
        eye: glam::Vec3::ZERO,
        target: glam::Vec3::ZERO,
        fovy_deg: 45.0,
        near: 0.1,
        far: 100.0,
    });
    let res_degen = renderer
        .render_glb(&glb, &degen_opts)
        .expect("degenerate camera render should recover cleanly");
    assert_eq!(res_degen.rgb.len(), 256 * 192 * 3);

    // 3. Render 4-panel world PNG and verify round-trip decodability
    let panel_png = tmp_dir.join("world_4panel.png");
    let panel_opts = RenderOptions {
        width: 320,
        height: 240,
        shader: "default".into(),
        ..Default::default()
    };
    let res_4p = renderer
        .render_world_4panel_png(&glb, &panel_opts, &panel_png)
        .expect("render_world_4panel_png should succeed");
    assert_eq!(res_4p.width, 320);
    assert_eq!(res_4p.height, 240);
    assert_eq!(res_4p.rgb.len(), 320 * 240 * 3);
    assert!(unique_rgb_colors(&res_4p.rgb) > 100);
    assert!(panel_png.is_file());

    let png_bytes = std::fs::read(&panel_png).expect("read 4-panel PNG");
    let decoded_4p = decode_png(&png_bytes).expect("decode 4-panel PNG");
    assert_eq!(decoded_4p.width, 320);
    assert_eq!(decoded_4p.height, 240);
    // Verify written PNG matches RenderResult RGB pixel-for-pixel
    for i in 0..(320 * 240) {
        assert_eq!(decoded_4p.rgba[i * 4], res_4p.rgb[i * 3]);
        assert_eq!(decoded_4p.rgba[i * 4 + 1], res_4p.rgb[i * 3 + 1]);
        assert_eq!(decoded_4p.rgba[i * 4 + 2], res_4p.rgb[i * 3 + 2]);
    }

    eprintln!(
        "Render timings: default={:.1}ms, echo={:.1}ms, pixel={:.1}ms, 4panel={:.1}ms (uniq default={}, echo={}, pixel={})",
        res_default.elapsed_ms,
        res_echo.elapsed_ms,
        res_pixel.elapsed_ms,
        res_4p.elapsed_ms,
        uniq_default,
        uniq_echo,
        uniq_pixel
    );

    // Wave 15: reject truncated / non-PNG signatures cleanly
    assert!(decode_png(b"BAD_PNG_HEADER").is_err());

    // Wave 26: 0x0 and extreme RenderOptions dimensions clamp cleanly without Vulkan panic/OOM
    let zero_res = renderer
        .render_glb(
            &glb,
            &RenderOptions {
                width: 0,
                height: 0,
                ..Default::default()
            },
        )
        .expect("0x0 dims clamp cleanly to >=16x16");
    assert_eq!((zero_res.width, zero_res.height), (16, 16));

    // Wave 27: custom shader registry control-char and size-limit guards
    let mut reg = ShaderRegistry::new();
    assert!(reg.register_custom_wgsl("bad\x1bname", "", "fn frag() {}").is_err());
    assert!(reg.register_custom_wgsl("oversized", "", "x".repeat(200_000)).is_err());

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
