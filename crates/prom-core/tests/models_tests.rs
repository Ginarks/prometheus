use std::fs::File;
use std::io::Write;
use prom_core::{organize_model_symlinks, scan_local_models};

#[test]
fn scan_and_organize_tier_symlinks_deduped() {
    let tmp = std::env::temp_dir().join("prom_models_test");
    let _ = std::fs::remove_dir_all(&tmp);
    let hf = tmp.join("hf");
    let cat = tmp.join("catalog");
    std::fs::create_dir_all(&hf).unwrap();

    // Fake 130 MiB sparse GGUF file (real GGUF header) + 1 stale .part
    let fake_gguf = hf.join("Dory2.0-4B-Q4_K_M.gguf");
    let mut f = File::create(&fake_gguf).unwrap();
    f.write_all(b"GGUF").unwrap();
    f.set_len(130 * 1024 * 1024).unwrap();

    let stale = hf.join("broken.gguf.part");
    File::create(&stale).unwrap().write_all(b"partial").unwrap();

    let inv = scan_local_models(&[hf]);
    assert_eq!(inv.models.len(), 1);
    assert_eq!(inv.models[0].tier_hint, "xs");
    assert_eq!(inv.models[0].role, "dory");
    assert_eq!(inv.stale_files.len(), 1);

    let links = organize_model_symlinks(&inv, &cat).unwrap();
    assert_eq!(links.len(), 1);
    assert!(cat.join("xs/Dory2.0-4B-Q4_K_M.gguf").exists());

    let _ = std::fs::remove_dir_all(&tmp);
}
