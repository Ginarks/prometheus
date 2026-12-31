use std::path::PathBuf;
use prom_core::{BackgroundTaskManager, ConvVars, MAX_CONV_VARS, TaskStatus, linkify_paths, term_link};

#[test]
fn conv_vars_denylist_and_expansion() {
    let mut vars = ConvVars::new();
    assert!(vars.set("PATH", "/tmp/evil").is_err());
    assert!(vars.set("LD_PRELOAD", "/tmp/evil.so").is_err());
    assert!(vars.set("OPENAI_API_KEY", "sk-test").is_err());
    assert!(vars.set("MY_TOKEN", "secret").is_err());
    assert!(vars.set("GIN_SECRET", "123").is_err());

    let (k, v) = vars.set("hero", " \"/tmp/hero_actor.glb\" ").unwrap();
    assert_eq!(k, "HERO");
    assert_eq!(v, "/tmp/hero_actor.glb");
    assert_eq!(vars.expand("load $HERO into ${HERO}"), "load /tmp/hero_actor.glb into /tmp/hero_actor.glb");

    vars.auto_record_asset("gen_world", "[gen_world] wrote /tmp/w.glb | preview=/tmp/p.jpg");
    assert_eq!(vars.get("LAST_3D"), Some("/tmp/w.glb"));
    assert_eq!(vars.get("LAST_PREVIEW"), Some("/tmp/p.jpg"));
}

#[test]
fn conv_vars_max_cap() {
    let mut vars = ConvVars::new();
    for i in 0..MAX_CONV_VARS {
        vars.set(&format!("VAR_{i}"), "ok").unwrap();
    }
    assert!(vars.set("OVER_CAP", "fail").is_err());
}

#[test]
fn osc8_link_and_linkify() {
    let link = term_link("file.glb", "/tmp/file.glb", Some(true));
    assert!(link.contains("\x1b]8;;file:///tmp/file.glb\x1b\\file.glb\x1b]8;;\x1b\\"));
    let out = linkify_paths("check /tmp/world.glb and /tmp/shot.jpg", Some(true), false);
    assert!(out.contains("/tmp/world.glb") && out.contains("/tmp/shot.jpg"));
}

#[tokio::test]
async fn background_task_lifecycle_and_gpu_queue() {
    let dir: PathBuf = std::env::temp_dir().join("prom_core_bg_test");
    let mgr = BackgroundTaskManager::new(&dir);

    let s1 = mgr.start_cmd("echo hello_rs && sleep 0.05", None, true, 5000).await.unwrap();
    assert_eq!(s1.status, TaskStatus::Done);
    assert_eq!(s1.rc, Some(0));
    assert!(s1.tail.contains("hello_rs"));

    // Kill test on background sleep
    let s2 = mgr.start_cmd("sleep 10", None, false, 10).await.unwrap();
    assert_eq!(s2.status, TaskStatus::Running);
    let killed = mgr.kill(&s2.task_id).unwrap();
    assert_eq!(killed.status, TaskStatus::Killed);

    let drained = mgr.drain_completed();
    assert!(drained.iter().any(|d| d.task_id == s1.task_id));
}
