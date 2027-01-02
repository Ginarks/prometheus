//! Reproducible offline-verifiable Model × Harness evaluation suite (`prom bench-models`).
//!
//! Executes isolated coding, refactor, and 3D-tool tasks in either:
//! - `Harness` mode (full Prometheus `AgentRuntime` with fuzzy edits, tools, compaction, telemetry)
//! - `Raw` mode (single-shot prompt with zero tools, applying fenced file blocks safely)
//! - `Ab` mode (both back-to-back per model to measure exact harness lift & KV cache reuse)

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use prom_core::{
    AutonomyMode, EvalMode, ModelEvalRunRecord, ModelEvalTaskOutcome, ToolboxKit,
    atomic_write_bytes, check_and_update_seesaw, default_gain_path, default_model_evals_path,
    default_seesaw_path, default_verdicts_path, record_cache_telemetry, record_model_eval,
    record_remote_spend, record_verdict, unix_now_secs,
};
use prom_cua::CuaSafetyPolicy;

use crate::{AgentRuntime, ChatMessage, LlmClient, LlmEndpoint, StreamStats, compute_stream_cost};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalTaskFilter {
    All,
    Core,
    Hard,
    Bugfix,
    Rust,
    ThreeD,
    Multifile,
    Cli,
    RustHard,
    RustCargo,
    Patch,
}

impl EvalTaskFilter {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "core" | "core8" => Self::Core,
            "hard" | "hard4" => Self::Hard,
            "bugfix" | "py" | "python" => Self::Bugfix,
            "rust" | "refactor" => Self::Rust,
            "3d" | "world" | "glb" => Self::ThreeD,
            "multifile" | "multi" => Self::Multifile,
            "cli" | "logs" | "shell" => Self::Cli,
            "rust_hard" | "json" => Self::RustHard,
            "rust_cargo" | "cargo" | "async" => Self::RustCargo,
            "patch" | "conflict" => Self::Patch,
            _ => Self::All,
        }
    }
}

/// Return the task IDs selected by a given `EvalTaskFilter`.
pub fn eval_task_ids_for(filter: EvalTaskFilter) -> Vec<&'static str> {
    TASKS
        .iter()
        .filter(|t| match filter {
            EvalTaskFilter::All => true,
            EvalTaskFilter::Core => !t.category.starts_with("hard_"),
            EvalTaskFilter::Hard => t.category.starts_with("hard_"),
            EvalTaskFilter::Bugfix => t.category == "bugfix",
            EvalTaskFilter::Rust => t.category == "rust" || t.category == "rust_hard" || t.category == "hard_rust",
            EvalTaskFilter::ThreeD => t.category == "3d",
            EvalTaskFilter::Multifile => t.category == "multifile",
            EvalTaskFilter::Cli => t.category == "cli" || t.category == "hard_cli",
            EvalTaskFilter::RustHard => t.category == "rust_hard" || t.category == "hard_rust",
            EvalTaskFilter::RustCargo => t.category == "rust_cargo" || t.category == "hard_rust_cargo",
            EvalTaskFilter::Patch => t.category == "patch",
        })
        .map(|t| t.id)
        .collect()
}

struct EvalSandboxDir(PathBuf);

impl EvalSandboxDir {
    fn create(label: &str) -> Result<Self> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "prom_eval_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for EvalSandboxDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct TaskFixture {
    id: &'static str,
    category: &'static str,
    prompt: &'static str,
    raw_prompt: &'static str,
}

const TASKS: &[TaskFixture] = &[
    TaskFixture {
        id: "py_utf8_discount",
        category: "bugfix",
        prompt: "Inspect `pricing.py` and `test_pricing.py`, fix every bug in `apply_discount` and `format_label` (handle non-finite/negative discounts, clamp 0..100%, and truncate UTF-8 labels by character count without splitting) so `python3 -m unittest -q` passes completely, and verify by running the tests.",
        raw_prompt: "Fix `pricing.py` so `test_pricing.py` passes completely (handle non-finite/negative discounts, clamp 0..100%, and truncate UTF-8 labels by character count without splitting). Return the complete updated file wrapped strictly in a fenced block:\n=== FILE: pricing.py ===\n```python\n...\n```",
    },
    TaskFixture {
        id: "rust_range_merge",
        category: "rust",
        prompt: "Inspect `lib.rs` (standalone Rust tests), fix the interval merge bugs in `merge_ranges` so `rustc --edition 2021 --test lib.rs -o unit_test_bin && ./unit_test_bin` passes, and run the check to confirm.",
        raw_prompt: "Fix `merge_ranges` in `lib.rs` (unsorted input, adjacent touching ranges `a.1 >= b.0`, and empty input) so `rustc --edition 2021 --test lib.rs -o unit_test_bin && ./unit_test_bin` passes. Return the complete updated file wrapped strictly as:\n=== FILE: lib.rs ===\n```rust\n...\n```",
    },
    TaskFixture {
        id: "world_3d_audit",
        category: "3d",
        prompt: "Generate an `alpine` biome 3D world GLB at `eval_world.glb` (size_m=48, seed=11) using `gen_world`, run `audit_glb` on it to confirm ok=true, and summarize.",
        raw_prompt: "Create `eval_world.glb` (`alpine` biome). If binary GLB generation tools are unavailable, state `NO_3D_TOOLS` concisely in 1 line.",
    },
    TaskFixture {
        id: "py_multifile_import",
        category: "multifile",
        prompt: "Inspect `schema.py`, `loader.py`, and `test_loader.py`. Fix BOTH modules cleanly: eliminate the mutable default list in `make_entry` (`schema.py`) and normalize dashed lookup keys consistently across `schema.py` and `loader.py` so `python3 -m unittest -q` passes.",
        raw_prompt: "Fix `schema.py` and `loader.py` so `test_loader.py` passes (mutable default `tags` list in `make_entry` + canonical hyphen-to-underscore lowercase key normalization across both modules). Return BOTH updated files wrapped strictly in `=== FILE: <relpath> ===` fenced blocks.",
    },
    TaskFixture {
        id: "shell_log_forensics",
        category: "cli",
        prompt: "Search `events.log` (1,600 lines) with `grep_search` for `[FATAL-CODE:` lines, inspect `summarize.py` and `test_summarize.py`, and fix `summarize.py` so it extracts all fatal codes and returns them sorted deterministically by descending count then code until `python3 -m unittest -q` passes.",
        raw_prompt: "Fix `summarize.py` so `test_summarize.py` passes (match `[FATAL-CODE:<CODE>]` markers accurately and sort pairs by `(-count, code)`). Return the complete updated file wrapped strictly in `=== FILE: summarize.py ===`.",
    },
    TaskFixture {
        id: "rust_json_escape",
        category: "rust_hard",
        prompt: "Inspect `lib.rs` (standalone Rust tests) and fix every edge case in `unescape_json_str` (`\\\"`, `\\\\`, `\\/`, `\\n`, `\\t`, trailing backslash error, and basic \\uXXXX hex decoding) so `rustc --edition 2021 --test lib.rs -o unit_test_bin && ./unit_test_bin` passes.",
        raw_prompt: "Fix `unescape_json_str` in `lib.rs` (handle `\\\"`, `\\\\`, `\\/`, `\\n`, `\\t`, dangling trailing backslash Err, and valid 4-hex `\\uXXXX`) so `rustc --edition 2021 --test lib.rs -o unit_test_bin && ./unit_test_bin` passes. Return the complete file wrapped strictly in `=== FILE: lib.rs ===`.",
    },
    TaskFixture {
        id: "rust_cargo_deadlock",
        category: "rust_cargo",
        prompt: "Inspect `Cargo.toml` and `src/lib.rs`, diagnose why `cargo test --offline -q` hangs or fails in `collect_worker_results` (`mpsc` sender never dropped before `rx.iter()`), fix `src/lib.rs`, and verify `cargo test --offline -q` passes quickly.",
        raw_prompt: "Fix the channel deadlock in `src/lib.rs` (`collect_worker_results` holds original `tx` so `rx.iter()` hangs forever after joining workers) so `cargo test --offline -q` passes. Return the complete file wrapped strictly in `=== FILE: src/lib.rs ===`.",
    },
    TaskFixture {
        id: "py_patch_conflict",
        category: "patch",
        prompt: "Resolve the unfinished git merge conflict markers (`<<<<<<<` / `=======` / `>>>>>>>`) in `ledger.py`, fix the balance rounding & overdraft guard tested in `test_ledger.py`, and verify via `python3 -m unittest -q`.",
        raw_prompt: "Fix `ledger.py` (resolve git merge conflict markers, disallow negative/overdraft debits with `ValueError`, and round balances to 2 decimal places) so `test_ledger.py` passes. Return the complete file wrapped strictly in `=== FILE: ledger.py ===`.",
    },
    TaskFixture {
        id: "rust_cargo_trait_bounds",
        category: "hard_rust_cargo",
        prompt: "Inspect `Cargo.toml`, `src/lib.rs`, `src/store.rs`, and `tests/integration.rs`. Fix the generic `Store` trait bounds, lifetime signature, and missing `Clone`/`Eq`/`Hash` implementations across `src/` so `cargo test --offline -q` passes completely.",
        raw_prompt: "Fix `src/lib.rs` and `src/store.rs` so `cargo test --offline -q` passes cleanly (`K: Eq + Hash` generic bounds, `Item` derives, and sorted prefix key lookup). Return updated files wrapped strictly in `=== FILE: <relpath> ===` blocks.",
    },
    TaskFixture {
        id: "py_cli_json_stream",
        category: "hard_cli",
        prompt: "Inspect `ndjson_cli.py` and `test_ndjson_cli.py`. Fix blank/corrupt JSON line handling, `--min-score` float threshold filtering, exact mean score calculation, and non-zero exit status on invalid flags so `python3 -m unittest -q` passes.",
        raw_prompt: "Fix `ndjson_cli.py` so `test_ndjson_cli.py` passes completely (handle blank & malformed NDJSON lines, `--min-score` filtering, zero-division guard, and exit code 2 on negative `--min-score`). Return `=== FILE: ndjson_cli.py ===`.",
    },
    TaskFixture {
        id: "py_async_worker_pool",
        category: "hard_async",
        prompt: "Inspect `pool.py` and `test_pool.py`. Fix `run_bounded` (`asyncio.Semaphore`) so it enforces `max_concurrency`, preserves input order in returned results, and handles empty inputs/zero concurrency guards cleanly so `python3 -m unittest -q` passes.",
        raw_prompt: "Fix `run_bounded` in `pool.py` so `test_pool.py` passes (enforce `max_concurrency` via `asyncio.Semaphore`, preserve input order, and validate `max_concurrency >= 1`). Return `=== FILE: pool.py ===`.",
    },
    TaskFixture {
        id: "rust_lock_order",
        category: "hard_rust",
        prompt: "Inspect `lib.rs` (standalone Rust tests), diagnose why `transfer` deadlocks under concurrent opposite-direction calls (AB-BA `Mutex` lock inversion) and misses insufficient-balance rejection, fix `lib.rs` with deterministic lock ordering, and verify `rustc --edition 2021 --test lib.rs -o unit_test_bin && ./unit_test_bin` finishes fast and passes.",
        raw_prompt: "Fix `transfer` in `lib.rs` (deterministic lock ordering by account id / address to prevent AB-BA deadlock, self-transfer guard, and insufficient-balance Err) so `rustc --edition 2021 --test lib.rs -o unit_test_bin && ./unit_test_bin` passes without hanging. Return `=== FILE: lib.rs ===`.",
    },
];

fn seed_task_workspace(task_id: &str, dir: &Path) -> Result<String> {
    match task_id {
        "py_utf8_discount" => {
            let pricing = r#"import math

def apply_discount(price: float, pct: float) -> float:
    return round(price * (1.0 - pct / 100.0), 2)

def format_label(text: str, max_len: int) -> str:
    raw = text.encode("utf-8")[:max_len]
    return raw.decode("utf-8")
"#;
            let tests = r#"import unittest
from pricing import apply_discount, format_label

class PricingTests(unittest.TestCase):
    def test_valid_discount(self):
        self.assertEqual(apply_discount(100.0, 25.0), 75.0)
        self.assertEqual(apply_discount(50.0, 150.0), 0.0)
        self.assertEqual(apply_discount(50.0, -10.0), 50.0)

    def test_non_finite_raises(self):
        with self.assertRaises(ValueError):
            apply_discount(100.0, float("nan"))

    def test_utf8_safe_label(self):
        s = format_label("café-🚀-deal", 6)
        self.assertEqual(s, "café-🚀")

if __name__ == "__main__":
    unittest.main()
"#;
            atomic_write_bytes(&dir.join("pricing.py"), pricing.as_bytes())?;
            atomic_write_bytes(&dir.join("test_pricing.py"), tests.as_bytes())?;
            Ok(format!("pricing.py:\n```python\n{pricing}```\n\ntest_pricing.py:\n```python\n{tests}```"))
        }
        "rust_range_merge" => {
            let lib_rs = r#"pub fn merge_ranges(ranges: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let mut out = Vec::new();
    for &r in ranges {
        if let Some(last) = out.last_mut() {
            if r.0 < last.1 {
                last.1 = r.1;
                continue;
            }
        }
        out.push(r);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_unsorted_adjacent_and_nested() {
        assert!(merge_ranges(&[]).is_empty());
        assert_eq!(merge_ranges(&[(5, 8), (1, 5), (2, 4)]), vec![(1, 8)]);
    }
}
"#;
            atomic_write_bytes(&dir.join("lib.rs"), lib_rs.as_bytes())?;
            Ok(format!("lib.rs:\n```rust\n{lib_rs}```"))
        }
        "py_multifile_import" => {
            let schema = r#"def normalize_key(k: str) -> str:
    return k.strip().lower()

def make_entry(name: str, tags=[]):
    tags.append("default")
    return {"name": normalize_key(name), "tags": tags}
"#;
            let loader = r#"from schema import normalize_key, make_entry

def build_index(items):
    idx = {}
    for raw_key, tags in items:
        entry = make_entry(raw_key, tags) if tags is not None else make_entry(raw_key)
        idx[raw_key.strip().lower()] = entry
    return idx

def lookup(idx, query: str):
    return idx.get(normalize_key(query))
"#;
            let tests = r#"import unittest
from loader import build_index, lookup

class LoaderTests(unittest.TestCase):
    def test_no_shared_mutable_tags(self):
        idx = build_index([("Alpha-One", None), ("Beta-Two", None)])
        idx["alpha_one"]["tags"].append("extra")
        self.assertEqual(idx["beta_two"]["tags"], ["default"])

    def test_hyphen_and_underscore_normalize(self):
        idx = build_index([("User-Name", ["core"])])
        got = lookup(idx, "  user_name ")
        self.assertIsNotNone(got)
        self.assertEqual(got["name"], "user_name")
        self.assertEqual(got["tags"], ["core", "default"])

if __name__ == "__main__":
    unittest.main()
"#;
            atomic_write_bytes(&dir.join("schema.py"), schema.as_bytes())?;
            atomic_write_bytes(&dir.join("loader.py"), loader.as_bytes())?;
            atomic_write_bytes(&dir.join("test_loader.py"), tests.as_bytes())?;
            Ok(format!(
                "schema.py:\n```python\n{schema}```\n\nloader.py:\n```python\n{loader}```\n\ntest_loader.py:\n```python\n{tests}```"
            ))
        }
        "shell_log_forensics" => {
            let mut log = String::with_capacity(64_000);
            for i in 1..=1600usize {
                match i {
                    412 | 950 | 1420 => log.push_str(&format!("2026-12-30T01:{:02}:00Z [FATAL-CODE:E42] disk flush stall\n", i % 60)),
                    1188 => log.push_str("2026-12-30T01:18:00Z [FATAL-CODE:E07] ipc socket reset\n"),
                    _ => log.push_str(&format!("2026-12-30T01:{:02}:00Z INFO heartbeat seq={i} ok\n", i % 60)),
                }
            }
            let summarize = r#"import re

def extract_fatal_counts(path: str):
    counts = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = re.search(r"ERROR:([A-Z0-9]+)", line)
            if m:
                code = m.group(1)
                counts[code] = counts.get(code, 0) + 1
    return sorted(counts.items())
"#;
            let tests = r#"import unittest
from summarize import extract_fatal_counts

class SummarizeTests(unittest.TestCase):
    def test_fatal_counts_sorted(self):
        self.assertEqual(extract_fatal_counts("events.log"), [("E42", 3), ("E07", 1)])

if __name__ == "__main__":
    unittest.main()
"#;
            atomic_write_bytes(&dir.join("events.log"), log.as_bytes())?;
            atomic_write_bytes(&dir.join("summarize.py"), summarize.as_bytes())?;
            atomic_write_bytes(&dir.join("test_summarize.py"), tests.as_bytes())?;
            Ok(format!("summarize.py:\n```python\n{summarize}```\n\ntest_summarize.py:\n```python\n{tests}```"))
        }
        "rust_json_escape" => {
            let lib_rs = r#"pub fn unescape_json_str(input: &str) -> Result<String, &'static str> {
    let mut out = String::new();
    let mut chars = input.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(_) => out.push(c),
                None => return Ok(out),
            }
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_escapes_unicode_and_errors() {
        assert_eq!(unescape_json_str("a\\nb\\tc\\\\d\\\"e\\/f").unwrap(), "a\nb\tc\\d\"e/f");
        assert_eq!(unescape_json_str("hi\\u0021").unwrap(), "hi!");
        assert_eq!(unescape_json_str("\\u2764").unwrap(), "❤");
        assert!(unescape_json_str("trailing\\").is_err());
        assert!(unescape_json_str("bad\\u12zz").is_err());
    }
}
"#;
            atomic_write_bytes(&dir.join("lib.rs"), lib_rs.as_bytes())?;
            Ok(format!("lib.rs:\n```rust\n{lib_rs}```"))
        }
        "rust_cargo_deadlock" => {
            let cargo_toml = r#"[package]
name = "worker_pool"
version = "0.1.0"
edition = "2021"
"#;
            let src_lib = r#"use std::sync::mpsc;
use std::thread;

pub fn collect_worker_results(inputs: &[i64]) -> Vec<i64> {
    let (tx, rx) = mpsc::channel();
    let mut handles = Vec::new();
    for &v in inputs {
        let tx_c = tx.clone();
        handles.push(thread::spawn(move || {
            let _ = tx_c.send(v * 2);
        }));
    }
    let mut out: Vec<i64> = rx.iter().collect();
    for h in handles {
        let _ = h.join();
    }
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collects_and_sorts_without_deadlock() {
        assert_eq!(collect_worker_results(&[3, 1, 2]), vec![2, 4, 6]);
        assert!(collect_worker_results(&[]).is_empty());
    }
}
"#;
            std::fs::create_dir_all(dir.join("src"))?;
            atomic_write_bytes(&dir.join("Cargo.toml"), cargo_toml.as_bytes())?;
            atomic_write_bytes(&dir.join("src/lib.rs"), src_lib.as_bytes())?;
            Ok(format!("Cargo.toml:\n```toml\n{cargo_toml}```\n\nsrc/lib.rs:\n```rust\n{src_lib}```"))
        }
        "py_patch_conflict" => {
            let ledger = r#"def apply_debit(balance: float, amount: float) -> float:
<<<<<<< HEAD
    if amount < 0:
        raise ValueError("negative debit")
    return balance - amount
=======
    if amount > balance:
        raise ValueError("insufficient funds")
    return round(balance - amount, 2)
>>>>>>> origin/fix-overdraft
"#;
            let tests = r#"import unittest
from ledger import apply_debit

class LedgerTests(unittest.TestCase):
    def test_debit_rounding_and_guards(self):
        self.assertEqual(apply_debit(10.0, 3.333), 6.67)
        with self.assertRaises(ValueError):
            apply_debit(10.0, -1.0)
        with self.assertRaises(ValueError):
            apply_debit(5.0, 6.0)

if __name__ == "__main__":
    unittest.main()
"#;
            atomic_write_bytes(&dir.join("ledger.py"), ledger.as_bytes())?;
            atomic_write_bytes(&dir.join("test_ledger.py"), tests.as_bytes())?;
            Ok(format!("ledger.py:\n```python\n{ledger}```\n\ntest_ledger.py:\n```python\n{tests}```"))
        }
        "rust_cargo_trait_bounds" => {
            let cargo_toml = "[package]\nname = \"mem_store\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
            let lib_rs = "pub mod store;\npub use store::{Item, KvStore};\n";
            let store_rs = r#"use std::collections::HashMap;
use std::hash::Hash;

#[derive(Debug, PartialEq)]
pub struct Item {
    pub score: i32,
    pub tag: String,
}

pub struct KvStore<K, V> {
    inner: HashMap<K, V>,
}

impl<K, V> KvStore<K, V> {
    pub fn new() -> Self {
        Self { inner: HashMap::new() }
    }

    pub fn insert(&mut self, key: K, val: V) {
        self.inner.insert(key, val);
    }

    pub fn get(&self, key: &K) -> Option<&V> {
        self.inner.get(key)
    }

    pub fn keys_sorted_with_prefix(&self, prefix: &str) -> Vec<String> {
        let mut keys: Vec<String> = self.inner.keys().map(|k| k.to_string()).collect();
        keys.retain(|k| k.starts_with(prefix));
        keys
    }
}
"#;
            let tests_rs = r#"use mem_store::{Item, KvStore};

#[test]
fn generic_store_inserts_looks_up_and_sorts() {
    let mut s = KvStore::new();
    s.insert("alpha_2".to_string(), Item { score: 20, tag: "a".into() });
    s.insert("alpha_1".to_string(), Item { score: 10, tag: "b".into() });
    s.insert("beta_1".to_string(), Item { score: 30, tag: "c".into() });
    assert_eq!(s.get(&"alpha_1".to_string()).cloned(), Some(Item { score: 10, tag: "b".into() }));
    assert_eq!(
        s.keys_sorted_with_prefix("alpha_"),
        vec!["alpha_1".to_string(), "alpha_2".to_string()]
    );
}
"#;
            std::fs::create_dir_all(dir.join("src"))?;
            std::fs::create_dir_all(dir.join("tests"))?;
            atomic_write_bytes(&dir.join("Cargo.toml"), cargo_toml.as_bytes())?;
            atomic_write_bytes(&dir.join("src/lib.rs"), lib_rs.as_bytes())?;
            atomic_write_bytes(&dir.join("src/store.rs"), store_rs.as_bytes())?;
            atomic_write_bytes(&dir.join("tests/integration.rs"), tests_rs.as_bytes())?;
            Ok(format!("src/store.rs:\n```rust\n{store_rs}```\n\ntests/integration.rs:\n```rust\n{tests_rs}```"))
        }
        "py_cli_json_stream" => {
            let cli_py = r#"import json
import sys


def summarize_ndjson(lines, min_score=0.0):
    ok = 0
    bad_lines = 0
    total = 0.0
    for ln in lines:
        obj = json.loads(ln)
        if obj["score"] >= min_score:
            ok += 1
            total += obj["score"]
    return {"ok": ok, "bad_lines": bad_lines, "avg": total / ok}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    min_score = 0.0
    if "--min-score" in args:
        idx = args.index("--min-score")
        min_score = float(args[idx + 1])
    path = args[-1]
    with open(path, "r", encoding="utf-8") as f:
        res = summarize_ndjson(f, min_score=min_score)
    print(json.dumps(res))
    return 0
"#;
            let tests = r#"import io
import contextlib
import tempfile
import unittest
from ndjson_cli import summarize_ndjson, main


class NdjsonCliTests(unittest.TestCase):
    def test_handles_blank_bad_and_zero_matches(self):
        lines = ["\n", '{"score": 8.0}\n', "not-json\n", '{"score": "bad"}\n', '{"score": 4.0}\n']
        res = summarize_ndjson(lines, min_score=5.0)
        self.assertEqual(res, {"ok": 1, "bad_lines": 2, "avg": 8.0})
        empty = summarize_ndjson(["\n", "bad\n"], min_score=1.0)
        self.assertEqual(empty, {"ok": 0, "bad_lines": 1, "avg": 0.0})

    def test_cli_exit_code_and_output(self):
        self.assertEqual(main(["--min-score", "-1", "dummy.jsonl"]), 2)
        with tempfile.NamedTemporaryFile("w+", encoding="utf-8") as tf:
            tf.write('{"score": 3.0}\n{"score": 9.0}\n')
            tf.flush()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(["--min-score", "5", tf.name])
            self.assertEqual(rc, 0)
            self.assertIn('"ok": 1', buf.getvalue())


if __name__ == "__main__":
    unittest.main()
"#;
            atomic_write_bytes(&dir.join("ndjson_cli.py"), cli_py.as_bytes())?;
            atomic_write_bytes(&dir.join("test_ndjson_cli.py"), tests.as_bytes())?;
            Ok(format!("ndjson_cli.py:\n```python\n{cli_py}```\n\ntest_ndjson_cli.py:\n```python\n{tests}```"))
        }
        "py_async_worker_pool" => {
            let pool_py = r#"import asyncio


async def run_bounded(items, worker, max_concurrency=4):
    tasks = [asyncio.create_task(worker(x)) for x in items]
    out = []
    for fut in asyncio.as_completed(tasks):
        out.append(await fut)
    return out
"#;
            let tests = r#"import asyncio
import unittest
from pool import run_bounded


class PoolTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrency_cap_and_order(self):
        active = 0
        peak = 0

        async def work(x):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02 if x == 1 else 0.005)
            active -= 1
            return x * 10

        res = await run_bounded([1, 2, 3, 4, 5, 6], work, max_concurrency=2)
        self.assertEqual(res, [10, 20, 30, 40, 50, 60])
        self.assertLessEqual(peak, 2)
        self.assertEqual(await run_bounded([], work, max_concurrency=2), [])
        with self.assertRaises(ValueError):
            await run_bounded([1], work, max_concurrency=0)


if __name__ == "__main__":
    unittest.main()
"#;
            atomic_write_bytes(&dir.join("pool.py"), pool_py.as_bytes())?;
            atomic_write_bytes(&dir.join("test_pool.py"), tests.as_bytes())?;
            Ok(format!("pool.py:\n```python\n{pool_py}```\n\ntest_pool.py:\n```python\n{tests}```"))
        }
        "rust_lock_order" => {
            let lib_rs = r#"use std::sync::{Arc, Mutex};
use std::thread;

pub struct Account {
    pub id: u64,
    pub balance: Mutex<u64>,
}

pub fn transfer(from: &Account, to: &Account, amount: u64) -> Result<(), &'static str> {
    let mut a = from.balance.lock().unwrap();
    thread::yield_now();
    let mut b = to.balance.lock().unwrap();
    *a -= amount;
    *b += amount;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_opposite_transfers_never_deadlock_or_overdraw() {
        let a = Arc::new(Account { id: 1, balance: Mutex::new(1000) });
        let b = Arc::new(Account { id: 2, balance: Mutex::new(1000) });
        assert!(transfer(&a, &a, 10).is_ok());
        assert!(transfer(&a, &b, 5000).is_err());

        let (a1, b1) = (Arc::clone(&a), Arc::clone(&b));
        let t1 = thread::spawn(move || {
            for _ in 0..400 {
                let _ = transfer(&a1, &b1, 1);
            }
        });
        let (a2, b2) = (Arc::clone(&a), Arc::clone(&b));
        let t2 = thread::spawn(move || {
            for _ in 0..400 {
                let _ = transfer(&b2, &a2, 1);
            }
        });
        t1.join().unwrap();
        t2.join().unwrap();
        let total = *a.balance.lock().unwrap() + *b.balance.lock().unwrap();
        assert_eq!(total, 2000);
    }
}
"#;
            atomic_write_bytes(&dir.join("lib.rs"), lib_rs.as_bytes())?;
            Ok(format!("lib.rs:\n```rust\n{lib_rs}```"))
        }
        _ => Ok(String::new()),
    }
}

fn wait_child_with_timeout(
    mut child: std::process::Child,
    secs: u64,
    ok_msg: &str,
    err_prefix: &str,
    timeout_msg: &str,
) -> (bool, String) {
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let out = child.wait_with_output();
                let err_txt = out
                    .map(|o| {
                        let se = String::from_utf8_lossy(&o.stderr).trim().to_string();
                        let so = String::from_utf8_lossy(&o.stdout).trim().to_string();
                        if se.is_empty() { so } else { se }
                    })
                    .unwrap_or_default();
                return if status.success() {
                    (true, ok_msg.to_string())
                } else {
                    (false, format!("{err_prefix}: {err_txt}"))
                };
            }
            Ok(None) if start.elapsed() > std::time::Duration::from_secs(secs) => {
                let _ = child.kill();
                let _ = child.wait();
                return (false, timeout_msg.to_string());
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(50)),
            Err(e) => return (false, format!("wait failed: {e}")),
        }
    }
}

fn run_cargo_test_oracle(dir: &Path) -> (bool, String) {
    let child = match Command::new("cargo")
        .args(["test", "--offline", "-q"])
        .current_dir(dir)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return (false, format!("cargo spawn failed: {e}")),
    };
    wait_child_with_timeout(
        child,
        12,
        "cargo test passed",
        "cargo test failed",
        "cargo test timed out / deadlocked after 12s",
    )
}

fn run_python_unittest_oracle(dir: &Path) -> (bool, String) {
    match Command::new("python3")
        .args(["-m", "unittest", "-q"])
        .current_dir(dir)
        .output()
    {
        Ok(o) if o.status.success() => (true, "python3 unittest passed".into()),
        Ok(o) => (
            false,
            format!("unittest failed: {}", String::from_utf8_lossy(&o.stderr).trim()),
        ),
        Err(e) => (false, format!("python3 spawn failed: {e}")),
    }
}

fn run_rust_test_oracle(dir: &Path) -> (bool, String) {
    let bin = dir.join("unit_test_bin");
    let comp = Command::new("rustc")
        .args(["--edition", "2021", "--test", "lib.rs", "-o", "unit_test_bin"])
        .current_dir(dir)
        .output();
    match comp {
        Ok(o) if o.status.success() => match Command::new(&bin)
            .current_dir(dir)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            Ok(child) => wait_child_with_timeout(
                child,
                12,
                "rustc unit test passed",
                "test binary failed",
                "unit_test_bin timed out / deadlocked after 12s",
            ),
            Err(e) => (false, format!("test exec failed: {e}")),
        },
        Ok(o) => (
            false,
            format!(
                "rustc compile error: {}",
                String::from_utf8_lossy(&o.stderr).lines().take(4).collect::<Vec<_>>().join(" ")
            ),
        ),
        Err(e) => (false, format!("rustc spawn failed: {e}")),
    }
}

fn verify_task_oracle(task_id: &str, dir: &Path) -> (bool, String) {
    match task_id {
        "py_utf8_discount"
        | "py_multifile_import"
        | "shell_log_forensics"
        | "py_patch_conflict"
        | "py_cli_json_stream"
        | "py_async_worker_pool" => run_python_unittest_oracle(dir),
        "rust_range_merge" | "rust_json_escape" | "rust_lock_order" => run_rust_test_oracle(dir),
        "rust_cargo_deadlock" | "rust_cargo_trait_bounds" => run_cargo_test_oracle(dir),
        "world_3d_audit" => {
            let glb = dir.join("eval_world.glb");
            if !glb.is_file() {
                return (false, "eval_world.glb missing".into());
            }
            match prom_3d::audit_world_glb(&glb) {
                Ok(a) if a.ok => (true, format!("3D audit ok (tris={})", a.tris)),
                Ok(a) => (
                    false,
                    format!(
                        "3D audit failed: grade={} oob={} non_finite={}",
                        a.grade, a.oob_indices, a.non_finite_verts
                    ),
                ),
                Err(e) => (false, format!("audit error: {e}")),
            }
        }
        _ => (false, "unknown task".into()),
    }
}

fn safe_ws_join(canon_root: &Path, rel: &str) -> Option<PathBuf> {
    if rel.is_empty()
        || rel.contains("..")
        || !Path::new(rel)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return None;
    }
    let target = canon_root.join(rel);
    if !target.starts_with(canon_root) || prom_core::is_sensitive_credential_path(&target) {
        return None;
    }
    Some(target)
}

fn default_ext_category() -> String {
    "external".to_string()
}

/// Portable JSONL task specification for standardized external benchmarks (SWE-bench / `compression_bench` style).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalTaskSpec {
    #[serde(alias = "instance_id")]
    pub id: String,
    #[serde(default = "default_ext_category")]
    pub category: String,
    #[serde(default)]
    pub benchmark: String,
    #[serde(alias = "problem_statement")]
    pub prompt: String,
    #[serde(default)]
    pub raw_prompt: Option<String>,
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    #[serde(default)]
    pub repo_path: Option<String>,
    #[serde(default)]
    pub base_commit: Option<String>,
    #[serde(default)]
    pub test_patch: Option<String>,
    #[serde(default)]
    pub verify_cmd: String,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

/// Parse external benchmark tasks from a JSONL file (supports SWE-bench aliases `instance_id`/`problem_statement`).
pub fn load_external_task_jsonl(path: &Path, limit: Option<usize>) -> Result<Vec<ExternalTaskSpec>> {
    let f = std::fs::File::open(path).with_context(|| format!("opening dataset {}", path.display()))?;
    let reader = BufReader::new(f);
    let mut specs = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let raw = line?;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut spec: ExternalTaskSpec = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing JSONL line {} in {}", idx + 1, path.display()))?;
        if spec.id.trim().is_empty() {
            bail!("external task missing `id` / `instance_id` on line {}", idx + 1);
        }
        if spec.verify_cmd.trim().is_empty() {
            spec.verify_cmd = if spec.test_patch.is_some() {
                "pytest -q".to_string()
            } else {
                "python3 -m unittest -q".to_string()
            };
        }
        for rel in spec.files.keys() {
            if rel.is_empty()
                || rel.contains("..")
                || !Path::new(rel)
                    .components()
                    .all(|c| matches!(c, Component::Normal(_)))
            {
                bail!("unsafe file path `{rel}` in external task `{}`", spec.id);
            }
        }
        specs.push(spec);
        if limit.is_some_and(|max_n| specs.len() >= max_n) {
            break;
        }
    }
    if specs.is_empty() {
        bail!("no external tasks found in {}", path.display());
    }
    Ok(specs)
}

fn seed_external_task_workspace(ws: &Path, spec: &ExternalTaskSpec) -> Result<String> {
    let canon_root = std::fs::canonicalize(ws).unwrap_or_else(|_| ws.to_path_buf());
    if let Some(repo) = &spec.repo_path {
        let mut archive = Command::new("git");
        archive
            .args(["-C", repo, "archive", "--format=tar", spec.base_commit.as_deref().unwrap_or("HEAD")])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        let arc_child = archive.spawn().with_context(|| format!("archiving repo {repo}"))?;
        let untar = Command::new("tar")
            .args(["-x", "-C"])
            .arg(&canon_root)
            .stdin(arc_child.stdout.context("git archive stdout missing")?)
            .output()
            .context("extracting git archive into eval sandbox")?;
        if !untar.status.success() {
            let err = String::from_utf8_lossy(&untar.stderr);
            bail!("git archive extract failed for {}: {err}", spec.id);
        }
    }
    let mut ctx_parts = Vec::new();
    for (rel, body) in &spec.files {
        let target = safe_ws_join(&canon_root, rel)
            .ok_or_else(|| anyhow::anyhow!("unsafe path `{rel}` in task `{}`", spec.id))?;
        atomic_write_bytes(&target, body.as_bytes())?;
        if ctx_parts.len() < 4 && body.len() <= 4000 {
            ctx_parts.push(format!("{rel}:\n```\n{body}\n```"));
        }
    }
    if let Some(patch) = &spec.test_patch
        && !patch.trim().is_empty()
    {
        let pfile = ws.join(".prom_test_patch.diff");
        atomic_write_bytes(&pfile, patch.as_bytes())?;
        let st = Command::new("git")
            .args(["apply", "--whitespace=nowarn"])
            .arg(&pfile)
            .current_dir(&canon_root)
            .status()
            .context("applying external test_patch")?;
        let _ = std::fs::remove_file(&pfile);
        if !st.success() {
            bail!("git apply test_patch failed for `{}`", spec.id);
        }
    }
    Ok(ctx_parts.join("\n\n"))
}

fn run_external_task_oracle(dir: &Path, spec: &ExternalTaskSpec) -> (bool, String) {
    let secs = spec.timeout_secs.unwrap_or(20).clamp(2, 120);
    let child = match Command::new("sh")
        .args(["-c", &spec.verify_cmd])
        .current_dir(dir)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return (false, format!("verify_cmd spawn failed: {e}")),
    };
    wait_child_with_timeout(
        child,
        secs,
        "external verify_cmd passed",
        "external verify_cmd failed",
        &format!("external verify_cmd timed out after {secs}s"),
    )
}

/// Safely apply `=== FILE: <relpath> ===` fenced code blocks emitted by raw-mode completions.
pub fn apply_raw_file_blocks(ws_dir: &Path, reply: &str) -> usize {
    let canon_root = std::fs::canonicalize(ws_dir).unwrap_or_else(|_| ws_dir.to_path_buf());
    let mut applied = 0usize;
    let lines: Vec<&str> = reply.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if let Some(rest) = trimmed.strip_prefix("=== FILE:")
            && let Some(rel) = rest.strip_suffix("===").map(str::trim)
            && let Some(target) = safe_ws_join(&canon_root, rel)
            && i + 1 < lines.len()
            && lines[i + 1].trim().starts_with("```")
        {
            let mut body = Vec::new();
            let mut j = i + 2;
            while j < lines.len() && !lines[j].trim().starts_with("```") {
                body.push(lines[j]);
                j += 1;
            }
            if j < lines.len() && !body.is_empty() {
                let content = format!("{}\n", body.join("\n"));
                if atomic_write_bytes(&target, content.as_bytes()).is_ok() {
                    applied += 1;
                }
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    applied
}

#[derive(Debug, Clone)]
pub struct EvalTelemetryPaths {
    pub evals: PathBuf,
    pub verdicts: PathBuf,
    pub gain: PathBuf,
    pub seesaw: PathBuf,
}

impl Default for EvalTelemetryPaths {
    fn default() -> Self {
        Self {
            evals: default_model_evals_path(),
            verdicts: default_verdicts_path(),
            gain: default_gain_path(),
            seesaw: default_seesaw_path(),
        }
    }
}

#[derive(Default)]
struct TaskExecSummary {
    steps: usize,
    stats: StreamStats,
    cost_usd: f64,
    llm_err: Option<String>,
    trace_preview: String,
}

fn classify_fail_bucket(
    passed: bool,
    steps: usize,
    max_steps: usize,
    llm_err: Option<&str>,
    oracle_detail: &str,
    trace_preview: &str,
) -> Option<String> {
    if passed {
        return None;
    }
    if let Some(err) = llm_err {
        return Some(if err.contains("timed out") {
            "timeout".to_string()
        } else {
            "llm_err".to_string()
        });
    }
    if trace_preview.is_empty() {
        Some("no_tools".to_string())
    } else if steps >= max_steps {
        Some("step_budget".to_string())
    } else if oracle_detail.contains("failed")
        || oracle_detail.contains("syntax")
        || oracle_detail.contains("error")
    {
        Some("oracle_fail".to_string())
    } else {
        Some("logic_fail".to_string())
    }
}

#[derive(Clone, Copy)]
enum EvalTaskItem<'a> {
    Builtin(&'a TaskFixture),
    External(&'a ExternalTaskSpec),
}

impl EvalTaskItem<'_> {
    fn id(&self) -> &str {
        match self {
            Self::Builtin(tf) => tf.id,
            Self::External(ex) => &ex.id,
        }
    }

    fn category(&self) -> &str {
        match self {
            Self::Builtin(tf) => tf.category,
            Self::External(ex) => &ex.category,
        }
    }

    fn prompt(&self) -> &str {
        match self {
            Self::Builtin(tf) => tf.prompt,
            Self::External(ex) => &ex.prompt,
        }
    }

    fn raw_prompt(&self) -> String {
        match self {
            Self::Builtin(tf) => tf.raw_prompt.to_string(),
            Self::External(ex) => ex.raw_prompt.clone().unwrap_or_else(|| {
                format!(
                    "{}\nReturn each modified file wrapped strictly in `=== FILE: <relpath> ===` fenced blocks.",
                    ex.prompt
                )
            }),
        }
    }

    fn seed(&self, ws: &Path) -> Result<String> {
        match self {
            Self::Builtin(tf) => seed_task_workspace(tf.id, ws),
            Self::External(ex) => seed_external_task_workspace(ws, ex),
        }
    }

    fn verify(&self, ws: &Path) -> (bool, String) {
        match self {
            Self::Builtin(tf) => verify_task_oracle(tf.id, ws),
            Self::External(ex) => run_external_task_oracle(ws, ex),
        }
    }
}

async fn run_single_mode_items(
    client: &LlmClient,
    ep: &LlmEndpoint,
    mode: EvalMode,
    selected: &[EvalTaskItem<'_>],
    max_steps: usize,
    paths: &EvalTelemetryPaths,
) -> Result<ModelEvalRunRecord> {
    let mode_tag = if mode == EvalMode::Raw { "raw" } else { "harness" };

    let t_run = Instant::now();
    let mut outcomes = Vec::with_capacity(selected.len());
    let mut solved = 0usize;
    let mut sum_steps = 0usize;
    let mut sum_ttft = 0.0f64;
    let mut sum_tps = 0.0f64;
    let mut sum_prompt_tok = 0usize;
    let mut sum_cached_tok = 0usize;
    let mut sum_cost = 0.0f64;
    let mut sum_infer_tps = 0.0f64;
    let mut n_infer_tps = 0usize;
    let mut sum_think_tok = 0usize;
    let mut sum_spec_draft = 0usize;
    let mut sum_spec_acc = 0usize;
    let mut sum_slab_hits = 0usize;
    let mut sum_slab_misses = 0usize;

    for tf in selected {
        let sb = EvalSandboxDir::create(tf.id())?;
        let ws = sb.path();
        let file_ctx = tf.seed(ws)?;
        let t_task = Instant::now();

        eprintln!("[eval] running model={} mode={} task={}", ep.model, mode_tag, tf.id());
        let eval_timeout_secs = std::env::var("PROM_EVAL_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(180)
            .clamp(30, 600);
        let task_timeout = std::time::Duration::from_secs(eval_timeout_secs);
        let eff_max_steps = max_steps.clamp(2, 16);
        let exec = if mode == EvalMode::Raw {
            let rp = tf.raw_prompt();
            let prompt = if file_ctx.is_empty() {
                rp
            } else {
                format!("{rp}\n\nWorkspace files:\n{file_ctx}")
            };
            let msgs = vec![
                ChatMessage::text("system", "Return exact complete fixed file content cleanly."),
                ChatMessage::text("user", prompt),
            ];
            match tokio::time::timeout(task_timeout, client.chat_completion_stream(ep, &msgs, &[], None, None)).await {
                Ok(Ok((msg, st))) => {
                    let txt = msg.content.and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
                    let _ = apply_raw_file_blocks(ws, &txt);
                    let cost_usd = compute_stream_cost(
                        ep,
                        st.est_tokens,
                        st.prompt_tokens,
                        st.completion_tokens,
                    );
                    TaskExecSummary {
                        steps: 1,
                        stats: st,
                        cost_usd,
                        llm_err: None,
                        trace_preview: String::new(),
                    }
                }
                Ok(Err(e)) => TaskExecSummary {
                    steps: 1,
                    llm_err: Some(format!("LLM error: {e}")),
                    ..Default::default()
                },
                Err(_) => TaskExecSummary {
                    steps: 1,
                    llm_err: Some(format!("raw task timed out after {}s", task_timeout.as_secs())),
                    ..Default::default()
                },
            }
        } else {
            let mut rt = AgentRuntime::new(CuaSafetyPolicy::DryRun);
            rt.cwd = ws.to_path_buf();
            rt.toolbox = std::env::var("PROM_EVAL_TOOLBOX")
                .ok()
                .map(|v| ToolboxKit::parse(&v))
                .unwrap_or(ToolboxKit::Tree);
            rt.autonomy = AutonomyMode::Unleashed;
            rt.incognito = true;
            let mut msgs = vec![ChatMessage::text("system", rt.build_immutable_system_prompt("eval"))];
            match tokio::time::timeout(
                task_timeout,
                rt.run_chat_turn(client, ep, &mut msgs, tf.prompt(), eff_max_steps, false),
            )
            .await
            {
                Ok(Ok(res)) => {
                    let cost_usd = compute_stream_cost(
                        ep,
                        res.stats.est_tokens,
                        res.stats.prompt_tokens,
                        res.stats.completion_tokens,
                    );
                    TaskExecSummary {
                        steps: res.steps,
                        stats: res.stats,
                        cost_usd,
                        llm_err: None,
                        trace_preview: res.tool_trace.join(" | "),
                    }
                }
                Ok(Err(e)) => TaskExecSummary {
                    llm_err: Some(format!("LLM error: {e}")),
                    ..Default::default()
                },
                Err(_) => TaskExecSummary {
                    llm_err: Some(format!("harness task timed out after {}s", task_timeout.as_secs())),
                    ..Default::default()
                },
            }
        };

        let (passed, oracle_detail) = tf.verify(ws);
        let fail_bucket = classify_fail_bucket(
            passed,
            exec.steps,
            eff_max_steps,
            exec.llm_err.as_deref(),
            &oracle_detail,
            &exec.trace_preview,
        );
        let detail = if let Some(err_s) = exec.llm_err {
            format!("{oracle_detail} | {err_s}")
        } else if !passed && !exec.trace_preview.is_empty() {
            format!("{oracle_detail} | trace=[{}]", exec.trace_preview)
        } else {
            oracle_detail
        };
        let st = &exec.stats;
        let spec_accept_pct = if st.spec_drafted > 0 {
            (st.spec_accepted as f64 * 100.0) / (st.spec_drafted as f64)
        } else {
            0.0
        };
        let slab_tot = st.slab_hits + st.slab_misses;
        let slab_hit_pct = if slab_tot > 0 {
            (st.slab_hits as f64 * 100.0) / (slab_tot as f64)
        } else {
            0.0
        };
        let mut metrics_tag = String::new();
        if st.infer_tok_per_s > 0.0 || st.think_tokens > 0 || st.spec_drafted > 0 || slab_tot > 0 {
            metrics_tag = format!(
                " infer={:.1}t/s think={} spec={:.0}% slab={:.0}%",
                st.infer_tok_per_s, st.think_tokens, spec_accept_pct, slab_hit_pct
            );
        }
        let bucket_tag = fail_bucket
            .as_deref()
            .map(|b| format!(" bucket={b}"))
            .unwrap_or_default();
        eprintln!(
            "[eval] done model={} mode={} task={} pass={} steps={}{}{} ({}){}",
            ep.model,
            mode_tag,
            tf.id(),
            passed,
            exec.steps,
            metrics_tag,
            bucket_tag,
            detail,
            if passed && !exec.trace_preview.is_empty() {
                format!(" trace=[{}]", exec.trace_preview)
            } else {
                String::new()
            }
        );
        if passed {
            solved += 1;
        }
        sum_steps += exec.steps;
        sum_ttft += st.ttft_ms;
        sum_tps += st.tok_per_s;
        sum_prompt_tok += st.prompt_tokens;
        sum_cached_tok += st.cached_tokens;
        sum_cost += exec.cost_usd;
        if st.infer_tok_per_s > 0.0 {
            sum_infer_tps += st.infer_tok_per_s;
            n_infer_tps += 1;
        }
        sum_think_tok += st.think_tokens;
        sum_spec_draft += st.spec_drafted;
        sum_spec_acc += st.spec_accepted;
        sum_slab_hits += st.slab_hits;
        sum_slab_misses += st.slab_misses;

        if st.prompt_tokens > 0 || st.cached_tokens > 0 {
            record_cache_telemetry(&paths.gain, st.prompt_tokens, st.cached_tokens);
        }
        if ep.is_remote && exec.cost_usd > 0.0 {
            record_remote_spend(&paths.gain, st.prompt_tokens, exec.cost_usd);
        }

        outcomes.push(ModelEvalTaskOutcome {
            task_id: tf.id().to_string(),
            category: tf.category().to_string(),
            passed,
            steps: exec.steps,
            ttft_ms: st.ttft_ms,
            tok_per_s: st.tok_per_s,
            prompt_tokens: st.prompt_tokens,
            cached_tokens: st.cached_tokens,
            est_cost_usd: exec.cost_usd,
            wall_ms: t_task.elapsed().as_secs_f64() * 1000.0,
            infer_tok_per_s: st.infer_tok_per_s,
            think_tokens: st.think_tokens,
            spec_accept_pct,
            slab_hit_pct,
            fail_bucket,
            detail,
        });
    }

    let total = outcomes.len().max(1);
    let pass_pct = (solved as f64 * 100.0) / (total as f64);
    let cache_hit_pct = if sum_prompt_tok > 0 {
        (sum_cached_tok as f64 * 100.0) / (sum_prompt_tok as f64)
    } else {
        0.0
    };
    let rec = ModelEvalRunRecord {
        ts: unix_now_secs(),
        model: ep.model.clone(),
        mode: mode_tag.to_string(),
        is_remote: ep.is_remote,
        solved,
        total: outcomes.len(),
        pass_pct,
        avg_steps: sum_steps as f64 / total as f64,
        avg_ttft_ms: sum_ttft / total as f64,
        avg_tok_per_s: sum_tps / total as f64,
        prompt_tokens: sum_prompt_tok,
        cached_tokens: sum_cached_tok,
        cache_hit_pct,
        est_cost_usd: sum_cost,
        wall_ms: t_run.elapsed().as_secs_f64() * 1000.0,
        avg_infer_tok_per_s: if n_infer_tps > 0 {
            sum_infer_tps / (n_infer_tps as f64)
        } else {
            0.0
        },
        think_tokens: sum_think_tok,
        spec_accept_pct: if sum_spec_draft > 0 {
            (sum_spec_acc as f64 * 100.0) / (sum_spec_draft as f64)
        } else {
            0.0
        },
        slab_hit_pct: if sum_slab_hits + sum_slab_misses > 0 {
            (sum_slab_hits as f64 * 100.0) / ((sum_slab_hits + sum_slab_misses) as f64)
        } else {
            0.0
        },
        tasks: outcomes,
    };

    let _ = record_model_eval(&paths.evals, &rec);
    record_verdict(
        &paths.verdicts,
        solved == rec.total && rec.total > 0,
        &format!("eval:{mode_tag}:{}", ep.model),
        &format!("{}/{} passed ({:.0}%)", solved, rec.total, rec.pass_pct),
    );
    if mode_tag == "harness" {
        let _ = check_and_update_seesaw(
            &paths.seesaw,
            &format!("eval:{}", ep.model),
            pass_pct / 100.0,
            0.05,
        );
    }
    Ok(rec)
}

/// Evaluate one or more endpoints across the reproducible sandbox suite (`raw`, `harness`, or `ab`).
pub async fn run_model_eval_suite(
    client: &LlmClient,
    endpoints: &[LlmEndpoint],
    mode: EvalMode,
    filter: EvalTaskFilter,
    max_steps: usize,
) -> Result<Vec<ModelEvalRunRecord>> {
    run_model_eval_suite_with_paths(
        client,
        endpoints,
        mode,
        filter,
        max_steps,
        &EvalTelemetryPaths::default(),
    )
    .await
}

/// Evaluate endpoints against loaded external JSONL benchmark tasks (`raw`, `harness`, or `ab`).
pub async fn run_external_eval_suite(
    client: &LlmClient,
    endpoints: &[LlmEndpoint],
    mode: EvalMode,
    tasks: &[ExternalTaskSpec],
    max_steps: usize,
) -> Result<Vec<ModelEvalRunRecord>> {
    run_external_eval_suite_with_paths(
        client,
        endpoints,
        mode,
        tasks,
        max_steps,
        &EvalTelemetryPaths::default(),
    )
    .await
}

/// Evaluate endpoints against external JSONL tasks with explicit `EvalTelemetryPaths`.
pub async fn run_external_eval_suite_with_paths(
    client: &LlmClient,
    endpoints: &[LlmEndpoint],
    mode: EvalMode,
    tasks: &[ExternalTaskSpec],
    max_steps: usize,
    paths: &EvalTelemetryPaths,
) -> Result<Vec<ModelEvalRunRecord>> {
    let items: Vec<EvalTaskItem<'_>> = tasks.iter().map(EvalTaskItem::External).collect();
    run_items_for_endpoints(client, endpoints, mode, &items, max_steps, paths).await
}

async fn run_items_for_endpoints(
    client: &LlmClient,
    endpoints: &[LlmEndpoint],
    mode: EvalMode,
    items: &[EvalTaskItem<'_>],
    max_steps: usize,
    paths: &EvalTelemetryPaths,
) -> Result<Vec<ModelEvalRunRecord>> {
    let mut results = Vec::new();
    for ep in endpoints {
        match mode {
            EvalMode::Raw => {
                results.push(run_single_mode_items(client, ep, EvalMode::Raw, items, max_steps, paths).await?);
            }
            EvalMode::Harness => {
                results.push(run_single_mode_items(client, ep, EvalMode::Harness, items, max_steps, paths).await?);
            }
            EvalMode::Ab => {
                results.push(run_single_mode_items(client, ep, EvalMode::Raw, items, max_steps, paths).await?);
                results.push(run_single_mode_items(client, ep, EvalMode::Harness, items, max_steps, paths).await?);
            }
        }
    }
    Ok(results)
}

/// Evaluate endpoints while directing telemetry output to explicit `EvalTelemetryPaths` (for isolated tests).
pub async fn run_model_eval_suite_with_paths(
    client: &LlmClient,
    endpoints: &[LlmEndpoint],
    mode: EvalMode,
    filter: EvalTaskFilter,
    max_steps: usize,
    paths: &EvalTelemetryPaths,
) -> Result<Vec<ModelEvalRunRecord>> {
    let selected_ids = eval_task_ids_for(filter);
    let items: Vec<EvalTaskItem<'_>> = TASKS
        .iter()
        .filter(|t| selected_ids.contains(&t.id))
        .map(EvalTaskItem::Builtin)
        .collect();
    run_items_for_endpoints(client, endpoints, mode, &items, max_steps, paths).await
}
