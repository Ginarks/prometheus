//! Pure-Rust PageRank symbol repo mapper for compact project architecture context.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use regex::Regex;

#[derive(Debug, Clone)]
pub struct RankedSymbolFile {
    pub rel_path: String,
    pub score: f64,
    pub symbols: Vec<String>,
}

const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
];

fn is_source_file(p: &Path) -> bool {
    matches!(
        p.extension().and_then(|e| e.to_str()),
        Some("rs" | "py" | "ts" | "tsx" | "js" | "go" | "c" | "cpp" | "h")
    )
}

fn collect_repo_files(dir: &Path, out: &mut Vec<PathBuf>, cap: usize) {
    if out.len() >= cap {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if out.len() >= cap {
            break;
        }
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if std::fs::symlink_metadata(&p).is_ok_and(|m| m.file_type().is_symlink()) {
            continue;
        }
        if p.is_dir() {
            if !SKIP_DIRS.contains(&name) && !name.starts_with('.') {
                collect_repo_files(&p, out, cap);
            }
        } else if p.is_file() && is_source_file(&p) {
            out.push(p);
        }
    }
}

const MAX_REPOMAP_FILE_BYTES: u64 = 512 * 1024;

fn read_bounded_source(p: &Path) -> Option<String> {
    let meta = std::fs::symlink_metadata(p).ok()?;
    if !meta.file_type().is_file() || meta.len() > MAX_REPOMAP_FILE_BYTES {
        return None;
    }
    std::fs::read_to_string(p).ok()
}

/// Extract definitions and compute PageRank over cross-file symbol references.
pub fn build_pagerank_repomap(root: &Path, max_chars: usize) -> String {
    let mut files = Vec::new();
    collect_repo_files(root, &mut files, 180);
    if files.is_empty() {
        return String::new();
    }

    let def_re = Regex::new(
        r"(?m)^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|def|class|interface|type)\s+([A-Za-z_][A-Za-z0-9_]{2,})",
    )
    .expect("valid def regex");

    let n = files.len();
    let mut rels = Vec::with_capacity(n);
    let mut contents = Vec::with_capacity(n);
    let mut file_defs: Vec<Vec<String>> = Vec::with_capacity(n);
    let mut sym_owners: HashMap<String, Vec<usize>> = HashMap::new();

    for (idx, p) in files.iter().enumerate() {
        let rel = p
            .strip_prefix(root)
            .unwrap_or(p)
            .to_string_lossy()
            .to_string();
        let text = read_bounded_source(p).unwrap_or_default();
        let mut syms = Vec::new();
        let mut seen = HashSet::new();
        for cap in def_re.captures_iter(&text) {
            if let Some(m) = cap.get(1) {
                let s = m.as_str().to_string();
                if seen.insert(s.clone()) {
                    sym_owners.entry(s.clone()).or_default().push(idx);
                    if syms.len() < 12 {
                        syms.push(s);
                    }
                }
            }
        }
        rels.push(rel);
        contents.push(text);
        file_defs.push(syms);
    }

    // Build adjacency: file i -> file j if i references a symbol defined in j (j != i)
    let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        let mut targets = HashSet::new();
        for (sym, owners) in &sym_owners {
            if contents[i].contains(sym.as_str()) {
                for &j in owners {
                    if j != i {
                        targets.insert(j);
                    }
                }
            }
        }
        edges[i] = targets.into_iter().collect();
    }

    // 12 iterations of PageRank (d = 0.85)
    let mut rank = vec![1.0 / (n as f64); n];
    let damp = 0.85;
    for _ in 0..12 {
        let mut next = vec![(1.0 - damp) / (n as f64); n];
        for i in 0..n {
            if edges[i].is_empty() {
                continue;
            }
            let share = damp * rank[i] / (edges[i].len() as f64);
            for &j in &edges[i] {
                next[j] += share;
            }
        }
        rank = next;
    }

    let mut ranked: Vec<RankedSymbolFile> = (0..n)
        .filter(|&i| !file_defs[i].is_empty())
        .map(|i| RankedSymbolFile {
            rel_path: rels[i].clone(),
            score: rank[i],
            symbols: file_defs[i].clone(),
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });

    let mut out = String::from("## Repo Map (PageRank)\n");
    for item in ranked {
        let line = format!("- `{}`: {}\n", item.rel_path, item.symbols.join(", "));
        if out.len() + line.len() > max_chars {
            break;
        }
        out.push_str(&line);
    }
    out
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SymbolSpan {
    pub file: String,
    pub symbol: String,
    pub start_line: usize,
    pub end_line: usize,
    pub snippet: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SymbolRef {
    pub file: String,
    pub line: usize,
    pub text: String,
}

fn gather_target_files(root: &Path, path_hint: Option<&str>, cap: usize) -> Vec<PathBuf> {
    let canon_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    if let Some(hint) = path_hint.map(str::trim).filter(|s| !s.is_empty()) {
        if hint.contains("..") {
            return Vec::new();
        }
        let cand = if Path::new(hint).is_absolute() {
            PathBuf::from(hint)
        } else {
            root.join(hint)
        };
        if std::fs::symlink_metadata(&cand).is_ok_and(|m| m.file_type().is_symlink()) {
            return Vec::new();
        }
        let Ok(canon_cand) = std::fs::canonicalize(&cand) else {
            return Vec::new();
        };
        if !canon_cand.starts_with(&canon_root) {
            return Vec::new();
        }
        if canon_cand.is_file() {
            if crate::system::is_sensitive_credential_path(&canon_cand) {
                return Vec::new();
            }
            return vec![canon_cand];
        }
        if canon_cand.is_dir() {
            let mut files = Vec::new();
            collect_repo_files(&canon_cand, &mut files, cap);
            return files;
        }
    }
    let mut files = Vec::new();
    collect_repo_files(root, &mut files, cap);
    files
}

fn extract_block_end(lines: &[&str], start_idx: usize, is_python: bool) -> usize {
    if is_python {
        let base_indent = lines[start_idx].chars().take_while(|c| c.is_whitespace()).count();
        let mut end = start_idx;
        for (i, line) in lines.iter().enumerate().skip(start_idx + 1).take(120) {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                end = i;
                continue;
            }
            let indent = line.chars().take_while(|c| c.is_whitespace()).count();
            if indent <= base_indent {
                break;
            }
            end = i;
        }
        return end;
    }
    let mut depth: i32 = 0;
    let mut seen_open = false;
    for (i, line) in lines.iter().enumerate().skip(start_idx).take(160) {
        for ch in line.chars() {
            if ch == '{' {
                depth += 1;
                seen_open = true;
            } else if ch == '}' {
                depth -= 1;
            }
        }
        if seen_open && depth <= 0 {
            return i;
        }
        if !seen_open && i > start_idx + 4 && line.trim_end().ends_with(';') {
            return i;
        }
    }
    (start_idx + 39).min(lines.len().saturating_sub(1))
}

/// Locate exact symbol definitions across source files and return their bounded source blocks.
pub fn find_symbol_span(
    root: &Path,
    path_hint: Option<&str>,
    symbol: &str,
    cap: usize,
) -> Vec<SymbolSpan> {
    let needle = symbol.trim();
    if needle.is_empty() {
        return Vec::new();
    }
    let pat = format!(
        r"(?m)^\s*(?:export\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:fn|struct|enum|trait|impl|def|class|interface|type|function|const|func)\s+{}\b",
        regex::escape(needle)
    );
    let Ok(def_re) = Regex::new(&pat) else {
        return Vec::new();
    };
    let files = gather_target_files(root, path_hint, 220);
    let mut out = Vec::new();
    for p in files {
        if out.len() >= cap.max(1) {
            break;
        }
        let Ok(text) = std::fs::read_to_string(&p) else {
            continue;
        };
        let lines: Vec<&str> = text.lines().collect();
        let is_py = p.extension().and_then(|e| e.to_str()) == Some("py");
        let rel = p.strip_prefix(root).unwrap_or(&p).to_string_lossy().to_string();
        for (idx, line) in lines.iter().enumerate() {
            if def_re.is_match(line) {
                let end_idx = extract_block_end(&lines, idx, is_py);
                let snippet = lines[idx..=end_idx]
                    .iter()
                    .enumerate()
                    .map(|(off, l)| format!("{:>4} | {l}", idx + off + 1))
                    .collect::<Vec<_>>()
                    .join("\n");
                out.push(SymbolSpan {
                    file: rel.clone(),
                    symbol: needle.to_string(),
                    start_line: idx + 1,
                    end_line: end_idx + 1,
                    snippet,
                });
                if out.len() >= cap.max(1) {
                    break;
                }
            }
        }
    }
    out
}

/// Find non-comment word-boundary references / call sites for `symbol` across the workspace.
pub fn find_symbol_refs(
    root: &Path,
    path_hint: Option<&str>,
    symbol: &str,
    cap: usize,
) -> Vec<SymbolRef> {
    let needle = symbol.trim();
    if needle.is_empty() {
        return Vec::new();
    }
    let Ok(word_re) = Regex::new(&format!(r"\b{}\b", regex::escape(needle))) else {
        return Vec::new();
    };
    let files = gather_target_files(root, path_hint, 260);
    let mut out = Vec::new();
    for p in files {
        if out.len() >= cap.max(1) {
            break;
        }
        let Ok(text) = std::fs::read_to_string(&p) else {
            continue;
        };
        let rel = p.strip_prefix(root).unwrap_or(&p).to_string_lossy().to_string();
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") || trimmed.starts_with('#') || !word_re.is_match(trimmed) {
                continue;
            }
            out.push(SymbolRef {
                file: rel.clone(),
                line: idx + 1,
                text: trimmed.chars().take(180).collect(),
            });
            if out.len() >= cap.max(1) {
                break;
            }
        }
    }
    out
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct CallEdgeHit {
    pub file: String,
    pub line: usize,
    pub caller: String,
    pub target: String,
    pub snippet: String,
}

/// Extract structural caller -> callee edges for `symbol` by tracking enclosing function scopes (`xerj-org/xerj`).
pub fn find_call_edges(root: &Path, symbol: &str, cap: usize) -> Vec<CallEdgeHit> {
    let needle = symbol.trim();
    if needle.is_empty() {
        return Vec::new();
    }
    let Ok(call_re) = Regex::new(&format!(r"\b{}\s*\(", regex::escape(needle))) else {
        return Vec::new();
    };
    let fn_re = Regex::new(
        r"^\s*(?:export\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:fn|def|function|func)\s+([A-Za-z_][A-Za-z0-9_]*)",
    )
    .expect("fn def regex");
    let files = gather_target_files(root, None, 260);
    let mut out = Vec::new();

    for p in files {
        if out.len() >= cap.max(1) {
            break;
        }
        let Ok(text) = std::fs::read_to_string(&p) else {
            continue;
        };
        let rel = p.strip_prefix(root).unwrap_or(&p).to_string_lossy().to_string();
        let mut cur_fn = String::from("<module>");
        let mut brace_depth = 0isize;
        let mut fn_start_depth = 0isize;
        let is_py = p.extension().and_then(|e| e.to_str()) == Some("py");

        for (idx, raw_line) in text.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.starts_with("//") || trimmed.starts_with('#') {
                continue;
            }
            if let Some(c) = fn_re.captures(raw_line)
                && let Some(m) = c.get(1)
            {
                cur_fn = m.as_str().to_string();
                fn_start_depth = brace_depth;
            }
            if cur_fn != needle && call_re.is_match(trimmed) {
                out.push(CallEdgeHit {
                    file: rel.clone(),
                    line: idx + 1,
                    caller: cur_fn.clone(),
                    target: needle.to_string(),
                    snippet: trimmed.chars().take(160).collect(),
                });
                if out.len() >= cap.max(1) {
                    break;
                }
            }
            if !is_py {
                for ch in raw_line.chars() {
                    if ch == '{' {
                        brace_depth += 1;
                    } else if ch == '}' {
                        brace_depth -= 1;
                        if brace_depth <= fn_start_depth && cur_fn != "<module>" {
                            cur_fn = "<module>".to_string();
                        }
                    }
                }
            }
        }
    }
    out
}
