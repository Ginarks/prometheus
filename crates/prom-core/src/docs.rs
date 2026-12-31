//! Document text extraction for `.pdf` (`pdftotext`) and `.epub` (`unzip -p`).

use std::path::Path;
use std::process::Command;

use anyhow::{Result, bail};

fn strip_xml_tags(raw: &str, out: &mut String, max_chars: usize) {
    let mut in_tag = false;
    let mut last_ws = true;
    for ch in raw.chars() {
        if out.len() >= max_chars {
            break;
        }
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                if !last_ws {
                    out.push(' ');
                    last_ws = true;
                }
            }
            c if !in_tag => {
                if c.is_whitespace() {
                    if !last_ws {
                        out.push(if c == '\n' { '\n' } else { ' ' });
                        last_ws = true;
                    }
                } else {
                    out.push(c);
                    last_ws = false;
                }
            }
            _ => {}
        }
    }
}

/// Extract readable plain text from `.pdf`, `.epub`, or regular text files up to `max_chars`.
pub fn extract_document_text(path: &Path, max_chars: usize) -> Result<String> {
    if !path.is_file() {
        bail!("document not found: {}", path.display());
    }
    if crate::system::is_sensitive_credential_path(path) {
        bail!("refusing credential/secret document `{}`", path.display());
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if ext == "pdf" {
        let out = Command::new("pdftotext")
            .args(["-layout", "--", &path.to_string_lossy(), "-"])
            .output()?;
        if !out.status.success() {
            bail!(
                "pdftotext failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        let s = String::from_utf8_lossy(&out.stdout);
        return Ok(s.chars().take(max_chars).collect());
    }

    if ext == "epub" {
        let list = Command::new("unzip")
            .args(["-Z1", "--", &path.to_string_lossy()])
            .output()?;
        if !list.status.success() {
            bail!("unzip listing failed for {}", path.display());
        }
        let entries: Vec<String> = String::from_utf8_lossy(&list.stdout)
            .lines()
            .filter(|l| {
                !l.starts_with('-')
                    && !l.contains("..")
                    && (l.ends_with(".xhtml") || l.ends_with(".html") || l.ends_with(".htm"))
            })
            .map(str::to_string)
            .collect();
        let mut text = String::new();
        for ent in entries.into_iter().take(40) {
            if text.len() >= max_chars {
                break;
            }
            if let Ok(part) = Command::new("unzip")
                .args(["-p", &path.to_string_lossy(), "--", &ent])
                .output()
                && part.status.success()
            {
                let html = String::from_utf8_lossy(&part.stdout);
                strip_xml_tags(&html, &mut text, max_chars);
                text.push('\n');
            }
        }
        return Ok(text.chars().take(max_chars).collect());
    }

    let meta = std::fs::metadata(path)?;
    if meta.len() > 4 * 1024 * 1024 {
        bail!("document too large ({} bytes > 4 MiB): {}", meta.len(), path.display());
    }
    let raw = std::fs::read_to_string(path)?;
    Ok(raw.chars().take(max_chars).collect())
}
