//! Regression checks over the checked-in HLSL replacements in `shaders/replace`.
//!
//! Adapted from `clancy-larp` (`da584218d2`) and `larpcity/larp` (`0cae1a75be`, #6475),
//! GPL-3.0-or-later.

use std::fs;
use std::path::{Path, PathBuf};

fn replace_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("shaders")
        .join("replace")
}

/// Strip `//` line comments and `/* ... */` block comments while keeping line numbers.
fn strip_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            }
        } else {
            let ch = source[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn collect_hlsl(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display()));
    for entry in entries {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_hlsl(&path, out);
        } else if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("hlsl" | "hlsli")
        ) {
            out.push(path);
        }
    }
}

/// AMD's Windows DXIL compiler (`amdxc64.dll`) removes the device (`0x887A0020`)
/// when compiling out-of-line helper calls introduced by `[noinline]` (#6475).
#[test]
fn no_replacement_keeps_a_function_out_of_line() {
    let dir = replace_dir();
    let mut files = Vec::new();
    collect_hlsl(&dir, &mut files);
    files.sort();
    assert!(!files.is_empty(), "expected HLSL files in {}", dir.display());

    let mut hits = Vec::new();
    for path in files {
        let raw = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let code = strip_comments(&raw);
        for (idx, line) in code.lines().enumerate() {
            let compact: String = line.chars().filter(|c| !c.is_whitespace()).collect();
            if compact.to_ascii_lowercase().contains("[noinline]") {
                hits.push(format!("{}:{}: {}", path.display(), idx + 1, line.trim()));
            }
        }
    }
    assert!(
        hits.is_empty(),
        "found forbidden [noinline] attributes in shaders/replace:\n{}",
        hits.join("\n")
    );
}
