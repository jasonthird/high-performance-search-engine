//! Stamps the binary with the source it was built from, so a measurement
//! can name the exact commit, dirty state and feature set behind it:
//! `hips --version`. A build outside a git checkout (a source tarball, a
//! packaged build without `.git`) reports `git unknown`.

use std::path::PathBuf;
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (!s.is_empty()).then_some(s)
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let sha = git(&["rev-parse", "--short=12", "HEAD"]);
    let stamp = match &sha {
        Some(sha) => {
            let date = git(&["log", "-1", "--format=%cs"]).unwrap_or_default();
            // Tracked changes only: build output and scratch files are not
            // source. `git status` exits 0 with empty output on a clean tree.
            let dirty = if git(&["status", "--porcelain", "--untracked-files=no"]).is_some() {
                "-dirty"
            } else {
                ""
            };
            format!("git {sha}{dirty} {date}")
        }
        None => "git unknown".to_string(),
    };

    // CARGO_FEATURE_<NAME> is set for every enabled feature.
    let mut features: Vec<String> = std::env::vars()
        .filter_map(|(k, _)| k.strip_prefix("CARGO_FEATURE_").map(|f| f.to_lowercase()))
        .collect();
    features.sort();
    let features = if features.is_empty() {
        "none".to_string()
    } else {
        features.join(",")
    };
    let target = std::env::var("TARGET").unwrap_or_default();
    let profile = std::env::var("PROFILE").unwrap_or_default();

    println!(
        "cargo:rustc-env=HIPS_BUILD_VERSION={} ({stamp}; features {features}; {target} {profile})",
        std::env::var("CARGO_PKG_VERSION").unwrap_or_default()
    );

    if sha.is_none() {
        return;
    }
    // Re-stamp when HEAD moves (commit, checkout, reset), the index changes
    // (add) or a source file is edited, so `-dirty` cannot go stale. Paths
    // come from git so worktrees (where .git is a file) and packed refs
    // work; a path that does not exist is never watched, because cargo
    // treats a missing rerun-if-changed path as always changed.
    let mut watch: Vec<PathBuf> = ["src", "crates", "Cargo.toml", "Cargo.lock"]
        .iter()
        .map(PathBuf::from)
        .collect();
    let mut git_paths = vec!["HEAD".to_string(), "index".to_string(), "packed-refs".to_string()];
    if let Some(head_ref) = git(&["symbolic-ref", "-q", "HEAD"]) {
        git_paths.push(head_ref);
    }
    for p in &git_paths {
        if let Some(path) = git(&["rev-parse", "--git-path", p]) {
            watch.push(PathBuf::from(path));
        }
    }
    for p in watch.into_iter().filter(|p| p.exists()) {
        println!("cargo:rerun-if-changed={}", p.display());
    }
}
