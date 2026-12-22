//! Stamps the binary with the source it was built from, so a measurement
//! can name the exact commit, dirty state and feature set behind it:
//! `hips --version`. A build outside a git checkout (a source tarball, a
//! packaged build without `.git`) reports `git unknown`.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Everything compiled into the binary. The dirty check and the re-run
/// triggers share this list: an input checked but not watched (or the
/// reverse) would leave a stale stamp.
const INPUTS: [&str; 8] = [
    "build.rs",
    "Cargo.toml",
    "Cargo.lock",
    ".cargo",
    "src",
    "crates",
    "tree-sitters",
    "vendor",
];

/// Trimmed stdout, or `None` when git is missing or the command fails.
fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .args(args)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8(out.stdout).ok()?.trim().to_string())
}

/// Whether this package is the root of the enclosing checkout. Sources
/// unpacked inside some other repository must not take that one's commit.
fn is_own_checkout() -> bool {
    let Some(top) = git(&["rev-parse", "--show-toplevel"]) else {
        return false;
    };
    let Some(here) = std::env::var_os("CARGO_MANIFEST_DIR") else {
        return false;
    };
    match (Path::new(&top).canonicalize(), Path::new(&here).canonicalize()) {
        (Ok(top), Ok(here)) => top == here,
        _ => false,
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let sha = is_own_checkout()
        .then(|| git(&["rev-parse", "--short=12", "HEAD"]))
        .flatten();
    let stamp = match &sha {
        Some(sha) => {
            let date = git(&["log", "-1", "--format=%cs"]).unwrap_or_default();
            // Build inputs only, new files included: a README edit or a
            // scratch file does not change the binary. If git cannot tell,
            // do not claim the tree is clean.
            let mut status = vec!["status", "--porcelain", "--untracked-files=normal", "--"];
            status.extend(INPUTS);
            let clean = git(&status).is_some_and(|s| s.is_empty());
            let dirty = if clean { "" } else { "-dirty" };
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
    // Re-stamp when HEAD moves (commit, checkout, reset) or a build input
    // is edited, so `-dirty` cannot go stale. The reflog covers a commit on
    // a branch whose ref is still packed and so has no file to watch. The
    // index is left out: staging does not change what is compiled, and
    // watching it would recompile the crate after every `git add`. Paths
    // come from git so worktrees (where .git is a file) work; a path that
    // does not exist is never watched, because cargo treats a missing
    // rerun-if-changed path as always changed.
    let mut watch: Vec<PathBuf> = INPUTS.iter().map(PathBuf::from).collect();
    let mut git_paths = vec!["HEAD".to_string(), "logs/HEAD".to_string(), "packed-refs".to_string()];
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
