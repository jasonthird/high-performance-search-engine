//! `hips --version` names the source the binary was built from.

use std::process::Command;

#[test]
fn version_reports_package_version_and_source() {
    let out = Command::new(env!("CARGO_BIN_EXE_hips")).arg("--version").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains(env!("CARGO_PKG_VERSION")), "{text}");
    assert!(text.contains("(git ") && text.contains("; features "), "{text}");
}
