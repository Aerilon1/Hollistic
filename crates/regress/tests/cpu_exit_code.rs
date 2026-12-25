//! `effectcraft-regress cpu <name>` exits non-zero when nothing matches the name
//! (a typo must not pass a checkpoint). Like `cpu_tier.rs`, the gate leaves this out of its tests
//! step (it needs the exe, which the running gate occupies).

use std::process::Command;

#[test]
fn an_unknown_workflow_name_exits_non_zero_and_says_why() {
    let out = Command::new(env!("CARGO_BIN_EXE_effectcraft-regress"))
        .args(["cpu", "no-such-workflow"])
        .output()
        .unwrap_or_else(|e| panic!("start effectcraft-regress: {e}"));
    assert!(!out.status.success(), "exit {:?}", out.status.code());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("no workflow matches `no-such-workflow`"), "{err}");
}
