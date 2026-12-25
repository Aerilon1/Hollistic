//! The exit codes of a worker whose delay-loaded CUDA DLL didn't load.

use effectcraft_aibridge::proc::{DELAY_LOAD_MODULE, DELAY_LOAD_PROC, exit_text, is_delay_load_failure};

#[test]
fn a_delay_load_exception_is_named_and_recognised() {
    for code in [DELAY_LOAD_MODULE, DELAY_LOAD_PROC] {
        assert!(is_delay_load_failure(Some(code)));
        let why = exit_text("the ML worker", Some(code));
        assert!(why.contains("didn't load") && why.contains("wrong version"), "{why}");
    }
    assert_eq!(DELAY_LOAD_MODULE as u32, 0xC06D_007E);
    assert_eq!(DELAY_LOAD_PROC as u32, 0xC06D_007F);
    assert!(!is_delay_load_failure(Some(0)) && !is_delay_load_failure(None) && !is_delay_load_failure(Some(0xC000_0135_u32 as i32)));
    assert_eq!(exit_text("w", Some(0xC000_0135_u32 as i32)), "w could not start: a DLL it needs is missing or the wrong version");
    assert_eq!(exit_text("w", Some(0)), "w exited");
    assert_eq!(exit_text("w", Some(-1)), "w stopped (exit code 0xffffffff)");
    assert_eq!(exit_text("w", Some(3)), "w stopped (exit code 3)");
    assert_eq!(exit_text("w", None), "w was killed");
}
