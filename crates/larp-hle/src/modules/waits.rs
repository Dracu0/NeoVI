//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`larp_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
//!
//! Opt-in `LARP_WAIT_SPIN_US=<us>` (default `0`, clamped to `200`) lets
//! title-imported non-alertable single-object waits poll briefly before
//! blocking.
#![allow(non_snake_case)]

use std::hint::spin_loop;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HANDLE, WAIT_TIMEOUT};
use windows_sys::Win32::System::Threading::{
    WaitForSingleObject as host_wait_for_single_object,
    WaitForSingleObjectEx as host_wait_for_single_object_ex,
};

use super::apu::workers;
use crate::{HleModule, hle_export, runtime};

/// `Sleep(ms)`: the return address is the place, and it is on the stack
/// only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from::<false>)
}

// Choose the entry point when registering imports. Regular Sleep calls
// have no audio bookkeeping, TLS lookups or extra timing checks.
#[unsafe(naked)]
extern "system" fn timed_Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from::<true>)
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from<const TIMED: bool>(ms: u32, caller: usize) {
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image()
        .and_then(|base| caller.checked_sub(base))
        .unwrap_or(0);
    // SAFETY: plain wait.
    let sleep = || unsafe { windows_sys::Win32::System::Threading::Sleep(ms) };
    larp_gpu::framewaits::title_sleep(place, ms, || {
        if TIMED {
            workers::timed_sleep(place, ms, sleep);
        } else {
            sleep();
        }
    });
}

/// Maximum spin window accepted from the environment.
const MAX_WAIT_SPIN_US: u32 = 200;

/// Poll cadence while the title's wait is in its short spin window.
const WAIT_POLL_INTERVAL: Duration = Duration::from_micros(1);

fn parse_wait_spin_us(raw: Option<&str>, default_us: u32) -> u32 {
    match raw {
        None => default_us.min(MAX_WAIT_SPIN_US),
        Some(value) if value.trim().is_empty() => default_us.min(MAX_WAIT_SPIN_US),
        Some(value) => value.trim().parse::<u32>().unwrap_or(0).min(MAX_WAIT_SPIN_US),
    }
}

fn wait_spin_us() -> u32 {
    static SPIN_US: OnceLock<u32> = OnceLock::new();
    *SPIN_US.get_or_init(|| parse_wait_spin_us(std::env::var("LARP_WAIT_SPIN_US").ok().as_deref(), 0))
}

#[inline]
fn wait_with_spin(timeout_ms: u32, spin_us: u32, mut wait: impl FnMut(u32) -> u32) -> u32 {
    if timeout_ms == 0 || spin_us == 0 {
        return wait(timeout_ms);
    }
    let deadline = Instant::now() + Duration::from_micros(u64::from(spin_us));
    let mut first_poll = true;
    loop {
        if !first_poll && Instant::now() >= deadline {
            break;
        }
        first_poll = false;
        let result = wait(0);
        if result != WAIT_TIMEOUT {
            return result;
        }
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let next_poll = now + WAIT_POLL_INTERVAL;
        while {
            let now = Instant::now();
            now < next_poll && now < deadline
        } {
            spin_loop();
        }
    }
    wait(timeout_ms)
}

#[inline]
fn wait_ex_with_spin(
    timeout_ms: u32,
    spin_us: u32,
    alertable: i32,
    mut wait: impl FnMut(u32, i32) -> u32,
) -> u32 {
    if alertable != 0 {
        return wait(timeout_ms, alertable);
    }
    wait_with_spin(timeout_ms, spin_us, |timeout| wait(timeout, alertable))
}

extern "system" fn WaitForSingleObject(handle: HANDLE, timeout_ms: u32) -> u32 {
    wait_with_spin(timeout_ms, wait_spin_us(), |timeout| unsafe {
        host_wait_for_single_object(handle, timeout)
    })
}

extern "system" fn WaitForSingleObjectEx(handle: HANDLE, timeout_ms: u32, alertable: i32) -> u32 {
    wait_ex_with_spin(timeout_ms, wait_spin_us(), alertable, |timeout, alertable| unsafe {
        host_wait_for_single_object_ex(handle, timeout, alertable)
    })
}

pub(crate) fn module() -> HleModule {
    let mut export = hle_export!(Sleep);
    if workers::timing_enabled() {
        export.address = timed_Sleep as *const () as usize;
    }
    let mut exports = vec![export];
    if wait_spin_us() != 0 {
        exports.push(hle_export!(WaitForSingleObject));
        exports.push(hle_export!(WaitForSingleObjectEx));
    }
    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::WAIT_OBJECT_0;

    #[test]
    fn spin_setting_is_opt_in_and_bounded() {
        assert_eq!(parse_wait_spin_us(None, 0), 0);
        assert_eq!(parse_wait_spin_us(Some(""), 50), 50);
        assert_eq!(parse_wait_spin_us(Some("0"), 50), 0);
        assert_eq!(parse_wait_spin_us(Some(" 50 "), 0), 50);
        assert_eq!(parse_wait_spin_us(Some("201"), 0), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("invalid"), 50), 0);
    }

    #[test]
    fn signaled_and_alertable_waits_behave() {
        let mut calls = Vec::new();
        assert_eq!(
            wait_with_spin(100, 50, |t| {
                calls.push(t);
                WAIT_OBJECT_0
            }),
            WAIT_OBJECT_0
        );
        assert_eq!(calls, [0]);

        let mut alert_calls = Vec::new();
        assert_eq!(
            wait_ex_with_spin(25, 50, 1, |t, a| {
                alert_calls.push((t, a));
                WAIT_OBJECT_0
            }),
            WAIT_OBJECT_0
        );
        assert_eq!(alert_calls, [(25, 1)]);
    }
}
