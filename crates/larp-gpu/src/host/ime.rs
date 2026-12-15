//! Chinese / CJK IME and TSF suppression for the game window.
//!
//! A console title has no Win32 text input fields, yet Windows attaches IMM32
//! and Text Services Framework (TSF) input methods (Microsoft Pinyin, Sogou
//! Pinyin, etc.) to top-level windows by default. Pressing Shift (sprint) or
//! CapsLock then toggles the IME and opens a composition or candidate window
//! over the game.
//!
//! We suppress both layers without altering the user's system keyboard layout:
//! 1. At process startup (before any window is created), call
//!    `ImmDisableIME(u32::MAX)` and `ImmDisableTextFrameService(u32::MAX)`
//!    from `imm32.dll` (resolved dynamically so `imm32.dll` is never a hard PE
//!    import) to disable IMM32 and TSF for all threads in the game process.
//!    The launcher is a separate process and keeps its own text input.
//! 2. On each game window (at creation, on `WM_SETFOCUS`, and on
//!    `WM_INPUTLANGCHANGE`), detach any IMM context via
//!    `ImmAssociateContextEx(hwnd, null, 0)` (falling back to
//!    `ImmAssociateContext(hwnd, null)`).
//! 3. In the game window's `WndProc`, swallow `WM_IME_*` messages and return
//!    `0` so `DefWindowProcW` never creates or displays IME UI.
//!
//! Set `LARP_KEEP_IME=1` to opt out and keep normal Windows IME behaviour.

use std::ffi::c_void;
use std::sync::OnceLock;

/// `idThread = -1` (`0xFFFF_FFFF`): apply to every thread in the current process.
const ALL_THREADS: u32 = u32::MAX;

// Win32 window messages relevant to IME suppression (stable WinUser.h constants).
const WM_SETFOCUS: u32 = 0x0007;
const WM_INPUTLANGCHANGE: u32 = 0x0051;
const WM_IME_STARTCOMPOSITION: u32 = 0x010D;
const WM_IME_ENDCOMPOSITION: u32 = 0x010E;
const WM_IME_COMPOSITION: u32 = 0x010F;
const WM_IME_SETCONTEXT: u32 = 0x0281;
const WM_IME_NOTIFY: u32 = 0x0282;
const WM_IME_CONTROL: u32 = 0x0283;
const WM_IME_COMPOSITIONFULL: u32 = 0x0284;
const WM_IME_SELECT: u32 = 0x0285;
const WM_IME_CHAR: u32 = 0x0286;
const WM_IME_REQUEST: u32 = 0x0288;
const WM_IME_KEYDOWN: u32 = 0x0290;
const WM_IME_KEYUP: u32 = 0x0291;

/// Outcome of disabling process-wide IMM32 and TSF input methods at startup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessImeResult {
    /// Whether IME suppression is active (`false` when `LARP_KEEP_IME=1`).
    pub suppressed: bool,
    /// Whether `ImmDisableIME(u32::MAX)` reported success.
    pub imm32_disabled: bool,
    /// Whether `ImmDisableTextFrameService(u32::MAX)` reported success.
    pub tsf_disabled: bool,
}

/// How the game window's `WndProc` should handle a message for IME suppression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImeAction {
    /// Leave the message untouched for the rest of the window procedure.
    PassThrough,
    /// Detach the window's IMM context, then let the message pass through.
    DetachAndPassThrough,
    /// Consume the message and return `0` without forwarding to `DefWindowProcW`.
    Swallow,
}

/// Pure decision function: given whether `LARP_KEEP_IME` is set, returns
/// whether IME suppression should be active.
#[inline]
pub(crate) fn should_suppress_ime(keep_ime: bool) -> bool {
    !keep_ime
}

/// Whether IME suppression is enabled for this process (default `true`,
/// disabled by `LARP_KEEP_IME=1`).
pub fn ime_suppressed() -> bool {
    static SUPPRESSED: OnceLock<bool> = OnceLock::new();
    *SUPPRESSED.get_or_init(|| should_suppress_ime(larp_core::switch::on("LARP_KEEP_IME")))
}

/// Classifies a Win32 window message under the current IME suppression policy.
pub(crate) fn classify_message(suppressed: bool, message: u32) -> ImeAction {
    if !suppressed {
        return ImeAction::PassThrough;
    }
    match message {
        WM_IME_STARTCOMPOSITION
        | WM_IME_ENDCOMPOSITION
        | WM_IME_COMPOSITION
        | WM_IME_SETCONTEXT
        | WM_IME_NOTIFY
        | WM_IME_CONTROL
        | WM_IME_COMPOSITIONFULL
        | WM_IME_SELECT
        | WM_IME_CHAR
        | WM_IME_REQUEST
        | WM_IME_KEYDOWN
        | WM_IME_KEYUP => ImeAction::Swallow,
        WM_SETFOCUS | WM_INPUTLANGCHANGE => ImeAction::DetachAndPassThrough,
        _ => ImeAction::PassThrough,
    }
}

#[cfg(windows)]
type ImmDisableImeFn = unsafe extern "system" fn(u32) -> i32;
#[cfg(windows)]
type ImmDisableTextFrameServiceFn = unsafe extern "system" fn(u32) -> i32;
#[cfg(windows)]
type ImmAssociateContextExFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32) -> i32;
#[cfg(windows)]
type ImmAssociateContextFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> *mut c_void;

#[cfg(windows)]
struct ImmFns {
    disable_ime: Option<ImmDisableImeFn>,
    disable_tsf: Option<ImmDisableTextFrameServiceFn>,
    associate_context_ex: Option<ImmAssociateContextExFn>,
    associate_context: Option<ImmAssociateContextFn>,
}

/// Dynamically resolves `imm32.dll` entry points (`LoadLibraryW` +
/// `GetProcAddress`) so missing exports on stripped/compatibility environments
/// degrade gracefully instead of failing to load.
#[cfg(windows)]
fn imm_fns() -> Option<&'static ImmFns> {
    static FNS: OnceLock<Option<ImmFns>> = OnceLock::new();
    FNS.get_or_init(|| {
        use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        use windows::core::{s, w};
        // SAFETY: `imm32.dll` stays loaded for process lifetime; each resolved
        // symbol signature matches its documented Win32 `imm32.dll` prototype.
        unsafe {
            let module = LoadLibraryW(w!("imm32.dll")).ok()?;
            let disable_ime = GetProcAddress(module, s!("ImmDisableIME"))
                .map(|p| std::mem::transmute::<_, ImmDisableImeFn>(p));
            let disable_tsf = GetProcAddress(module, s!("ImmDisableTextFrameService"))
                .map(|p| std::mem::transmute::<_, ImmDisableTextFrameServiceFn>(p));
            let associate_context_ex = GetProcAddress(module, s!("ImmAssociateContextEx"))
                .map(|p| std::mem::transmute::<_, ImmAssociateContextExFn>(p));
            let associate_context = GetProcAddress(module, s!("ImmAssociateContext"))
                .map(|p| std::mem::transmute::<_, ImmAssociateContextFn>(p));
            Some(ImmFns {
                disable_ime,
                disable_tsf,
                associate_context_ex,
                associate_context,
            })
        }
    })
    .as_ref()
}

/// Disables IMM32 and TSF input methods for every thread in this process.
/// Call once early at process startup, before any top-level window is created.
pub fn disable_process_ime() -> ProcessImeResult {
    if !ime_suppressed() {
        return ProcessImeResult::default();
    }
    #[cfg(windows)]
    {
        let mut result = ProcessImeResult {
            suppressed: true,
            imm32_disabled: false,
            tsf_disabled: false,
        };
        if let Some(fns) = imm_fns() {
            // SAFETY: documented Win32 calls with `idThread = -1` (`u32::MAX`)
            // to disable IMM32 / TSF for all threads in the current process.
            unsafe {
                if let Some(f) = fns.disable_ime {
                    result.imm32_disabled = f(ALL_THREADS) != 0;
                }
                if let Some(f) = fns.disable_tsf {
                    result.tsf_disabled = f(ALL_THREADS) != 0;
                }
            }
        }
        result
    }
    #[cfg(not(windows))]
    {
        ProcessImeResult {
            suppressed: true,
            imm32_disabled: false,
            tsf_disabled: false,
        }
    }
}

/// Detaches any IMM input context from `hwnd` without changing the system
/// keyboard layout. Safe to call repeatedly (on window creation, `WM_SETFOCUS`,
/// and `WM_INPUTLANGCHANGE`).
pub fn detach_window_ime(hwnd: *mut c_void) {
    if hwnd.is_null() || !ime_suppressed() {
        return;
    }
    #[cfg(windows)]
    if let Some(fns) = imm_fns() {
        // SAFETY: `hwnd` is a non-null window handle on its owning thread;
        // passing a null HIMC with flags `0` dissociates any IME context.
        unsafe {
            if let Some(f) = fns.associate_context_ex {
                let _ = f(hwnd, std::ptr::null_mut(), 0);
            } else if let Some(f) = fns.associate_context {
                let _ = f(hwnd, std::ptr::null_mut());
            }
        }
    }
}

/// Handles IME-related messages in a game window procedure.
///
/// Returns `true` when `message` was swallowed and the caller should return `0`
/// immediately without invoking `DefWindowProcW` or the title's procedure.
/// On `WM_SETFOCUS` and `WM_INPUTLANGCHANGE`, re-detaches the window's IMM
/// context and returns `false` so normal focus/input handling continues.
pub fn suppress_ime_message(hwnd: *mut c_void, message: u32) -> bool {
    match classify_message(ime_suppressed(), message) {
        ImeAction::PassThrough => false,
        ImeAction::DetachAndPassThrough => {
            detach_window_ime(hwnd);
            false
        }
        ImeAction::Swallow => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_ime_switch_inverts_suppression() {
        assert!(should_suppress_ime(false));
        assert!(!should_suppress_ime(true));
    }

    #[test]
    fn swallows_all_ime_messages_when_suppressed() {
        let ime_messages = [
            WM_IME_STARTCOMPOSITION,
            WM_IME_ENDCOMPOSITION,
            WM_IME_COMPOSITION,
            WM_IME_SETCONTEXT,
            WM_IME_NOTIFY,
            WM_IME_CONTROL,
            WM_IME_COMPOSITIONFULL,
            WM_IME_SELECT,
            WM_IME_CHAR,
            WM_IME_REQUEST,
            WM_IME_KEYDOWN,
            WM_IME_KEYUP,
        ];
        for msg in ime_messages {
            assert_eq!(
                classify_message(true, msg),
                ImeAction::Swallow,
                "message {msg:#06x} should be swallowed when IME suppression is active"
            );
            assert_eq!(
                classify_message(false, msg),
                ImeAction::PassThrough,
                "message {msg:#06x} should pass through when LARP_KEEP_IME=1"
            );
        }
    }

    #[test]
    fn detaches_without_swallowing_on_focus_and_input_lang_change() {
        for msg in [WM_SETFOCUS, WM_INPUTLANGCHANGE] {
            assert_eq!(
                classify_message(true, msg),
                ImeAction::DetachAndPassThrough,
                "message {msg:#06x} should detach IMM context and pass through"
            );
            assert_eq!(
                classify_message(false, msg),
                ImeAction::PassThrough,
                "message {msg:#06x} should pass through untouched when LARP_KEEP_IME=1"
            );
        }
    }

    #[test]
    fn passes_through_regular_gameplay_and_window_messages() {
        // WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_KILLFOCUS, WM_ACTIVATE, WM_MOUSEMOVE, WM_CLOSE
        let regular_messages = [0x0100, 0x0101, 0x0104, 0x0008, 0x0006, 0x0200, 0x0010];
        for msg in regular_messages {
            assert_eq!(
                classify_message(true, msg),
                ImeAction::PassThrough,
                "regular message {msg:#06x} must never be swallowed"
            );
        }
    }

    #[test]
    fn detach_with_null_hwnd_is_a_safe_noop() {
        detach_window_ime(std::ptr::null_mut());
    }
}
