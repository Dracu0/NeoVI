//! Ported from Darner (darner-loader `callhook.rs`, v2026.12.04.01).
//!
//! Small hooks in the title's code: a `call rel32` redirected to a thunk
//! (call-site redirect), or a function entry turned into a jump to one
//! (entry hook). Same mechanism as the static TLS redirect (`crate::tls`):
//! generated code on a page within `rel32` reach of the image, the title's
//! bytes rewritten while no title code runs, after checking them.
//!
//! The thunk saves every volatile register, the flags and xmm0-5, calls a
//! routine of ours with a pointer to the saved general registers
//! ([`Regs`]), restores everything, runs the bytes it replaced (an entry
//! hook's prologue; nothing for a call site) and jumps on to the original
//! code: the title sees the same registers, flags and stack as without it.
//! The routine runs on a 16-byte aligned stack with its shadow space, also
//! when the hooked place is inside a function body (the thunk aligns it).
//!
//! A routine may replace [`Regs::ret`] (the return address of the call
//! being made) with an [`after_stub`]: the function then returns there,
//! the stub calls a second routine with the function's `rax` and a slot to
//! put the real return address in, and returns there with `rax` and xmm0
//! as the function left them.

use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, bail};
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_RELEASE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualFree, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The general registers as the thunk saved them, lowest address first;
/// `ret` is the return address on the stack (writable: see the module).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Regs {
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
    pub flags: u64,
    pub ret: u64,
}

/// Called before the hooked code, with the saved registers.
pub type Before = unsafe extern "C" fn(*mut Regs);
/// Called when a function whose return an [`after_stub`] took returns:
/// its `rax`, and the slot to write the real return address into.
pub type After = unsafe extern "C" fn(u64, *mut u64);

/// Whether `code` (5 bytes at address `site`) is `call target`.
pub fn is_call_to(code: &[u8], site: usize, target: usize) -> bool {
    code.len() >= 5
        && code[0] == 0xE8
        && (site as i64 + 5 + i64::from(i32::from_le_bytes([code[1], code[2], code[3], code[4]]))) as usize == target
}

/// The thunk: saves, calls `before`, restores, runs `replaced`, jumps to
/// `resume`. Position independent.
///
/// Stack alignment ported from GimzzyLarp 48e884ba13 (GPL-3.0-or-later).
fn before_thunk(before: usize, replaced: &[u8], resume: usize) -> Vec<u8> {
    // pushfq; push rax, rcx, rdx, r8, r9, r10, r11: `Regs` at rsp.
    let mut c = vec![0x9C, 0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53];
    c.extend([0x48, 0x89, 0xE1]); // mov rcx, rsp: the saved registers
    // Align the stack regardless of entry alignment (8 mod 16 at a function
    // entry, or arbitrary inside a body). `rbx` is callee-saved and holds the
    // unaligned `rsp`; flags clobbered by `and` were saved above by `pushfq`.
    c.extend([0x53]); // push rbx
    c.extend([0x48, 0x89, 0xE3]); // mov rbx, rsp
    c.extend([0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    c.extend([0x48, 0x81, 0xEC, 0x80, 0, 0, 0]); // sub rsp, 0x80 (xmm0-5 and shadow space; rsp stays 0 mod 16 at call)
    for x in 0..6u8 {
        c.extend([0xF3, 0x0F, 0x7F, 0x44 | x << 3, 0x24, 0x20 + 0x10 * x]); // movdqu [rsp+..], xmmN
    }
    c.extend([0x48, 0xB8]);
    c.extend((before as u64).to_le_bytes()); // mov rax, before
    c.extend([0xFF, 0xD0]); // call rax
    for x in 0..6u8 {
        c.extend([0xF3, 0x0F, 0x6F, 0x44 | x << 3, 0x24, 0x20 + 0x10 * x]); // movdqu xmmN, [rsp+..]
    }
    c.extend([0x48, 0x89, 0xDC]); // mov rsp, rbx
    c.extend([0x5B]); // pop rbx
    c.extend([0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58, 0x9D]);
    c.extend(replaced);
    c.extend([0xFF, 0x25, 0, 0, 0, 0]); // jmp [rip]
    c.extend((resume as u64).to_le_bytes());
    c
}

/// The stub a function returns to when a [`Before`] routine took its
/// return ([`after_stub`]).
fn after_code(after: usize) -> Vec<u8> {
    let mut c = vec![0x48, 0x83, 0xEC, 0x08, 0x50, 0x48, 0x83, 0xEC, 0x30]; // sub rsp,8; push rax; sub rsp,0x30
    c.extend([0xF3, 0x0F, 0x7F, 0x44, 0x24, 0x20]); // movdqu [rsp+0x20], xmm0
    c.extend([0x48, 0x89, 0xC1, 0x48, 0x8D, 0x54, 0x24, 0x38]); // mov rcx, rax; lea rdx, [rsp+0x38]
    c.extend([0x48, 0xB8]);
    c.extend((after as u64).to_le_bytes());
    c.extend([0xFF, 0xD0]); // call rax
    c.extend([0xF3, 0x0F, 0x6F, 0x44, 0x24, 0x20]); // movdqu xmm0, [rsp+0x20]
    c.extend([0x48, 0x83, 0xC4, 0x30, 0x58, 0xC3]); // add rsp,0x30; pop rax; ret
    c
}

const SLAB_PAGE: usize = 0x1000;
const STUB_ALIGN: usize = 16;
/// Matches `detour.rs`: `tls::near` picks within ±1 GiB, leaving margin inside ±2 GiB `rel32` reach.
const SLAB_REACH: usize = 0x6000_0000;

struct Slab {
    page: usize,
    used: usize,
}

static SLABS: std::sync::Mutex<Vec<Slab>> = std::sync::Mutex::new(Vec::new());

/// Sub-allocates `code` (16-byte aligned) from a shared slab page within
/// `rel32` reach of `near_to`. Fresh slabs transition RW -> RX; already-live
/// slabs transition RX -> RWX -> RX only while copying into unused tail space.
pub(crate) fn place_near(near_to: usize, code: &[u8]) -> Result<usize> {
    if code.is_empty() || code.len() > SLAB_PAGE {
        bail!("hook thunk too large");
    }
    let slot = code.len().next_multiple_of(STUB_ALIGN);
    let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
    let fits = |s: &Slab| {
        s.page.abs_diff(near_to) <= SLAB_REACH
            && s.used.checked_add(slot).is_some_and(|end| end <= SLAB_PAGE)
    };
    let (index, fresh) = match slabs.iter().position(fits) {
        Some(index) => (index, slabs[index].used == 0),
        None => {
            let page = crate::tls::near(near_to, 0)? as usize;
            slabs.push(Slab { page, used: 0 });
            (slabs.len() - 1, true)
        }
    };
    let page = slabs[index].page;
    let used = slabs[index].used;
    let at = page + used;
    let mut old = 0u32;
    // SAFETY: `page` is our slab allocation of `SLAB_PAGE` bytes; `at..at + slot`
    // is unused tail space disjoint from all previously published stubs.
    unsafe {
        if !fresh && VirtualProtect(page as *const _, SLAB_PAGE, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            bail!("VirtualProtect(hook slab) failed: {}", std::io::Error::last_os_error());
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        if code.len() < slot {
            std::ptr::write_bytes((at + code.len()) as *mut u8, 0xCC, slot - code.len());
        }
        if VirtualProtect(page as *const _, SLAB_PAGE, PAGE_EXECUTE_READ, &mut old) == 0 {
            let err = std::io::Error::last_os_error();
            if fresh {
                // No live stubs point into this page yet; drop and release it.
                slabs.swap_remove(index);
                VirtualFree(page as *mut _, 0, MEM_RELEASE);
            } else {
                // Live stubs already execute from `page[..used]`, so it cannot be freed.
                // Scrub the unpublished slot and retire the slab rather than reusing it.
                std::ptr::write_bytes(at as *mut u8, 0xCC, slot);
                slabs[index].used = SLAB_PAGE;
            }
            bail!("VirtualProtect(hook thunk) failed: {err}");
        }
        FlushInstructionCache(GetCurrentProcess(), at as *const _, slot);
    }
    slabs[index].used = used + slot;
    Ok(at)
}

/// Our code on a shared executable slab near `near_to`.
fn place(near_to: usize, code: &[u8]) -> Result<usize> {
    place_near(near_to, code)
}

/// Writes `bytes` over the code at `at`.
///
/// # Safety
/// `at..at + bytes.len()` is mapped code no thread is running.
unsafe fn write_code(at: usize, bytes: &[u8]) -> Result<()> {
    let mut old = 0;
    // SAFETY: the caller's range.
    if unsafe { VirtualProtect(at as _, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        bail!("VirtualProtect(code) failed: {}", std::io::Error::last_os_error());
    }
    // SAFETY: writable now; see the caller's promise.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        let restore_err = (VirtualProtect(at as _, bytes.len(), old, &mut old) == 0)
            .then(std::io::Error::last_os_error);
        FlushInstructionCache(GetCurrentProcess(), at as _, bytes.len());
        if let Some(err) = restore_err {
            bail!("VirtualProtect(code restore) failed: {err}");
        }
    }
    Ok(())
}

fn rel32(from_end: usize, to: usize) -> Result<[u8; 4]> {
    let rel = to as i64 - from_end as i64;
    match i32::try_from(rel) {
        Ok(r) => Ok(r.to_le_bytes()),
        Err(_) => bail!("hook thunk out of rel32 reach"),
    }
}

/// Redirects the `call target` at `site` to a thunk that runs `before`,
/// then `target`. Refuses (and changes nothing) unless the 5 bytes there
/// are that call.
///
/// # Safety
/// `site` is mapped title code that no thread runs yet.
pub unsafe fn redirect_call(site: usize, target: usize, before: Before) -> Result<()> {
    // SAFETY: the caller's mapped code.
    let found = unsafe { std::slice::from_raw_parts(site as *const u8, 5) };
    if !is_call_to(found, site, target) {
        bail!("bytes at {site:#x} are {found:02x?}, not a call to {target:#x}");
    }
    let thunk = place(site, &before_thunk(before as usize, &[], target))?;
    let mut call = vec![0xE8];
    call.extend(rel32(site + 5, thunk)?);
    // SAFETY: the caller's promise.
    unsafe { write_code(site, &call) }
}

/// Turns the function entry at `entry`, whose first bytes must be
/// `prologue` (whole instructions, position independent, at least 5
/// bytes), into a jump to a thunk that runs `before`, then the prologue,
/// then the function from `entry + prologue.len()`. Refuses (and changes
/// nothing) if the bytes differ.
///
/// # Safety
/// `entry` is mapped title code that no thread runs yet, and no code jumps
/// into the middle of the prologue.
pub unsafe fn hook_entry(entry: usize, prologue: &[u8], before: Before) -> Result<()> {
    if prologue.len() < 5 {
        bail!("a prologue of {} bytes has no room for a jump", prologue.len());
    }
    // SAFETY: the caller's mapped code.
    let found = unsafe { std::slice::from_raw_parts(entry as *const u8, prologue.len()) };
    if found != prologue {
        bail!("bytes at {entry:#x} are {found:02x?}, expected {prologue:02x?}");
    }
    let thunk = place(entry, &before_thunk(before as usize, prologue, entry + prologue.len()))?;
    let mut jump = vec![0xE9];
    jump.extend(rel32(entry + 5, thunk)?);
    jump.resize(prologue.len(), 0x90);
    // SAFETY: the caller's promise.
    unsafe { write_code(entry, &jump) }
}

/// Writes `new` over the code at `at` if the bytes there are `expected`
/// (refuses, changing nothing, otherwise; the error names what is there).
/// `[base, base + size)` is the title image: the bytes are read, compared
/// and written only where they lie inside it, and `new` must be exactly as
/// long as the bytes checked, so nothing is written that was not compared
/// first. Our own thunk pages are not part of the image; they are written
/// when they are made ([`place`], `crate::tls`), not here.
///
/// Bounds and length checks ported from Darner ec8010af5d (GPL-3.0-or-later).
///
/// # Safety
/// `at` is mapped title code that no thread runs yet.
pub unsafe fn patch_bytes(
    base: usize,
    size: usize,
    at: usize,
    expected: &[u8],
    new: &[u8],
) -> Result<()> {
    if new.len() != expected.len() {
        bail!(
            "a patch of {} bytes over the {} checked at {at:#x} would write what it did not check",
            new.len(),
            expected.len()
        );
    }
    if at
        .checked_sub(base)
        .and_then(|offset| offset.checked_add(new.len()))
        .is_none_or(|end| end > size)
    {
        bail!(
            "a patch of {} bytes at {at:#x} is not inside the image at {base:#x} ({size} bytes)",
            new.len()
        );
    }
    // SAFETY: the caller's mapped code, inside the image (checked above).
    let found = unsafe { std::slice::from_raw_parts(at as *const u8, expected.len()) };
    if found != expected {
        bail!("bytes at {at:#x} are {found:02x?}, expected {expected:02x?}");
    }
    // SAFETY: the caller's promise; the same bytes as those just compared.
    unsafe { write_code(at, new) }
}

/// The address of a stub that calls `after` (see the module); one per
/// routine, made once.
pub fn after_stub(after: After) -> Result<usize> {
    static MADE: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
    static NEAR: AtomicUsize = AtomicUsize::new(0);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, stub)) = made.iter().find(|m| m.0 == after as usize) {
        return Ok(stub);
    }
    // Anywhere does: the stub is reached by a return, not a rel32.
    let near_to = match NEAR.load(Ordering::Relaxed) {
        0 => after as usize,
        n => n,
    };
    let stub = place(near_to, &after_code(after as usize))?;
    NEAR.store(stub, Ordering::Relaxed);
    made.push((after as usize, stub));
    Ok(stub)
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    /// `rsp mod 16` at the routine's entry, as the routine's first instruction saw it.
    static SEEN: AtomicU64 = AtomicU64::new(99);
    static RCX_SEEN: AtomicU64 = AtomicU64::new(0);

    unsafe extern "C" fn routine(regs: *mut Regs) {
        RCX_SEEN.store(regs as u64, Ordering::Relaxed);
    }

    /// Runs the thunk from a caller whose `rsp` at the hooked place is `extra`
    /// bytes below a function entry's (`8` for entry alignment, `0` for
    /// mid-body alignment), recording `rsp mod 16` at the routine's entry.
    fn run(extra: u8) -> u64 {
        // Probe: `rsp mod 16` into SEEN, then tail jump to `routine`.
        let mut probe = vec![0x48, 0x89, 0xE0, 0x83, 0xE0, 0x0F]; // mov rax, rsp; and eax, 15
        probe.extend([0x48, 0xBA]); // mov rdx, &SEEN
        probe.extend((&SEEN as *const AtomicU64 as u64).to_le_bytes());
        probe.extend([0x48, 0x89, 0x02]); // mov [rdx], rax
        probe.extend([0x48, 0xB8]); // mov rax, routine
        probe.extend((routine as *const () as usize as u64).to_le_bytes());
        probe.extend([0xFF, 0xE0]); // jmp rax (tail call: preserves entry rsp)
        let probe_at = place(&SEEN as *const AtomicU64 as usize, &probe).expect("probe");
        let ret_at = place(&SEEN as *const AtomicU64 as usize, &[0xC3]).expect("ret");
        let thunk_at =
            place(&SEEN as *const AtomicU64 as usize, &before_thunk(probe_at, &[], ret_at))
                .expect("thunk");
        let mut caller = vec![0x48, 0x83, 0xEC, extra]; // sub rsp, extra
        caller.extend([0x48, 0xB8]);
        caller.extend((thunk_at as u64).to_le_bytes()); // mov rax, thunk
        caller.extend([0xFF, 0xD0]); // call rax
        caller.extend([0x48, 0x83, 0xC4, extra, 0xC3]); // add rsp, extra; ret
        let caller_at = place(&SEEN as *const AtomicU64 as usize, &caller).expect("caller");
        // SAFETY: generated code following the Windows x64 ABI.
        let f: extern "C" fn() = unsafe { std::mem::transmute::<usize, extern "C" fn()>(caller_at) };
        SEEN.store(99, Ordering::Relaxed);
        f();
        SEEN.load(Ordering::Relaxed)
    }

    #[test]
    fn routine_entry_is_abi_aligned_at_an_entry_and_inside_a_body() {
        // Caller starts at 8 mod 16: with `sub rsp, 8`, `call` hands the thunk
        // 8 mod 16 (function entry); with `sub rsp, 0`, 0 mod 16 (mid-body).
        assert_eq!(run(8), 8, "function entry");
        assert_eq!(run(0), 8, "inside a function body");
        assert_ne!(RCX_SEEN.load(Ordering::Relaxed), 0);
    }

    /// The image window bounds the patch: a range that starts before it or
    /// leaves it is refused, and nothing is written.
    #[test]
    fn a_patch_that_leaves_the_image_is_refused() {
        let mut mem = [0xccu8; 64];
        let image = mem.as_mut_ptr().wrapping_add(16);
        let size = 32;
        let expected = [0x48, 0x8b, 0x05, 0x11, 0x22, 0x33];
        let new = [0x90; 6];
        // SAFETY: buffer owned by this test; no thread executes it.
        unsafe {
            let before = image.wrapping_sub(expected.len());
            std::ptr::copy_nonoverlapping(expected.as_ptr(), before, expected.len());
            assert!(patch_bytes(image as usize, size, before as usize, &expected, &new).is_err());
            assert_eq!(
                std::slice::from_raw_parts(before, expected.len()),
                &expected[..]
            );
            let edge = image.wrapping_add(size - 2);
            std::ptr::copy_nonoverlapping(expected.as_ptr(), edge, expected.len());
            assert!(patch_bytes(image as usize, size, edge as usize, &expected, &new).is_err());
            assert_eq!(
                std::slice::from_raw_parts(edge, expected.len()),
                &expected[..]
            );
            std::ptr::copy_nonoverlapping(expected.as_ptr(), image, expected.len());
            assert!(patch_bytes(image as usize, size, image as usize, &expected, &new).is_ok());
            assert_eq!(std::slice::from_raw_parts(image, new.len()), &new[..]);
        }
    }

    /// A patch is written only over the bytes it compared: mismatched lengths
    /// are refused without modifying memory.
    #[test]
    fn a_patch_of_another_length_is_refused() {
        let mut mem = [0xccu8; 16];
        let image = mem.as_mut_ptr();
        let expected = [0x48, 0x8b, 0x05, 0x11, 0x22];
        // SAFETY: buffer owned by this test; no thread executes it.
        unsafe {
            std::ptr::copy_nonoverlapping(expected.as_ptr(), image, expected.len());
            assert!(patch_bytes(image as usize, 16, image as usize, &expected, &[0x90; 7]).is_err());
            assert_eq!(
                std::slice::from_raw_parts(image, expected.len()),
                &expected[..]
            );
            assert!(patch_bytes(image as usize, 16, image as usize, &expected, &[0x90; 3]).is_err());
            assert_eq!(
                std::slice::from_raw_parts(image, expected.len()),
                &expected[..]
            );
        }
    }
}
