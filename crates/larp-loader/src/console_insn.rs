//! Instructions of the console's processor that the host's may lack, done in
//! software.
//!
//! The title was compiled for the console's processor (Zen 2) and uses some
//! of its instructions that other processors do not have: `clzero`, `rdpru`,
//! `monitorx` and `mwaitx`, SSE4a's `extrq` and `insertq`, and `rdpid` and
//! `clwb`, which older processors lack. On a host without one, the
//! instruction raises an illegal-instruction exception; [`emulate`], called
//! by the crate's vectored handler on the faulting thread, does its work on
//! the thread's context and steps over it. Everything else is left to the
//! caller (`ud2`, the title's own trap, among it).
//!
//! The handler runs very often: the title zeroes memory with a `clzero` loop
//! all through a frame, one exception per 64-byte line. So that loop is
//! recognised and done whole in one exception, and Windows is asked as little
//! as possible. Whether memory may be written is asked once per region and
//! remembered per thread ([`Regions`]): a `VirtualQuery` walks the pages of
//! the region it answers for and takes milliseconds in the title's large
//! heaps. Whether the page after the faulting instruction's may be read, once
//! per instruction address ([`Answers`]). Nothing on the path of every
//! exception allocates or blocks.
//!
//! The decoding, the bit-field arithmetic and the loop's arithmetic touch no
//! Windows interface; the rest is compiled for Windows only.

use iced_x86::{Code, Decoder, DecoderError, DecoderOptions, OpKind, Register};
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, FlushInstructionCache, M128A};
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOCACHE, PAGE_READONLY, PAGE_READWRITE,
    PAGE_WRITECOMBINE, PAGE_WRITECOPY, VirtualProtect, VirtualQuery,
};
#[cfg(windows)]
use windows_sys::Win32::System::Performance::QueryPerformanceCounter;
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessorNumber};

/// The host's page size: the faulting instruction's page is readable, the
/// next one need not be.
const PAGE: u64 = 0x1000;
/// The line `clzero` zeroes.
const LINE: u64 = 64;
/// The bytes decoded at `Rip`: the zeroing loop's four instructions at their
/// longest (15 bytes each).
const WINDOW: usize = 64;
/// The most bytes one exception zeroes in a loop; the loop resumes with the
/// next exception.
const ZERO_BUDGET: u64 = 1 << 30;
/// The answers a remembered region gives before it is forgotten, so that a
/// region freed or protected meanwhile does not stay writable for long.
const REGION_USES: u32 = 4096;
/// The writable regions each thread remembers, avoiding `VirtualQuery`
/// cache thrashing.
const REGION_SLOTS: usize = 16;
/// Cached decoded instructions per thread, avoiding repeated `iced_x86` decoding at hot RIPs.
#[cfg(windows)]
const DECODED_SLOTS: usize = 16;
/// Maximum byte signature cached per decoded RIP (covers single instructions and zeroing loops).
#[cfg(windows)]
const CACHE_SIG_BYTES: usize = 32;
/// The lengths a `clwb` with a memory operand can have.
const CLWB_LEN: std::ops::RangeInclusive<u64> = 4..=15;
/// The bytes left in the faulting instruction's page from which the caller
/// tells a `clwb` (it reads no further than the page).
const CALLER_READS: u64 = 15;
/// The emulated count from which every power of two is reported.
const REPORT_FROM: u64 = 1 << 16;

/// The arithmetic flags in RFLAGS.
const CF: u32 = 1 << 0;
const PF: u32 = 1 << 2;
const AF: u32 = 1 << 4;
const ZF: u32 = 1 << 6;
const SF: u32 = 1 << 7;
const OF: u32 = 1 << 11;
const ARITHMETIC: u32 = CF | PF | AF | ZF | SF | OF;

/// The instructions handled, by what they do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    /// `clzero`; with an address-size prefix the address is EAX.
    Clzero {
        addr32: bool,
    },
    /// The title's zeroing loop at `Rip`: `clzero` (64-bit address), `add rax,
    /// 40h`, `cmp rax, limit`, `jb` back to the `clzero`. `limit` is a general
    /// register's number.
    ZeroLoop {
        limit: usize,
    },
    Rdpru,
    /// `rdpid`, into the general register of this number.
    Rdpid {
        reg: usize,
    },
    Monitorx,
    Mwaitx,
    /// `clwb`. `plain`: encoded as the caller's own handling knows it (`66`,
    /// a REX prefix or none, `0F AE`).
    Clwb {
        plain: bool,
    },
    /// SSE4a `extrq` on XMM register `dst`.
    Extrq {
        dst: usize,
        field: Field,
    },
    /// SSE4a `insertq` of XMM register `src`'s low bits into `dst`.
    Insertq {
        dst: usize,
        src: usize,
        field: Field,
    },
    /// A short jump where an instruction faulted: another thread put it over
    /// a `clwb` ([`jump_over`]) after this one faulted on it, so the thread
    /// resumes at the same address. Only the jump that function writes
    /// counts: two bytes, to the end of an instruction a `clwb` can be.
    Replaced,
}

/// Where an `extrq` or `insertq` takes its field's length and index from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    /// The two immediates, length first.
    Immediate { len: u8, index: u8 },
    /// The source register: its low quadword for `extrq`, its high one for
    /// `insertq` (see [`field_of`]).
    Register(usize),
}

impl Op {
    /// The name in the log, and the bit that says it was logged once.
    fn kind(self) -> (&'static str, u32) {
        match self {
            Op::Clzero { .. } => ("clzero", 1 << 0),
            Op::ZeroLoop { .. } => ("clzero loop", 1 << 1),
            Op::Rdpru => ("rdpru", 1 << 2),
            Op::Rdpid { .. } => ("rdpid", 1 << 3),
            Op::Monitorx => ("monitorx", 1 << 4),
            Op::Mwaitx => ("mwaitx", 1 << 5),
            Op::Clwb { .. } => ("clwb", 1 << 6),
            Op::Extrq { .. } => ("extrq", 1 << 7),
            Op::Insertq { .. } => ("insertq", 1 << 8),
            Op::Replaced => ("replaced clwb", 1 << 9),
        }
    }
}

/// What the bytes at an address are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Decoded {
    /// None: nothing of this module's.
    op: Option<Op>,
    /// The address after the instruction, or after the loop's `jb`.
    next: u64,
    /// The bytes ended before the answer was certain: the instruction at
    /// the address, or the loop that may follow a `clzero`, runs past them.
    short: bool,
}

/// What the bytes at `ip` are, decoded in 64-bit mode.
fn classify(bytes: &[u8], ip: u64) -> Decoded {
    let mut decoder = Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE);
    let ins = decoder.decode();
    let short = decoder.last_error() == DecoderError::NoMoreBytes;
    let next = ins.next_ip();
    let xmm = |i: u32| xmm_number(ins.op_register(i));
    let op = match ins.code() {
        Code::Clzeroq => match zero_loop(&mut decoder, ip) {
            Tail::Loop { limit, end } => {
                return Decoded {
                    op: Some(Op::ZeroLoop { limit }),
                    next: end,
                    short: false,
                };
            }
            Tail::Not => Some(Op::Clzero { addr32: false }),
            Tail::Short => {
                return Decoded {
                    op: Some(Op::Clzero { addr32: false }),
                    next,
                    short: true,
                };
            }
        },
        Code::Clzerod => Some(Op::Clzero { addr32: true }),
        Code::Rdpru => Some(Op::Rdpru),
        Code::Rdpid_r64 => gpr_number(ins.op0_register()).map(|reg| Op::Rdpid { reg }),
        Code::Monitorxq | Code::Monitorxd => Some(Op::Monitorx),
        Code::Mwaitx => Some(Op::Mwaitx),
        Code::Clwb_m8 if ins.op0_kind() == OpKind::Memory => Some(Op::Clwb {
            plain: matches!(
                bytes,
                [0x66, 0x0f, 0xae, ..] | [0x66, 0x40..=0x4f, 0x0f, 0xae, ..]
            ),
        }),
        Code::Extrq_xmm_imm8_imm8 => xmm(0).map(|dst| Op::Extrq {
            dst,
            field: Field::Immediate {
                len: ins.immediate8(),
                index: ins.immediate8_2nd(),
            },
        }),
        Code::Extrq_xmm_xmm => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Extrq {
                dst,
                field: Field::Register(src),
            }),
            _ => None,
        },
        Code::Insertq_xmm_xmm_imm8_imm8 => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Insertq {
                dst,
                src,
                field: Field::Immediate {
                    len: ins.immediate8(),
                    index: ins.immediate8_2nd(),
                },
            }),
            _ => None,
        },
        Code::Insertq_xmm_xmm => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Insertq {
                dst,
                src,
                field: Field::Register(src),
            }),
            _ => None,
        },
        Code::Jmp_rel8_64
            if ins.len() == 2 && CLWB_LEN.contains(&ins.near_branch_target().wrapping_sub(ip)) =>
        {
            Some(Op::Replaced)
        }
        _ => None,
    };
    Decoded { op, next, short }
}

/// What follows a `clzero`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tail {
    /// The zeroing loop, with its limit register's number and the address
    /// after its `jb`.
    Loop {
        limit: usize,
        end: u64,
    },
    Not,
    /// The bytes end before the loop could be told from other code.
    Short,
}

/// Whether the instructions after the `clzero` at `at` (the decoder is past
/// it) are the rest of the zeroing loop.
fn zero_loop(decoder: &mut Decoder<'_>, at: u64) -> Tail {
    // Each step decodes one instruction and checks it; the bytes running out
    // at any step leave the answer open.
    let mut next = || {
        let ins = decoder.decode();
        (decoder.last_error() != DecoderError::NoMoreBytes).then_some(ins)
    };
    let Some(add) = next() else {
        return Tail::Short;
    };
    let adds = matches!(
        add.code(),
        Code::Add_rm64_imm8 | Code::Add_rm64_imm32 | Code::Add_RAX_imm32
    ) && add.op0_kind() == OpKind::Register
        && add.op0_register() == Register::RAX
        && add.try_immediate(1).is_ok_and(|v| v == LINE);
    if !adds {
        return Tail::Not;
    }
    let Some(cmp) = next() else {
        return Tail::Short;
    };
    let limit = match cmp.code() {
        Code::Cmp_rm64_r64 | Code::Cmp_r64_rm64
            if cmp.op0_kind() == OpKind::Register
                && cmp.op1_kind() == OpKind::Register
                && cmp.op0_register() == Register::RAX
                && cmp.op1_register() != Register::RAX =>
        {
            gpr_number(cmp.op1_register())
        }
        _ => None,
    };
    let Some(limit) = limit else { return Tail::Not };
    let Some(jb) = next() else { return Tail::Short };
    if matches!(jb.code(), Code::Jb_rel8_64 | Code::Jb_rel32_64) && jb.near_branch_target() == at {
        Tail::Loop {
            limit,
            end: jb.next_ip(),
        }
    } else {
        Tail::Not
    }
}

/// A 64-bit general register's number in the encoding (RAX 0 to R15 15).
fn gpr_number(reg: Register) -> Option<usize> {
    reg.is_gpr64().then(|| reg.number())
}

/// An XMM register's number, for the 16 a context holds.
fn xmm_number(reg: Register) -> Option<usize> {
    (reg.is_xmm() && reg.number() < 16).then(|| reg.number())
}

/// The mask of a field of this length (six bits; 0 means 64).
fn field_mask(len: u8) -> u64 {
    match len & 63 {
        0 => u64::MAX,
        n => (1 << n) - 1,
    }
}

/// `extrq`: the field of `value` at `index`, moved down to bit 0 and
/// zero-extended. A field that runs past bit 63 gives the bits up to 63.
fn extrq(value: u64, len: u8, index: u8) -> u64 {
    (value >> (index & 63)) & field_mask(len)
}

/// `insertq`: `dst` with its field at `index` replaced by the low bits of
/// `src`. The bits of a field that would run past bit 63 are dropped.
fn insertq(dst: u64, src: u64, len: u8, index: u8) -> u64 {
    let mask = field_mask(len);
    let at = index & 63;
    (dst & !(mask << at)) | ((src & mask) << at)
}

/// A field's length and index as a register holds them: bits 5:0 and 13:8
/// of the quadword (`extrq`'s source's low one, `insertq`'s source's high
/// one).
fn field_of(control: u64) -> (u8, u8) {
    ((control & 63) as u8, ((control >> 8) & 63) as u8)
}

/// The arithmetic flags of `cmp a, b` (of `a - b`).
fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    let mut flags = 0;
    if a < b {
        flags |= CF;
    }
    if (r as u8).count_ones().is_multiple_of(2) {
        flags |= PF;
    }
    if (a ^ b ^ r) & 0x10 != 0 {
        flags |= AF;
    }
    if r == 0 {
        flags |= ZF;
    }
    if r >> 63 != 0 {
        flags |= SF;
    }
    if ((a ^ b) & (a ^ r)) >> 63 != 0 {
        flags |= OF;
    }
    flags
}

/// A stretch of the zeroing loop's iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Run {
    /// Iterations run, 1 or more.
    iterations: u64,
    /// RAX after them.
    rax: u64,
    /// The arithmetic flags of the last one's `cmp`.
    flags: u32,
    /// That `cmp` found RAX below the limit: the loop goes on.
    more: bool,
}

/// The loop's next iterations from `rax`, `max` (1 or more) at most, as the
/// processor runs them: iteration k zeroes the line of `rax + 64k`, then
/// compares `rax + 64(k + 1)` with `limit`, going on while it is below. The
/// lines zeroed are the `iterations` lines from `rax`'s.
fn zero_loop_run(rax: u64, limit: u64, max: u64) -> Run {
    let start = u128::from(rax);
    let line = u128::from(LINE);
    // The iteration whose `cmp` first finds RAX not below, counted without
    // wrapping. RAX cannot wrap before it (a wrap passes every limit), only
    // at it: then the wrapped value is compared, as the processor does, and
    // the loop may go on from there.
    let until_end = (u128::from(limit).saturating_sub(start))
        .div_ceil(line)
        .max(1);
    let iterations = until_end.min(u128::from(max.max(1)));
    let after = (start + line * iterations) as u64;
    Run {
        iterations: iterations as u64,
        rax: after,
        flags: cmp_flags(after, limit),
        more: after < limit,
    }
}

/// Writable regions Windows named, remembered by a thread.
#[derive(Debug, Clone, Copy)]
struct Regions {
    /// Start, end, answers left (0: the slot is empty).
    slots: [(u64, u64, u32); REGION_SLOTS],
    /// The slot the next region takes.
    next: usize,
}

impl Regions {
    const EMPTY: Regions = Regions {
        slots: [(0, 0, 0); REGION_SLOTS],
        next: 0,
    };

    /// The end of a remembered region that holds `at`; each answer is one of
    /// the region's [`REGION_USES`].
    fn find(&mut self, at: u64) -> Option<u64> {
        let slot = self
            .slots
            .iter_mut()
            .find(|(start, end, uses)| *uses > 0 && *start <= at && at < *end)?;
        slot.2 -= 1;
        Some(slot.1)
    }

    fn remember(&mut self, start: u64, end: u64) {
        let i = self
            .slots
            .iter()
            .position(|s| s.2 == 0)
            .unwrap_or(self.next % self.slots.len());
        if let Some(slot) = self.slots.get_mut(i) {
            *slot = (start, end, REGION_USES);
        }
        self.next = (i + 1) % self.slots.len();
    }
}

/// How many reads of an `Answers` slot before re-checking Windows (larpcity #4362).
const ANSWER_USES: u32 = 4096;

/// Answers Windows gave a thread about the page after an instruction's: the
/// instruction's address, whether that page is readable, and remaining uses.
#[derive(Debug, Clone, Copy)]
struct Answers {
    slots: [Option<(u64, bool, u32)>; 4],
    next: usize,
}

impl Answers {
    const EMPTY: Answers = Answers {
        slots: [None; 4],
        next: 0,
    };

    fn get(&mut self, at: u64) -> Option<bool> {
        for slot in &mut self.slots {
            if let Some((a, readable, uses)) = slot
                && *a == at
                && *uses > 0
            {
                *uses -= 1;
                return Some(*readable);
            }
        }
        None
    }

    fn put(&mut self, at: u64, readable: bool) {
        let i = self.next % self.slots.len();
        if let Some(slot) = self.slots.get_mut(i) {
            *slot = Some((at, readable, ANSWER_USES));
        }
        self.next = (i + 1) % self.slots.len();
    }
}

#[cfg(windows)]
#[derive(Clone, Copy)]
struct CachedDecoded {
    rip: u64,
    sig_len: u8,
    sig: [u8; CACHE_SIG_BYTES],
    decoded: Decoded,
}

#[cfg(windows)]
impl CachedDecoded {
    const EMPTY: Self = Self {
        rip: 0,
        sig_len: 0,
        sig: [0; CACHE_SIG_BYTES],
        decoded: Decoded {
            op: None,
            next: 0,
            short: false,
        },
    };
}

#[cfg(windows)]
struct DecodedCache {
    slots: [CachedDecoded; DECODED_SLOTS],
    next: usize,
}

#[cfg(windows)]
impl DecodedCache {
    const EMPTY: Self = Self {
        slots: [CachedDecoded::EMPTY; DECODED_SLOTS],
        next: 0,
    };

    fn get(&self, rip: u64) -> Option<(usize, &[u8], Decoded)> {
        self.slots
            .iter()
            .find(|slot| slot.sig_len != 0 && slot.rip == rip)
            .map(|slot| {
                let len = slot.sig_len as usize;
                (len, &slot.sig[..len], slot.decoded)
            })
    }

    fn insert(&mut self, rip: u64, sig_bytes: &[u8], decoded: Decoded) {
        if sig_bytes.is_empty() || sig_bytes.len() > CACHE_SIG_BYTES {
            return;
        }
        let idx = self
            .slots
            .iter()
            .position(|slot| slot.sig_len != 0 && slot.rip == rip)
            .or_else(|| self.slots.iter().position(|slot| slot.sig_len == 0))
            .unwrap_or(self.next % DECODED_SLOTS);
        let slot = &mut self.slots[idx];
        slot.rip = rip;
        slot.sig_len = sig_bytes.len() as u8;
        slot.sig[..sig_bytes.len()].copy_from_slice(sig_bytes);
        slot.decoded = decoded;
        self.next = (idx + 1) % DECODED_SLOTS;
    }
}

#[cfg(windows)]
thread_local! {
    static REGIONS: std::cell::RefCell<Regions> = const { std::cell::RefCell::new(Regions::EMPTY) };
    static ANSWERS: std::cell::RefCell<Answers> = const { std::cell::RefCell::new(Answers::EMPTY) };
    /// The last run of resident, writable pages [`resident_writable_end`]
    /// found (start, end, answers left as a region's [`REGION_USES`]).
    /// Kept apart from [`REGIONS`]: a run is at most [`RESIDENT_ASK`] pages,
    /// and a large zeroing loop walks many of them, which would push the
    /// thread's whole regions out.
    static RUN: std::cell::Cell<(u64, u64, u32)> = const { std::cell::Cell::new((0, 0, 0)) };
    static DECODED_CACHE: std::cell::RefCell<DecodedCache> = const { std::cell::RefCell::new(DecodedCache::EMPTY) };
}

/// Exceptions handled (diagnostics).
#[cfg(windows)]
static EMULATED: AtomicU64 = AtomicU64::new(0);
/// Questions to Windows about memory (diagnostics).
#[cfg(windows)]
static QUERIES: AtomicU64 = AtomicU64::new(0);
/// `QueryWorkingSetEx` answers that gave a resident writable run, so no
/// `VirtualQuery` was asked (diagnostics).
#[cfg(windows)]
static RESIDENT_ANSWERS: AtomicU64 = AtomicU64::new(0);
/// `QueryWorkingSetEx` answers that did not, so `writable_end` went on to
/// `VirtualQuery` (diagnostics).
#[cfg(windows)]
static RESIDENT_MISSES: AtomicU64 = AtomicU64::new(0);
/// Bytes the zeroing loops zeroed (diagnostics).
#[cfg(windows)]
static ZEROED: AtomicU64 = AtomicU64::new(0);
/// The kinds of [`Op`] logged once, by [`Op::kind`]'s bits.
#[cfg(windows)]
static LOGGED: AtomicU32 = AtomicU32::new(0);
/// A thread is replacing a `clwb` (see [`jump_over`]).
#[cfg(windows)]
static REPLACING: AtomicBool = AtomicBool::new(false);

/// Does the work of the instruction at `ctx.Rip` if it is one the console's
/// processor has and this one may lack. Returns -1
/// (`EXCEPTION_CONTINUE_EXECUTION`) when it did, `ctx` then holding the
/// state the instruction would have left; 0 when it did not, `ctx`
/// unchanged.
///
/// # Safety
/// `ctx` is the faulting thread's context, from the exception being dispatched.
#[cfg(windows)]
pub(crate) unsafe fn emulate(ctx: &mut CONTEXT) -> i32 {
    let rip = ctx.Rip;
    let mut bytes = [0u8; WINDOW];
    let room = (PAGE - (rip & (PAGE - 1))).min(WINDOW as u64) as usize;
    // SAFETY: `room` bytes from `Rip` stay inside its page, which the
    // processor fetched the instruction from.
    unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, bytes.as_mut_ptr(), room) };
    let mut avail = room;
    let cached = DECODED_CACHE
        .try_with(|cache| {
            let cache = cache.try_borrow().ok()?;
            let (sig_len, sig, decoded) = cache.get(rip)?;
            if sig_len > avail && avail < WINDOW && next_page_readable(rip) {
                // SAFETY: the rest of the window lies in the page after `Rip`'s,
                // which Windows said is readable.
                unsafe {
                    std::ptr::copy_nonoverlapping(rip as *const u8, bytes.as_mut_ptr(), WINDOW);
                }
                avail = WINDOW;
            }
            (sig_len <= avail && &bytes[..sig_len] == sig).then_some(decoded)
        })
        .ok()
        .flatten();
    let decoded = match cached {
        Some(decoded) => decoded,
        None => {
            let mut decoded = classify(bytes.get(..room).unwrap_or(&[]), rip);
            if decoded.short && room < WINDOW && next_page_readable(rip) {
                // SAFETY: the rest of the window lies in the page after `Rip`'s,
                // which Windows said is readable.
                unsafe {
                    std::ptr::copy_nonoverlapping(rip as *const u8, bytes.as_mut_ptr(), WINDOW);
                }
                avail = WINDOW;
                decoded = classify(&bytes, rip);
            }
            if let Some(op) = decoded.op
                && !matches!(op, Op::Clwb { .. } | Op::Replaced)
            {
                let span = decoded.next.saturating_sub(rip) as usize;
                let sig_len = if matches!(op, Op::ZeroLoop { .. }) {
                    span
                } else {
                    span.min(15)
                };
                if (1..=CACHE_SIG_BYTES).contains(&sig_len) && sig_len <= avail {
                    let _ = DECODED_CACHE.try_with(|cache| {
                        if let Ok(mut cache) = cache.try_borrow_mut() {
                            cache.insert(rip, &bytes[..sig_len], decoded);
                        }
                    });
                }
            }
            decoded
        }
    };
    let Some(op) = decoded.op else { return 0 };
    // SAFETY: forwarded from the caller.
    if !unsafe { apply(ctx, op, decoded.next) } {
        return 0;
    }
    let (name, bit) = op.kind();
    if LOGGED.load(Relaxed) & bit == 0 && LOGGED.fetch_or(bit, Relaxed) & bit == 0 {
        tracing::debug!(
            at = format_args!("{rip:#x}"),
            "console instruction: emulating {name}"
        );
    }
    let count = EMULATED.fetch_add(1, Relaxed) + 1;
    if count >= REPORT_FROM && count.is_power_of_two() {
        let (thunk_aligned, thunk_unaligned) = clzero_thunk_stats();
        tracing::debug!(
            emulated = count,
            memory_queries = QUERIES.load(Relaxed),
            resident_answers = RESIDENT_ANSWERS.load(Relaxed),
            resident_misses = RESIDENT_MISSES.load(Relaxed),
            zeroed_mib = ZEROED.load(Relaxed) >> 20,
            thunk_aligned,
            thunk_unaligned,
            "console instructions"
        );
    }
    -1
}

/// Does `op`'s work on `ctx`, `next` the address after it. False when it
/// cannot be done (memory that may not be written), `ctx` then unchanged.
///
/// # Safety
/// As [`emulate`].
#[cfg(windows)]
unsafe fn apply(ctx: &mut CONTEXT, op: Op, next: u64) -> bool {
    match op {
        Op::Clzero { addr32 } => {
            let address = if addr32 {
                ctx.Rax & 0xffff_ffff
            } else {
                ctx.Rax
            };
            let line = address & !(LINE - 1);
            if writable_end(line).is_none() {
                return false;
            }
            // SAFETY: the line lies in a region Windows said is writable
            // (lines are aligned, regions are whole pages).
            unsafe { std::ptr::write_bytes(line as *mut u8, 0, LINE as usize) };
        }
        Op::ZeroLoop { limit } => {
            let Some(limit) = gpr(ctx, limit).map(|r| *r) else {
                return false;
            };
            // SAFETY: forwarded from the caller.
            return unsafe { zero(ctx, limit, next) };
        }
        Op::Rdpru => {
            // MPERF and APERF; any other register reads as zero.
            let value = if ctx.Rcx as u32 <= 1 {
                let mut count = 0i64;
                // SAFETY: writes the counter to a local.
                unsafe { QueryPerformanceCounter(&mut count) };
                count as u64
            } else {
                0
            };
            ctx.Rax = value & 0xffff_ffff;
            ctx.Rdx = value >> 32;
        }
        Op::Rdpid { reg } => {
            // SAFETY: no arguments; reads the thread's processor number.
            let processor = unsafe { GetCurrentProcessorNumber() };
            let Some(r) = gpr(ctx, reg) else { return false };
            *r = u64::from(processor);
        }
        Op::Monitorx => {}
        Op::Mwaitx => std::hint::spin_loop(),
        Op::Clwb { plain } => {
            let len = next.saturating_sub(ctx.Rip) as usize;
            // SAFETY: the instruction's bytes, which the processor fetched.
            let replaced = unsafe { jump_over(ctx.Rip, len) };
            // One that stays faults at every execution, and the title
            // writes whole buffers back with a loop of them: the caller
            // does such a loop in one exception, so it is left to the
            // caller wherever the caller knows it: in its plain encoding,
            // with enough of the page left for the caller to read.
            if !replaced && plain && PAGE - (ctx.Rip & (PAGE - 1)) >= CALLER_READS {
                return false;
            }
        }
        Op::Extrq { dst, field } => {
            // SAFETY: an exception's context carries the XMM registers.
            let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let (len, index) = match field {
                Field::Immediate { len, index } => (len, index),
                Field::Register(src) => match xmm.get(src) {
                    Some(s) => field_of(s.Low),
                    None => return false,
                },
            };
            let Some(d) = xmm.get_mut(dst) else {
                return false;
            };
            *d = M128A {
                Low: extrq(d.Low, len, index),
                High: 0,
            };
        }
        Op::Insertq { dst, src, field } => {
            // SAFETY: as above.
            let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let Some(&s) = xmm.get(src) else { return false };
            let (len, index) = match field {
                Field::Immediate { len, index } => (len, index),
                Field::Register(_) => field_of(s.High as u64),
            };
            let Some(d) = xmm.get_mut(dst) else {
                return false;
            };
            *d = M128A {
                Low: insertq(d.Low, s.Low, len, index),
                High: 0,
            };
        }
        Op::Replaced => return true,
    }
    ctx.Rip = next;
    true
}

/// The zeroing loop at `ctx.Rip`, `end` the address after its `jb`: runs
/// it to its end, region by region, or until a line that may not be written
/// or [`ZERO_BUDGET`]; then `Rip` stays at the `clzero` and the loop goes on
/// from there (with a fault of the processor's own at a line it may not
/// write). False when not even the first line may be written.
///
/// # Safety
/// As [`emulate`].
#[cfg(windows)]
unsafe fn zero(ctx: &mut CONTEXT, limit: u64, end: u64) -> bool {
    let mut rax = ctx.Rax;
    let mut flags = None;
    let mut zeroed = 0u64;
    let mut done = false;
    while zeroed < ZERO_BUDGET {
        let line = rax & !(LINE - 1);
        let Some(region_end) = writable_end(line) else {
            break;
        };
        let fits = region_end.saturating_sub(line) / LINE;
        let run = zero_loop_run(rax, limit, fits.min((ZERO_BUDGET - zeroed) / LINE));
        let bytes = run.iterations * LINE;
        // SAFETY: `run.iterations` lines from `line`'s, which fit in the
        // writable region that holds it.
        unsafe { std::ptr::write_bytes(line as *mut u8, 0, bytes as usize) };
        zeroed += bytes;
        rax = run.rax;
        flags = Some(run.flags);
        if !run.more {
            done = true;
            break;
        }
    }
    let Some(flags) = flags else { return false };
    ZEROED.fetch_add(zeroed, Relaxed);
    ctx.Rax = rax;
    ctx.EFlags = (ctx.EFlags & !ARITHMETIC) | flags;
    if done {
        ctx.Rip = end;
    }
    true
}

/// The general register of this number in `ctx`.
#[cfg(windows)]
fn gpr(ctx: &mut CONTEXT, number: usize) -> Option<&mut u64> {
    Some(match number {
        0 => &mut ctx.Rax,
        1 => &mut ctx.Rcx,
        2 => &mut ctx.Rdx,
        3 => &mut ctx.Rbx,
        4 => &mut ctx.Rsp,
        5 => &mut ctx.Rbp,
        6 => &mut ctx.Rsi,
        7 => &mut ctx.Rdi,
        8 => &mut ctx.R8,
        9 => &mut ctx.R9,
        10 => &mut ctx.R10,
        11 => &mut ctx.R11,
        12 => &mut ctx.R12,
        13 => &mut ctx.R13,
        14 => &mut ctx.R14,
        15 => &mut ctx.R15,
        _ => return None,
    })
}

/// What Windows says of the region that holds `at`.
#[cfg(windows)]
fn query(at: u64) -> Option<MEMORY_BASIC_INFORMATION> {
    QUERIES.fetch_add(1, Relaxed);
    // SAFETY: the structure is plain data, which VirtualQuery fills.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: asks about an address, any address, into a local.
    (unsafe { VirtualQuery(at as *const _, &mut info, size) } != 0).then_some(info)
}

/// The end of the writable region that holds `at`, or None if `at` may not
/// be written. Writable includes committed copy-on-write views. Ignore
/// caching modifiers but never a guard page. Asks Windows only when the
/// thread remembers no such region.
#[cfg(windows)]
fn writable_end(at: u64) -> Option<u64> {
    let remembered = REGIONS.try_with(|r| r.try_borrow_mut().ok()?.find(at));
    if let Ok(Some(end)) = remembered {
        return Some(end);
    }
    let in_run = RUN.try_with(|r| {
        let (start, end, uses) = r.get();
        let inside = uses > 0 && start <= at && at < end;
        if inside {
            r.set((start, end, uses - 1));
        }
        inside.then_some(end)
    });
    if let Ok(Some(end)) = in_run {
        return Some(end);
    }
    if let Some(end) = resident_writable_end(at) {
        let _ = RUN.try_with(|r| r.set((at & !(PAGE - 1), end, REGION_USES)));
        return Some(end);
    }
    let info = query(at)?;
    let protect = info.Protect & !(PAGE_NOCACHE | PAGE_WRITECOMBINE);
    if info.State != MEM_COMMIT
        || !matches!(protect, PAGE_READWRITE | PAGE_EXECUTE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_WRITECOPY)
    {
        return None;
    }
    let start = info.BaseAddress as u64;
    let end = start.saturating_add(info.RegionSize as u64);
    let _ = REGIONS.try_with(|r| {
        if let Ok(mut regions) = r.try_borrow_mut() {
            regions.remember(start, end);
        }
    });
    Some(end)
}

/// Pages [`resident_writable_end`] asks about at once.
#[cfg(windows)]
const RESIDENT_ASK: usize = 64;

/// Matches Win32 `PSAPI_WORKING_SET_EX_INFORMATION` layout so `larp-loader`
/// does not require an extra `Win32_System_ProcessStatus` feature in `Cargo.toml`.
#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct WorkingSetExInfo {
    virtual_address: *mut core::ffi::c_void,
    virtual_attributes_flags: usize,
}

#[cfg(all(windows, target_arch = "x86"))]
#[link(name = "kernel32.dll", kind = "raw-dylib", modifiers = "+verbatim", import_name_type = "undecorated")]
unsafe extern "system" {
    fn K32QueryWorkingSetEx(
        hprocess: windows_sys::Win32::Foundation::HANDLE,
        pv: *mut core::ffi::c_void,
        cb: u32,
    ) -> i32;
}

#[cfg(all(windows, not(target_arch = "x86")))]
#[link(name = "kernel32.dll", kind = "raw-dylib", modifiers = "+verbatim")]
unsafe extern "system" {
    fn K32QueryWorkingSetEx(
        hprocess: windows_sys::Win32::Foundation::HANDLE,
        pv: *mut core::ffi::c_void,
        cb: u32,
    ) -> i32;
}

/// The end of the run of resident, writable pages from `at`'s on (at most
/// [`RESIDENT_ASK`] of them), asking the kernel about each page alone
/// (`QueryWorkingSetEx`, no walk), or None when `at`'s page is not one:
/// the caller then asks [`query`]. A `VirtualQuery` walks from `at` to the
/// end of its region, which in the title's 0.3-2 GB blocks took 1-18 ms a
/// question (measured in game, i7-10700K), on the submitting thread, at
/// every region a thread's [`Regions`] had forgotten; these answers take
/// microseconds. A page with `PAGE_GUARD`, or not in the working set, is not
/// taken here.
#[cfg(windows)]
fn resident_writable_end(at: u64) -> Option<u64> {
    let first = at & !(PAGE - 1);
    // SAFETY: plain data.
    let mut info: [WorkingSetExInfo; RESIDENT_ASK] = unsafe { std::mem::zeroed() };
    for (i, entry) in info.iter_mut().enumerate() {
        entry.virtual_address = first.wrapping_add(i as u64 * PAGE) as *mut _;
    }
    // SAFETY: `RESIDENT_ASK` entries of the size given; our own process.
    let asked = unsafe {
        K32QueryWorkingSetEx(
            GetCurrentProcess(),
            info.as_mut_ptr().cast(),
            std::mem::size_of_val(&info) as u32,
        )
    } != 0;
    let run = if asked {
        info.iter()
            .take_while(|entry| resident_writable(entry.virtual_attributes_flags as u64))
            .count() as u64
    } else {
        0
    };
    let counter = if run > 0 { &RESIDENT_ANSWERS } else { &RESIDENT_MISSES };
    counter.fetch_add(1, Relaxed);
    (run > 0).then(|| first.saturating_add(run * PAGE))
}

/// Whether a `QueryWorkingSetEx` answer is a page in the working set
/// (bit 0) whose protection (bits 4-14) is read-write or
/// execute-read-write, a caching modifier aside (as [`writable_end`] takes).
fn resident_writable(flags: u64) -> bool {
    const RW: u32 = 0x04;
    const ERW: u32 = 0x40;
    const NOCACHE_WRITECOMBINE: u32 = 0x200 | 0x400;
    let protect = ((flags >> 4) & 0x7ff) as u32 & !NOCACHE_WRITECOMBINE;
    flags & 1 != 0 && (protect == RW || protect == ERW)
}

/// Whether the page after the one holding `rip` is readable, asked once per
/// address and thread.
#[cfg(windows)]
fn next_page_readable(rip: u64) -> bool {
    let remembered = ANSWERS.try_with(|a| a.try_borrow_mut().ok()?.get(rip));
    if let Ok(Some(readable)) = remembered {
        return readable;
    }
    let page = (rip & !(PAGE - 1)).wrapping_add(PAGE);
    let readable = query(page).is_some_and(|info| {
        let readable = [
            PAGE_READONLY,
            PAGE_READWRITE,
            PAGE_WRITECOPY,
            PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_WRITECOPY,
        ];
        info.State == MEM_COMMIT
            && info.Protect & PAGE_GUARD == 0
            && readable.contains(&(info.Protect & 0xff))
    });
    let _ = ANSWERS.try_with(|a| {
        if let Ok(mut answers) = a.try_borrow_mut() {
            answers.put(rip, readable);
        }
    });
    readable
}

/// Puts a short jump to the next instruction over the first two bytes of
/// the `len`-byte instruction at `at`, so that a `clwb` there does not fault
/// again. Another thread may be running the same code, so the two bytes
/// change in one atomic store, which it sees whole or not at all (one that
/// faulted before it finds the jump and resumes: [`Op::Replaced`]); that
/// needs them inside one aligned 8-byte word, as they are at seven addresses
/// of eight. One thread replaces at a time, so that each gives the page back
/// the protection it found. False where any of this cannot be had: the
/// instruction is as it was.
///
/// # Safety
/// `len` bytes at `at` are code of the process.
#[cfg(windows)]
unsafe fn jump_over(at: u64, len: usize) -> bool {
    let word = at & !7;
    let shift = 8 * (at - word);
    // `EB rel8`: the displacement counts from the jump's end.
    let Some(Ok(displacement)) = len.checked_sub(2).map(i8::try_from) else {
        return false;
    };
    if shift > 48 {
        return false;
    }
    if REPLACING.swap(true, std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let jump = (0xeb | u64::from(displacement as u8) << 8) << shift;
    let mask = 0xffff << shift;
    let mut old = 0;
    // SAFETY: an aligned word of code, made writable while it changes and
    // given its protection back; the store is atomic, so a thread running
    // the code sees the old instruction or the jump.
    let replaced = unsafe {
        let writable = VirtualProtect(word as *const _, 8, PAGE_EXECUTE_READWRITE, &mut old) != 0;
        if writable {
            let cell = AtomicU64::from_ptr(word as *mut u64);
            let _ = cell.fetch_update(Relaxed, Relaxed, |v| Some((v & !mask) | jump));
            VirtualProtect(word as *const _, 8, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, 2);
        }
        writable
    };
    REPLACING.store(false, std::sync::atomic::Ordering::Release);
    replaced
}

#[cfg(windows)]
const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
#[cfg(windows)]
const ZERO_THUNK_SIZE: usize = 128;
#[cfg(windows)]
const THUNK_STATS_PAGE_OFFSET: usize = 4096;
#[cfg(windows)]
const THUNK_ALIGNED_HITS_OFFSET: usize = 0;
#[cfg(windows)]
const THUNK_UNALIGNED_FALLBACKS_OFFSET: usize = 64;

#[cfg(windows)]
static THUNK_STATS_PAGES: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Returns `(aligned_hits, unaligned_fallbacks)` recorded across all patched
/// `clzero` zeroing thunks when diagnostic counters are enabled, or `(0, 0)`.
#[cfg(windows)]
pub fn clzero_thunk_stats() -> (u64, u64) {
    let pages = THUNK_STATS_PAGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut aligned = 0u64;
    let mut unaligned = 0u64;
    for &page in pages.iter() {
        unsafe {
            aligned = aligned.saturating_add(
                AtomicU64::from_ptr((page + THUNK_ALIGNED_HITS_OFFSET) as *mut u64).load(Relaxed),
            );
            unaligned = unaligned.saturating_add(
                AtomicU64::from_ptr((page + THUNK_UNALIGNED_FALLBACKS_OFFSET) as *mut u64)
                    .load(Relaxed),
            );
        }
    }
    (aligned, unaligned)
}

/// Whether the host processor natively implements AMD's `CLZERO` instruction
/// (CPUID leaf `0x8000_0008`, EBX bit 0).
#[cfg(windows)]
fn host_has_clzero() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
        if max_ext < 0x8000_0008 {
            return false;
        }
        let ext = std::arch::x86_64::__cpuid(0x8000_0008);
        ext.ebx & 1 != 0
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether load-time `clzero` loop patching is enabled (`LARP_PATCH_CLZERO`,
/// on by default when the host CPU lacks `CLZERO`).
#[cfg(windows)]
fn clzero_patch_enabled() -> bool {
    std::env::var_os("LARP_PATCH_CLZERO")
        .and_then(|v| v.into_string().ok())
        .is_none_or(|v| {
            let v = v.trim();
            v != "0" && !v.eq_ignore_ascii_case("off")
        })
}

#[cfg(windows)]
fn clzero_stats_env_enabled() -> bool {
    std::env::var_os("LARP_CLZERO_STATS")
        .and_then(|v| v.into_string().ok())
        .is_some_and(|v| {
            let v = v.trim();
            v == "1"
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes")
        })
}

#[cfg(windows)]
fn clzero_stats_enabled() -> bool {
    cfg!(feature = "diagnostics") || clzero_stats_env_enabled()
}

#[cfg(windows)]
fn maybe_start_clzero_stats_reporter() {
    if !clzero_stats_env_enabled() {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("clzero-stats".into())
            .spawn(|| {
                let mut last = (0u64, 0u64, 0u64);
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(10));
                    let (aligned, unaligned) = clzero_thunk_stats();
                    let emulated = EMULATED.load(Relaxed);
                    if (aligned, unaligned, emulated) == last {
                        continue;
                    }
                    last = (aligned, unaligned, emulated);
                    let total = aligned.saturating_add(unaligned);
                    let aligned_pct = if total > 0 {
                        (aligned as f64) * 100.0 / (total as f64)
                    } else {
                        0.0
                    };
                    tracing::info!(
                        aligned_hits = aligned,
                        unaligned_fallbacks = unaligned,
                        aligned_pct = format_args!("{aligned_pct:.4}%"),
                        veh_emulated = emulated,
                        veh_queries = QUERIES.load(Relaxed),
                        "clzero thunk stats"
                    );
                }
            });
    });
}

#[cfg(windows)]
fn fill_nops(mut buf: &mut [u8]) {
    const NOPS: [&[u8]; 9] = [
        &[0x90],
        &[0x66, 0x90],
        &[0x0F, 0x1F, 0x00],
        &[0x0F, 0x1F, 0x40, 0x00],
        &[0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
        &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    ];
    while !buf.is_empty() {
        let n = buf.len().min(NOPS.len());
        buf[..n].copy_from_slice(NOPS[n - 1]);
        buf = &mut buf[n..];
    }
}

#[cfg(windows)]
fn emit_lock_inc_rip(code: &mut Vec<u8>, thunk_offset: usize, counter_off: usize) {
    let next_rip = thunk_offset + code.len() + 8;
    let disp = i32::try_from(counter_off as i64 - next_rip as i64)
        .expect("clzero thunk counter within rip-rel32 reach");
    code.extend_from_slice(&[0xF0, 0x48, 0xFF, 0x05]);
    code.extend_from_slice(&disp.to_le_bytes());
}

/// Builds a leaf native x86-64 zeroing thunk for `Op::ZeroLoop { limit }`
/// (`larpcity/larp#4648`).
#[cfg(windows)]
fn build_zero_loop_thunk(
    limit: u8,
    thunk_offset: usize,
    stats_page_offset: Option<usize>,
) -> Vec<u8> {
    debug_assert!(limit != 0 && limit != 4 && limit < 16);
    let cmp_rex = 0x48u8 | ((limit >> 3) << 2);
    let cmp_modrm = 0xC0u8 | ((limit & 7) << 3);

    let mut code = Vec::with_capacity(112);
    // test al, 0x3f; jnz .unaligned
    code.extend_from_slice(&[0xA8, 0x3F, 0x75, 0x00]);
    let jnz_disp_at = code.len() - 1;

    if let Some(stats_off) = stats_page_offset {
        emit_lock_inc_rip(&mut code, thunk_offset, stats_off + THUNK_ALIGNED_HITS_OFFSET);
    }

    let aligned_start = code.len();
    code.extend_from_slice(&[0x48, 0xC7, 0x00, 0, 0, 0, 0]);
    for off in [8u8, 16, 24, 32, 40, 48, 56] {
        code.extend_from_slice(&[0x48, 0xC7, 0x40, off, 0, 0, 0, 0]);
    }
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x40]);
    code.extend_from_slice(&[cmp_rex, 0x39, cmp_modrm]);
    let aligned_rel = (aligned_start as isize) - ((code.len() as isize) + 2);
    code.extend_from_slice(&[0x72, aligned_rel as i8 as u8]);
    code.push(0xC3);

    let unaligned_entry = code.len();
    let jnz_rel = (unaligned_entry as isize) - ((jnz_disp_at as isize) + 1);
    code[jnz_disp_at] = jnz_rel as i8 as u8;
    if let Some(stats_off) = stats_page_offset {
        emit_lock_inc_rip(
            &mut code,
            thunk_offset,
            stats_off + THUNK_UNALIGNED_FALLBACKS_OFFSET,
        );
    }
    let unaligned_loop_start = code.len();
    code.extend_from_slice(&[0x0F, 0x01, 0xFC]);
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x40]);
    code.extend_from_slice(&[cmp_rex, 0x39, cmp_modrm]);
    let unaligned_rel = (unaligned_loop_start as isize) - ((code.len() as isize) + 2);
    code.extend_from_slice(&[0x72, unaligned_rel as i8 as u8]);
    code.push(0xC3);

    debug_assert!(code.len() <= ZERO_THUNK_SIZE);
    code
}

#[cfg(windows)]
fn emit_zero_thunks(block: *mut u8, with_stats: bool) -> anyhow::Result<usize> {
    let stats_off = with_stats.then_some(THUNK_STATS_PAGE_OFFSET);
    unsafe {
        std::ptr::write_bytes(block, 0xCC, 4096);
        if with_stats {
            std::ptr::write_bytes(block.add(THUNK_STATS_PAGE_OFFSET), 0, 4096);
        }
    }
    for reg in 1..16u8 {
        if reg == 4 {
            continue;
        }
        let thunk_offset = usize::from(reg) * ZERO_THUNK_SIZE;
        let code = build_zero_loop_thunk(reg, thunk_offset, stats_off);
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), block.add(thunk_offset), code.len());
        }
    }
    let mut old = 0;
    if unsafe { VirtualProtect(block as _, 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
        anyhow::bail!(
            "VirtualProtect(clzero thunks) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    unsafe { FlushInstructionCache(GetCurrentProcess(), block as _, 4096) };
    Ok(block as usize)
}

#[cfg(windows)]
fn find_zero_loops(code: &[u8], at: usize) -> Vec<(usize, usize, u8)> {
    let mut sites = Vec::new();
    let mut i = 0;
    while i + 12 <= code.len() {
        if code[i] == 0x0F && code[i + 1] == 0x01 && code[i + 2] == 0xFC {
            if i > 0 && code[i - 1] == 0x67 {
                i += 3;
                continue;
            }
            let end = (i + WINDOW).min(code.len());
            let ip = (at + i) as u64;
            let decoded = classify(&code[i..end], ip);
            if let Some(Op::ZeroLoop { limit }) = decoded.op {
                let len = (decoded.next - ip) as usize;
                if limit != 0 && limit != 4 && limit < 16 && len >= 5 && i + len <= code.len() {
                    sites.push((i, len, limit as u8));
                    i += len;
                    continue;
                }
            }
        }
        i += 1;
    }
    sites
}

#[cfg(windows)]
fn patch_zero_loop_sites(
    code: &mut [u8],
    at: usize,
    thunks: usize,
    sites: &[(usize, usize, u8)],
) -> anyhow::Result<usize> {
    for &(off, len, limit) in sites {
        let target = thunks + usize::from(limit) * ZERO_THUNK_SIZE;
        let rel = target as i64 - (at + off + 5) as i64;
        let Ok(rel) = i32::try_from(rel) else {
            anyhow::bail!("clzero thunk out of rel32 reach");
        };
        code[off] = 0xE8;
        code[off + 1..off + 5].copy_from_slice(&rel.to_le_bytes());
        fill_nops(&mut code[off + 5..off + len]);
    }
    Ok(sites.len())
}

/// On hosts without native `CLZERO`, rewrites every `clzero` zeroing loop in
/// executable sections of the freshly mapped image into a `call` to a native
/// register-preserving zeroing thunk, eliminating `#UD` VEH traps.
///
/// # Safety
/// `base` is the mapped image described by `info`, and no title code is
/// running in it yet.
#[cfg(windows)]
pub(crate) unsafe fn patch_clzero_loops(
    base: usize,
    info: &larp_pe::ImageInfo,
) -> anyhow::Result<usize> {
    if host_has_clzero() {
        return Ok(0);
    }
    maybe_start_clzero_stats_reporter();
    if !clzero_patch_enabled() {
        return Ok(0);
    }
    let mut section_sites: Vec<(usize, usize, Vec<(usize, usize, u8)>)> = Vec::new();
    for section in info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
    {
        let start = base + section.rva as usize;
        let len = section.virtual_size as usize;
        if len < 12 {
            continue;
        }
        let code = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
        let sites = find_zero_loops(code, start);
        if !sites.is_empty() {
            section_sites.push((start, len, sites));
        }
    }
    if section_sites.is_empty() {
        return Ok(0);
    }
    let with_stats = clzero_stats_enabled();
    let block_len = if with_stats { 8192 } else { 4096 };
    let block = crate::tls::near_block(base, info.size_of_image as usize, block_len)?;
    let thunks = emit_zero_thunks(block, with_stats)?;
    if with_stats {
        THUNK_STATS_PAGES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(thunks + THUNK_STATS_PAGE_OFFSET);
    }
    let mut patched = 0;
    for (start, len, sites) in section_sites {
        let mut old = 0;
        if unsafe { VirtualProtect(start as _, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            anyhow::bail!(
                "VirtualProtect(clzero code) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        let code = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, len) };
        let res = patch_zero_loop_sites(code, start, thunks, &sites);
        unsafe {
            VirtualProtect(start as _, len, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), start as _, len);
        }
        patched += res?;
    }
    tracing::info!(
        patched,
        stats = with_stats,
        "clzero: patched zeroing loops into native thunks"
    );
    Ok(patched)
}

#[cfg(all(test, windows))]
mod clzero_patch_tests {
    use super::*;

    #[test]
    fn clzero_writes_private_copy_without_zeroing_the_shared_view() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_COPY, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };

        // SAFETY: one anonymous page, with a shared view and a private copy.
        // Initialize the backing before the first access to the private view.
        let (shared, copy) = unsafe {
            let handle = CreateFileMappingW(
                INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, 4096, std::ptr::null(),
            );
            assert!(!handle.is_null());
            let shared = MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, 4096);
            assert!(!shared.Value.is_null());
            shared.Value.cast::<u8>().write_bytes(0xa5, 128);
            let copy = MapViewOfFile(handle, FILE_MAP_COPY, 0, 0, 4096);
            CloseHandle(handle);
            assert!(!copy.Value.is_null());
            (shared, copy)
        };
        #[repr(align(64))]
        struct CodeBytes([u8; 64]);
        let mut code = CodeBytes([0xcc; 64]);
        code.0[..3].copy_from_slice(&[0x0f, 0x01, 0xfc]);
        // SAFETY: the context is plain data. Both views and the entire
        // instruction window remain live until after the emulated write.
        let (result, private, original) = unsafe {
            let mut ctx: CONTEXT = std::mem::zeroed();
            ctx.Rip = code.0.as_ptr() as u64;
            ctx.Rax = copy.Value as u64 + 17;
            let result = emulate(&mut ctx);
            let private = copy.Value.cast::<[u8; 128]>().read();
            let original = shared.Value.cast::<[u8; 128]>().read();
            UnmapViewOfFile(copy);
            UnmapViewOfFile(shared);
            (result, private, original)
        };
        assert_eq!(result, -1);
        assert_eq!(private[..64], [0; 64]);
        assert_eq!(private[64..], [0xa5; 64]);
        assert_eq!(original, [0xa5; 128]);
    }

    #[test]
    fn zero_loop_thunks_decode_cleanly_for_all_limit_regs() {
        for with_stats in [false, true] {
            let stats_off = with_stats.then_some(THUNK_STATS_PAGE_OFFSET);
            for reg in 1..16u8 {
                if reg == 4 {
                    continue;
                }
                let thunk_offset = usize::from(reg) * ZERO_THUNK_SIZE;
                let bytes = build_zero_loop_thunk(reg, thunk_offset, stats_off);
                assert!(bytes.len() <= ZERO_THUNK_SIZE);
                if with_stats {
                    let base_ip = 0x10_0000u64;
                    let mut dec = Decoder::with_ip(
                        64,
                        &bytes,
                        base_ip + thunk_offset as u64,
                        DecoderOptions::NONE,
                    );
                    let mut inc_targets = Vec::new();
                    while dec.can_decode() {
                        let ins = dec.decode();
                        assert_ne!(dec.last_error(), DecoderError::InvalidInstruction);
                        if ins.code() == Code::Inc_rm64 && ins.has_lock_prefix() {
                            inc_targets.push(ins.ip_rel_memory_address() - base_ip);
                        }
                    }
                    assert_eq!(
                        inc_targets,
                        vec![
                            (THUNK_STATS_PAGE_OFFSET + THUNK_ALIGNED_HITS_OFFSET) as u64,
                            (THUNK_STATS_PAGE_OFFSET + THUNK_UNALIGNED_FALLBACKS_OFFSET) as u64,
                        ],
                        "reg={reg} stats counter targets"
                    );
                }
                let clzero_pos = bytes
                    .windows(3)
                    .position(|w| w == [0x0F, 0x01, 0xFC])
                    .expect("cold unaligned clzero loop present");
                let d = classify(&bytes[clzero_pos..], 0x1000 + clzero_pos as u64);
                assert_eq!(d.op, Some(Op::ZeroLoop { limit: usize::from(reg) }));
            }
        }
    }

    #[test]
    fn find_and_patch_zero_loops_rewrites_matching_site_and_skips_clzerod() {
        let loop_bytes: [u8; 12] = [
            0x0F, 0x01, 0xFC,
            0x48, 0x83, 0xC0, 0x40,
            0x48, 0x39, 0xD0,
            0x72, 0xF4,
        ];
        let mut buf = vec![0x90u8; 64];
        buf[4] = 0x67;
        buf[5..17].copy_from_slice(&loop_bytes);
        buf[24..36].copy_from_slice(&loop_bytes);

        let at = 0x0000_7FF6_8000_0000usize;
        let thunks = 0x0000_7FF6_8010_0000usize;
        let sites = find_zero_loops(&buf, at);
        assert_eq!(sites, vec![(24, 12, 2)]);

        let count = patch_zero_loop_sites(&mut buf, at, thunks, &sites).unwrap();
        assert_eq!(count, 1);
        assert_eq!(buf[24], 0xE8);
        let expected_rel = (thunks + 2 * ZERO_THUNK_SIZE) as i64 - (at + 24 + 5) as i64;
        assert_eq!(&buf[25..29], &i32::try_from(expected_rel).unwrap().to_le_bytes());
        assert_eq!(&buf[29..36], &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(&buf[5..17], &loop_bytes);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn native_zero_thunk_executes_and_zeroes_aligned_range_preserving_regs() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree,
        };
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        } as *mut u8;
        assert!(!page.is_null());
        let base = emit_zero_thunks(page, false).unwrap();
        #[repr(C, align(64))]
        struct AlignedBuf([u8; 64 * 7]);
        let mut buf = AlignedBuf([0xA5; 64 * 7]);
        let start = buf.0.as_mut_ptr().wrapping_add(64) as u64;
        let limit = buf.0.as_mut_ptr().wrapping_add(64 * 6) as u64;
        let thunk_addr = base + 2 * ZERO_THUNK_SIZE;
        let end_rax: u64;
        let out_rdx: u64;
        let out_r8: u64;
        let zf_set: u8;
        unsafe {
            std::arch::asm!(
                "call {thunk}",
                "sete cl",
                thunk = in(reg) thunk_addr,
                inout("rax") start => end_rax,
                inout("rdx") limit => out_rdx,
                inout("r8") 0x1234_5678_9ABC_DEF0u64 => out_r8,
                out("cl") zf_set,
            );
        }
        assert_eq!(end_rax, limit);
        assert_eq!(out_rdx, limit);
        assert_eq!(out_r8, 0x1234_5678_9ABC_DEF0);
        assert_eq!(zf_set, 1, "final cmp rax, rdx should set ZF when equal");
        assert!(buf.0[..64].iter().all(|&b| b == 0xA5));
        assert!(buf.0[64..64 * 6].iter().all(|&b| b == 0));
        assert!(buf.0[64 * 6..].iter().all(|&b| b == 0xA5));
        unsafe { VirtualFree(page as _, 0, MEM_RELEASE) };
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn forced_unaligned_thunk_clzero_emulates_through_emulate_on_any_cpu() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree,
        };
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        } as *mut u8;
        assert!(!page.is_null());
        let base = emit_zero_thunks(page, false).unwrap();

        #[repr(C, align(64))]
        struct AlignedBuf([u8; 64 * 6]);
        let mut buf = AlignedBuf([0x5A; 64 * 6]);

        for &reg in &[2u8, 9, 12, 15] {
            let thunk_start = base + usize::from(reg) * ZERO_THUNK_SIZE;
            let thunk_bytes = unsafe {
                std::slice::from_raw_parts(thunk_start as *const u8, ZERO_THUNK_SIZE)
            };
            let clzero_off = thunk_bytes
                .windows(3)
                .position(|w| w == [0x0F, 0x01, 0xFC])
                .expect("cold clzero present in thunk");
            let clzero_rip = (thunk_start + clzero_off) as u64;

            for &(off, align_limit) in &[(1usize, false), (7, true), (63, false)] {
                buf.0.fill(0x5A);
                let start_u = buf.0.as_mut_ptr().wrapping_add(64 + off) as u64;
                let limit_u = if align_limit {
                    buf.0.as_mut_ptr().wrapping_add(64 * 3) as u64
                } else {
                    buf.0.as_mut_ptr().wrapping_add(64 * 3 + off) as u64
                };
                let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
                ctx.Rip = clzero_rip;
                ctx.Rax = start_u;
                *gpr(&mut ctx, usize::from(reg)).expect("valid limit reg") = limit_u;

                let emulated_before = EMULATED.load(Relaxed);
                let status = unsafe { emulate(&mut ctx) };
                assert_eq!(status, -1);
                assert!(EMULATED.load(Relaxed) > emulated_before);
                assert_eq!(unsafe { *(ctx.Rip as *const u8) }, 0xC3);
                let expected_rax = buf.0.as_mut_ptr().wrapping_add(64 * 3 + off) as u64;
                assert_eq!(ctx.Rax, expected_rax);
                assert_eq!(ctx.EFlags & CF, 0);
                assert_eq!(ctx.EFlags & ZF != 0, !align_limit);
                assert!(buf.0[..64].iter().all(|&b| b == 0x5A));
                assert!(buf.0[64..64 * 3].iter().all(|&b| b == 0));
                assert!(buf.0[64 * 3..].iter().all(|&b| b == 0x5A));
            }
        }
        unsafe { VirtualFree(page as _, 0, MEM_RELEASE) };
    }
}

#[cfg(all(test, windows))]
mod decode_cache_tests {
    use super::*;

    #[test]
    fn decoded_cache_matches_signature_and_rejects_modified_bytes() {
        let mut cache = DecodedCache::EMPTY;
        let code = [0x0f, 0x01, 0xfc]; // clzero
        let decoded = classify(&code, 0x1000);
        assert_eq!(decoded.op, Some(Op::Clzero { addr32: false }));
        cache.insert(0x1000, &code, decoded);

        let (len, sig, hit) = cache.get(0x1000).expect("cached entry");
        assert_eq!(len, 3);
        assert_eq!(sig, &code);
        assert_eq!(hit, decoded);

        let patched = [0xeb, 0x01, 0xfc];
        assert_ne!(sig, &patched[..len]);
        assert!(cache.get(0x2000).is_none());
    }

    #[test]
    fn decoded_cache_updates_existing_rip_and_evicts_round_robin() {
        let mut cache = DecodedCache::EMPTY;
        let code = [0x0f, 0x01, 0xfc];
        let loop_code = [
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xd0, 0x72, 0xf4,
        ];

        for i in 0..DECODED_SLOTS as u64 {
            let rip = 0x1000 + i * 0x20;
            let decoded = classify(&code, rip);
            cache.insert(rip, &code, decoded);
        }
        for i in 0..DECODED_SLOTS as u64 {
            assert!(cache.get(0x1000 + i * 0x20).is_some());
        }

        // Updating an existing RIP replaces in place without evicting another slot.
        let updated_rip = 0x1000 + 3 * 0x20;
        let loop_decoded = classify(&loop_code, updated_rip);
        assert_eq!(loop_decoded.op, Some(Op::ZeroLoop { limit: 2 }));
        cache.insert(updated_rip, &loop_code, loop_decoded);
        let (len, sig, hit) = cache.get(updated_rip).expect("updated entry");
        assert_eq!(len, loop_code.len());
        assert_eq!(sig, &loop_code);
        assert_eq!(hit, loop_decoded);
        assert!(cache.get(0x1000).is_some());

        // Inserting a new RIP past capacity wraps round-robin (`next` moved to slot 4).
        let extra_rip = 0x9000;
        cache.insert(extra_rip, &code, classify(&code, extra_rip));
        assert!(cache.get(extra_rip).is_some());
        assert!(cache.get(0x1000 + 4 * 0x20).is_none());

        // Empty or oversized signatures are ignored cleanly.
        cache.insert(0xA000, &[], classify(&code, 0xA000));
        cache.insert(0xB000, &[0x90; CACHE_SIG_BYTES + 1], classify(&code, 0xB000));
        assert!(cache.get(0xA000).is_none());
        assert!(cache.get(0xB000).is_none());
    }
}

#[cfg(test)]
mod regions_tests {
    use super::*;

    #[test]
    fn regions_cache_holds_16_slots_expires_and_evicts_round_robin() {
        let mut regions = Regions::EMPTY;
        for i in 0..REGION_SLOTS as u64 {
            let start = (i + 1) * 0x1_0000;
            regions.remember(start, start + 0x1000);
        }
        assert_eq!(REGION_SLOTS, 16);
        for i in 0..REGION_SLOTS as u64 {
            let start = (i + 1) * 0x1_0000;
            assert_eq!(regions.find(start + 0x40), Some(start + 0x1000));
        }

        // Inserting a 17th region evicts slot 0 round-robin while keeping slots 1..16.
        let r17 = 0x20_0000;
        regions.remember(r17, r17 + 0x2000);
        assert_eq!(regions.find(0x1_0000 + 0x40), None);
        assert_eq!(regions.find(r17 + 0x80), Some(r17 + 0x2000));
        assert_eq!(regions.find(0x2_0000 + 0x40), Some(0x2_0000 + 0x1000));

        // Exhausting a slot's remaining uses expires it and frees it for reuse
        // (one use was already spent in the loop above).
        let target_start = 0x3_0000;
        for _ in 0..REGION_USES - 1 {
            assert_eq!(regions.find(target_start), Some(target_start + 0x1000));
        }
        assert_eq!(regions.find(target_start), None);

        let r18 = 0x30_0000;
        regions.remember(r18, r18 + 0x4000);
        assert_eq!(regions.find(r18), Some(r18 + 0x4000));
        // Slot 1 (`0x2_0000`) was NOT evicted because expired slot 2 was reused first.
        assert_eq!(regions.find(0x2_0000), Some(0x2_0000 + 0x1000));
    }
}

#[cfg(test)]
mod resident_tests {
    use super::*;

    /// 16 pages reserved, the first 8 committed read-write and touched: a
    /// resident run that ends at `base + 8 pages` whatever other test threads
    /// do to the heap.
    #[cfg(windows)]
    struct Fixed(u64);

    #[cfg(windows)]
    impl Fixed {
        fn new() -> Self {
            use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
            // SAFETY: fresh reservation of our own, released in `drop`.
            let base = unsafe {
                let size = 16 * PAGE as usize;
                let base = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_NOACCESS);
                assert!(!base.is_null());
                let committed = VirtualAlloc(base, 8 * PAGE as usize, MEM_COMMIT, PAGE_READWRITE);
                assert!(!committed.is_null());
                std::ptr::write_bytes(base.cast::<u8>(), 1, 8 * PAGE as usize);
                base as u64
            };
            Fixed(base)
        }

        fn end(&self) -> u64 {
            self.0 + 8 * PAGE
        }
    }

    #[cfg(windows)]
    impl Drop for Fixed {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: made by `new`, released once.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn resident_writable_reads_valid_and_protection() {
        let page = |valid: u64, protect: u64| valid | protect << 4;
        assert!(resident_writable(page(1, 0x04)));
        assert!(resident_writable(page(1, 0x40)));
        assert!(
            resident_writable(page(1, 0x04 | 0x400)),
            "write-combined read-write"
        );
        assert!(!resident_writable(page(0, 0x04)), "not in the working set");
        assert!(
            !resident_writable(page(1, 0x02)),
            "read-only (a guarded block)"
        );
        assert!(!resident_writable(page(1, 0x04 | 0x100)), "a guard page");
        assert!(!resident_writable(page(1, 0x08)), "copy-on-write");
        // Share count, shared and node bits around the protection change nothing.
        assert!(resident_writable(
            page(1, 0x04) | 0b1110 | 1 << 15 | 0x3f << 16
        ));
    }

    #[cfg(windows)]
    #[test]
    fn resident_writable_end_takes_touched_heap_pages_only() {
        let fixed = Fixed::new();
        let at = fixed.0 + 100;
        let end = resident_writable_end(at);
        assert_eq!(end, Some(fixed.end()), "the 8 touched pages, not the reserved rest");
        assert!(resident_writable_end(0x10).is_none(), "the null page");
        let code = resident_writable_end as *const () as usize as u64;
        assert!(
            resident_writable_end(code).is_none(),
            "code is not writable"
        );
    }

    /// A resident run answers from the thread's one run entry, not from a
    /// region slot: walking many runs leaves the remembered regions alone.
    #[cfg(windows)]
    #[test]
    fn a_resident_run_takes_no_region_slot() {
        let fixed = Fixed::new();
        let (at, end) = (fixed.0, fixed.end());
        REGIONS.with(|r| *r.borrow_mut() = Regions::EMPTY);
        RUN.with(|r| r.set((0, 0, 0)));
        assert_eq!(writable_end(at), Some(end), "the 8 touched pages");
        let (start, run_end, uses) = RUN.with(|r| r.get());
        assert_eq!((start, run_end, uses), (at, end, REGION_USES));
        assert!(
            REGIONS.with(|r| r.borrow().slots.iter().all(|s| s.2 == 0)),
            "no region slot taken"
        );
        // Asked again inside the run, the answer is the run's own, one use spent.
        assert_eq!(writable_end(at + 64), Some(end));
        assert_eq!(RUN.with(|r| r.get().2), REGION_USES - 1);
        // Spent, it is asked again rather than trusted.
        RUN.with(|r| r.set((start, end, 0)));
        assert_eq!(writable_end(at), Some(end));
        assert_eq!(RUN.with(|r| r.get().2), REGION_USES, "a fresh answer");
    }
}
