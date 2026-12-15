//! Views of a texture in another format. The
//! title packs light as R9G9B9E5 into R32_UINT textures with compute
//! shaders and reads them through shader views it places at the textures'
//! addresses in R9G9B9E5. Such a texture's host copy is made castable to
//! the other format (`crate::resource` `host_texture`), and the placed view
//! is made a view of it (`crate::resource::cast_at`,
//! `crate::descriptor::host::placed_texture`): the view names the texture
//! the shaders write, whose state the title's own barriers set. Without
//! the host's answer the view has a texture of its own, copied into from
//! the written one (`crate::texture::alias`).

#[cfg(feature = "diagnostics")]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Device10;

/// The pairs (format written, format read through a placed view) enabled by
/// default: the title states one (R32_UINT written, R9G9B9E5 read).
/// A pair is promoted here only when a copy's first line ("read from that
/// texture by a copy on the host") or the diagnostics alias-pair histogram
/// names it, because extra castable formats can inhibit driver DCC/color
/// compression and increase `GetResourceAllocationInfo3` alignment.
const CASTS: [(u32, u32); 1] = [(42, 67)];

/// Opt-in additional relaxed format casting pairs (`LARP_EXTRA_FORMAT_CASTS=1`).
/// Every pair obeys D3D12 `FormatListCasting` (`ID3D12Device10` with
/// `D3D12_OPTIONS12.RelaxedFormatCastingSupported`): both formats are
/// uncompressed, non-planar, non-typeless, non-depth, non-sRGB, and share the
/// exact same element bit width. Kept opt-in until benchmarked so default runs
/// keep zero DCC/compression or driver-rejection risk across NVIDIA/AMD/Intel/Wine.
const EXTRA_CASTS: [(u32, u32); 28] = [
    // 32 bpp: R32_UINT written by compute -> packed/typed 32-bit SRV reads.
    (42, 24), // R10G10B10A2_UNORM
    (42, 25), // R10G10B10A2_UINT
    (42, 26), // R11G11B10_FLOAT
    (42, 28), // R8G8B8A8_UNORM
    (42, 30), // R8G8B8A8_UINT
    (42, 31), // R8G8B8A8_SNORM
    (42, 32), // R8G8B8A8_SINT
    (42, 34), // R16G16_FLOAT
    (42, 35), // R16G16_UNORM
    (42, 36), // R16G16_UINT
    (42, 37), // R16G16_SNORM
    (42, 38), // R16G16_SINT
    (42, 41), // R32_FLOAT
    (42, 43), // R32_SINT
    (42, 87), // B8G8R8A8_UNORM
    // 32 bpp: reverse raw uint reads of typed UAV/RT writes.
    (24, 42),
    (26, 42),
    (28, 42),
    (34, 42),
    (41, 42),
    (87, 42),
    // 64 bpp: R32G32_UINT -> 16-bitx4 packed reads.
    (17, 10), // R16G16B16A16_FLOAT
    (17, 11), // R16G16B16A16_UNORM
    (17, 12), // R16G16B16A16_UINT
    // 128 bpp: R32G32B32A32_UINT -> R32G32B32A32_FLOAT.
    (3, 2),
    // 16 bpp: R16_UINT -> R16_FLOAT / R8G8_*.
    (57, 54),
    (57, 49),
    (57, 50),
];

fn parse_extra_casts(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

fn extra_casts_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_extra_casts(std::env::var("LARP_EXTRA_FORMAT_CASTS").ok().as_deref());
        if on {
            tracing::info!("format views: extended relaxed format casting enabled (LARP_EXTRA_FORMAT_CASTS)");
        }
        on
    })
}

/// Whether `(written, read)` is part of the default baseline cast table.
pub(crate) fn is_baseline_cast(written: u32, read: u32) -> bool {
    CASTS.contains(&(written, read))
}

/// The host device to make castable textures with: if the host has
/// `ID3D12Device10` and reports relaxed format casting. Asked once
/// (`Host::format_casting`), and said.
pub(crate) fn casting() -> Option<&'static ID3D12Device10> {
    static SAID: std::sync::Once = std::sync::Once::new();
    let host = crate::host::host()?;
    let (device, relaxed, device10) = host.format_casting();
    SAID.call_once(|| {
        tracing::info!(
            relaxed_format_casting = relaxed,
            device10,
            "format views: a texture shaders write in a format the pair table casts is made castable to the format it \
             is read in, and the views placed at its memory in that format are views of it (without the host's \
             answer: copied into a texture of their own)"
        );
    });
    device
}

/// Whether the pair table casts textures written as `written` to `read`.
pub(crate) fn pair(written: u32, read: u32) -> bool {
    CASTS.contains(&(written, read)) || (extra_casts_enabled() && EXTRA_CASTS.contains(&(written, read)))
}

/// The formats outside its family a host texture of `format` (the host's),
/// with resource `flags` and `samples`, is made castable to: those the pair
/// table pairs with its format, for a texture shaders write (unordered
/// access) that is no depth texture and has one sample; and the title's own
/// castable list `title` (`crate::resource::create_committed3`), in the
/// host's formats.
pub(crate) fn casts_for(format: u32, flags: u32, samples: u32, title: &[u32]) -> Vec<u32> {
    casts_for_with(format, flags, samples, title, extra_casts_enabled())
}

fn casts_for_with(format: u32, flags: u32, samples: u32, title: &[u32], extra: bool) -> Vec<u32> {
    const DEPTH: u32 = 0x2;
    const UNORDERED: u32 = 0x4;
    let mut casts: Vec<u32> = if flags & UNORDERED != 0 && flags & DEPTH == 0 && samples <= 1 {
        let mut list: Vec<u32> = CASTS.iter().filter(|c| c.0 == format).map(|c| c.1).collect();
        if extra {
            for &(_, read) in EXTRA_CASTS.iter().filter(|c| c.0 == format) {
                if read != format && !list.contains(&read) {
                    list.push(read);
                }
            }
        }
        list
    } else {
        Vec::new()
    };
    for f in title.iter().map(|&f| crate::resource::pc_format(f)) {
        if f != 0 && f != format && !casts.contains(&f) {
            casts.push(f);
        }
    }
    casts
}

/// Counts: since the start unless said.
#[derive(Clone, Copy)]
pub(crate) enum N {
    /// Host textures made castable.
    Made,
    /// Of them alive, their bytes, and those alive with a cast view made.
    Alive,
    AliveBytes,
    AliveViewed,
    /// Host textures that would have been castable, made as before: the
    /// host has no answer; its creation failed.
    NoCap,
    Failed,
    /// Slots of cast views made: views of the written texture.
    Views,
    /// Slots of views of a pair at a texture the host writes left to the
    /// copy: shapes the rule does not take, the texture's host copy not
    /// castable.
    LeftShape,
    LeftNotCastable,
    /// Per frame: the copies `crate::texture::alias` recorded.
    Copies,
    /// Per frame: commands that write a texture and read it through a cast
    /// view.
    #[cfg(feature = "diagnostics")]
    Both,
    /// Views refused as of another family (`crate::descriptor::host` `fits`).
    OtherFamily,
    /// Same-family views given the texture's own format, past the first
    /// 16 pairs.
    #[cfg(feature = "diagnostics")]
    SameFamilyOther,
    /// The title's committed resources (device 0x3f8) with a castable list.
    TitleLists,
}
const COUNTS: usize = 14;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

pub(crate) fn add(n: N, by: u64) {
    COUNT[n as usize].fetch_add(by, Relaxed);
}

pub(crate) fn sub(n: N, by: u64) {
    COUNT[n as usize].fetch_sub(by, Relaxed);
}

/// The programs of [`N::Both`] commands, the first 16, with their counts.
#[cfg(feature = "diagnostics")]
static BOTH: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

/// Same-family views given the texture's own format, by (texture format,
/// view format), the first 16 pairs, with their counts.
#[cfg(feature = "diagnostics")]
static SAME: Mutex<Vec<((u32, u32), u64)>> = Mutex::new(Vec::new());

/// Observed `texture::alias` format pairs (written, read), the first 16 pairs.
#[cfg(feature = "diagnostics")]
static ALIAS_PAIRS: Mutex<Vec<((u32, u32), u64)>> = Mutex::new(Vec::new());

/// Records an alias-copy plan created for `(written, read)`.
#[cfg(feature = "diagnostics")]
pub(crate) fn alias_pair(written: u32, read: u32) {
    let mut pairs = ALIAS_PAIRS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = pairs.iter_mut().find(|e| e.0 == (written, read)) {
        e.1 += 1;
    } else if pairs.len() < 16 {
        pairs.push(((written, read), 1));
    }
}

/// A command (program `name`) writes a texture and reads it through a cast
/// view ([`N::Both`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn both_ways(name: &str) {
    add(N::Both, 1);
    let mut both = BOTH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = both.iter_mut().find(|e| e.0 == name) {
        e.1 += 1;
    } else if both.len() < 16 {
        both.push((name.to_owned(), 1));
    }
}

/// A view of a texture of format `own` in `view`, another format of its
/// family, was given the texture's format (`fits`).
#[cfg(feature = "diagnostics")]
pub(crate) fn same_family(own: u32, view: u32) {
    let mut same = SAME.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = same.iter_mut().find(|e| e.0 == (own, view)) {
        e.1 += 1;
    } else if same.len() < 16 {
        same.push(((own, view), 1));
    } else {
        add(N::SameFamilyOther, 1);
    }
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let per_frame = |n: N| COUNT[n as usize].swap(0, Relaxed) as f64 / frames.max(1.0);
    let (copies, both) = (per_frame(N::Copies), per_frame(N::Both));
    let programs: Vec<String> = BOTH
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(name, n)| format!("{name} ({n})"))
        .collect();
    let same: Vec<String> = SAME
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|((own, view), n)| format!("{own}->{view} ({n})"))
        .collect();
    let alias: Vec<String> = ALIAS_PAIRS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|((w, r), n)| format!("{w}->{r} ({n})"))
        .collect();
    let at = |n: N| c[n as usize];
    tracing::debug!(
        "  format views: castable host textures made {}, alive {} ({:.1} MB), alive with a cast view {}; made \
         not castable: no host answer {}, creation failed {}; cast views made {}; left to the copy: shape {}, not \
         castable {}; per frame: alias copies {:.1} (plans by pair: {}), commands writing a texture and reading its cast view \
         {:.1} (since the start, by program: {}); views of another family refused {}; same-family views given the \
         texture's format, by pair (texture->view): {}, other pairs {}; title castable lists {}",
        at(N::Made),
        at(N::Alive),
        at(N::AliveBytes) as f64 / 1e6,
        at(N::AliveViewed),
        at(N::NoCap),
        at(N::Failed),
        at(N::Views),
        at(N::LeftShape),
        at(N::LeftNotCastable),
        copies,
        if alias.is_empty() { "none".into() } else { alias.join(", ") },
        both,
        if programs.is_empty() { "none".into() } else { programs.join(", ") },
        at(N::OtherFamily),
        if same.is_empty() { "none".into() } else { same.join(", ") },
        at(N::SameFamilyOther),
        at(N::TitleLists),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cast_pairs_are_uncompressed_same_width_unique_and_non_self() {
        let mut seen = std::collections::BTreeSet::new();
        for &(w, r) in CASTS.iter().chain(EXTRA_CASTS.iter()) {
            assert_ne!(w, 0);
            assert_ne!(r, 0);
            assert_ne!(w, r, "self-cast {w}");
            assert!(seen.insert((w, r)), "duplicate cast pair ({w}, {r})");
            let ew = crate::resource::element(w).expect("written format element");
            let er = crate::resource::element(r).expect("read format element");
            assert_eq!(ew.1, 1, "written format {w} must be uncompressed");
            assert_eq!(er.1, 1, "read format {r} must be uncompressed");
            assert_eq!(ew.0, er.0, "pair ({w}, {r}) must share byte width");
            assert!(!crate::resource::SRGB.iter().any(|&(s, _)| s == w || s == r));
        }
    }

    #[test]
    fn casts_for_preserves_default_and_gates_extra_pairs() {
        const DEPTH: u32 = 0x2;
        const UNORDERED: u32 = 0x4;
        assert_eq!(casts_for_with(42, UNORDERED, 1, &[], false), vec![67]);
        assert!(casts_for_with(42, UNORDERED | DEPTH, 1, &[], true).is_empty());
        assert!(casts_for_with(42, UNORDERED, 4, &[], true).is_empty());
        assert!(casts_for_with(42, 0, 1, &[], true).is_empty());
        let extra = casts_for_with(42, UNORDERED, 1, &[28, 42, 0], true);
        assert_eq!(extra[0], 67);
        assert_eq!(extra.iter().filter(|&&f| f == 28).count(), 1);
        assert!(!extra.contains(&42));
        assert!(!extra.contains(&0));
        assert!(is_baseline_cast(42, 67));
        assert!(!is_baseline_cast(42, 28));
    }

    #[test]
    fn parse_extra_casts_accepts_case_insensitive_trimmed_booleans() {
        for value in ["1", " 1 ", "on", "ON", " On ", "true", "TRUE", "\tTrUe\n"] {
            assert!(parse_extra_casts(Some(value)), "expected true for {value:?}");
        }
        for value in [
            None,
            Some(""),
            Some("   "),
            Some("0"),
            Some(" 0 "),
            Some("off"),
            Some("OFF"),
            Some(" Off "),
            Some("false"),
            Some("FALSE"),
            Some("yes"),
            Some("invalid"),
        ] {
            assert!(!parse_extra_casts(value), "expected false for {value:?}");
        }
    }
}
