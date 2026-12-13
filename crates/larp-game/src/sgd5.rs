//! `SGD5`: the engine's shader file. Each record holds one shader container,
//! deflate-packed. The header tables are not decoded yet, so records are
//! found by their marker and cross-checked by their sizes:
//!
//! ```text
//! u8 name length (with NUL), name, NUL, u8 kind,
//! u32 n, u32 0x000DDCE7, u32 n, u32 unpacked size, raw deflate (n - 12 bytes)
//! ```

pub const MAGIC: &[u8; 4] = b"SGD5";
const MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
/// Containers are at most a few MiB; refuse to allocate for absurd sizes.
const MAX_UNPACKED: usize = 64 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Record<'a> {
    /// Offset of the marker in the file.
    pub offset: usize,
    /// Like `PS_<name>_<hash>_Wrapped`; `None` if the bytes before the
    /// record do not read as one.
    pub name: Option<&'a str>,
    /// Record type, meaning unknown (0x32 most shaders, 0x41 mesh shaders
    /// and some material families, 0x3c compute, 0x40, 0x42).
    pub kind: u8,
    packed: &'a [u8],
    unpacked_size: usize,
}

thread_local! {
    static DECOMPRESSOR: std::cell::RefCell<Option<larp_deflate::Decompressor>> =
        const { std::cell::RefCell::new(None) };
}

impl Record<'_> {
    /// The container, or `None` if the stream is corrupt.
    pub fn unpack(&self) -> Option<Vec<u8>> {
        if self.unpacked_size <= self.packed.len().saturating_mul(16).max(65536) {
            return DECOMPRESSOR.with(|cell| {
                let mut slot = cell.borrow_mut();
                if slot.is_none() {
                    let Some(d) = larp_deflate::Decompressor::new() else {
                        drop(slot);
                        return self.unpack_streaming();
                    };
                    *slot = Some(d);
                }
                let decompressor = slot.as_mut().expect("decompressor initialized");
                let mut out = Vec::new();
                out.try_reserve_exact(self.unpacked_size).ok()?;
                out.resize(self.unpacked_size, 0);
                let written = decompressor.deflate(self.packed, &mut out).ok()?;
                (written == self.unpacked_size).then_some(out)
            });
        }
        self.unpack_streaming()
    }

    fn unpack_streaming(&self) -> Option<Vec<u8>> {
        let mut state = zlib_rs::Inflate::new(false, 15);
        let mut out = Vec::new();
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        loop {
            if out_pos == self.unpacked_size {
                let mut extra = [0u8; 1];
                let status = state
                    .decompress(
                        &self.packed[in_pos..],
                        &mut extra,
                        zlib_rs::InflateFlush::NoFlush,
                    )
                    .ok()?;
                return (status == zlib_rs::Status::StreamEnd
                    && state.total_out() as usize == self.unpacked_size)
                    .then_some(out);
            }
            if out_pos == out.len() {
                let next_len = if out.is_empty() {
                    self.unpacked_size
                        .min(self.packed.len().saturating_mul(4).max(4096))
                } else {
                    out.len().saturating_mul(2).min(self.unpacked_size)
                };
                out.resize(next_len, 0);
            }
            let status = state
                .decompress(
                    &self.packed[in_pos..],
                    &mut out[out_pos..],
                    zlib_rs::InflateFlush::NoFlush,
                )
                .ok()?;
            let next_in = state.total_in() as usize;
            let next_out = state.total_out() as usize;
            match status {
                zlib_rs::Status::StreamEnd => {
                    out.truncate(next_out);
                    return (next_out == self.unpacked_size).then_some(out);
                }
                zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                    in_pos = next_in;
                    out_pos = next_out;
                }
                zlib_rs::Status::Ok | zlib_rs::Status::BufError => return None,
            }
        }
    }
}

/// Reusable prebuilt finder for the SGD5 archive magic (`b"SGD5"`).
pub fn magic_finder() -> memchr::memmem::Finder<'static> {
    memchr::memmem::Finder::new(MAGIC)
}

/// Reusable prebuilt finder for SGD5 record markers.
pub fn marker_finder() -> memchr::memmem::Finder<'static> {
    memchr::memmem::Finder::new(&MARKER)
}

/// An SGD5 file, or a file holding one (an archive: records are found by
/// their marker, so no index is needed).
pub fn is_sgd5(file: &[u8]) -> bool {
    memchr::memmem::find(file, MAGIC).is_some()
}

/// Every record in an SGD5 file, in file order.
pub fn records(file: &[u8]) -> impl Iterator<Item = Record<'_>> {
    memchr::memmem::find_iter(file, &MARKER).filter_map(|at| record(file, at))
}

/// Every record in an SGD5 file using a prebuilt [`marker_finder`].
pub fn records_with<'a>(
    file: &'a [u8],
    finder: &'a memchr::memmem::Finder<'static>,
) -> impl Iterator<Item = Record<'a>> + 'a {
    finder.find_iter(file).filter_map(|at| record(file, at))
}

/// Offsets of the record markers and their declared lengths, measured from
/// each marker. The body may continue past the end of this input window.
pub fn record_headers(file: &[u8]) -> impl Iterator<Item = (usize, usize)> {
    memchr::memmem::find_iter(file, &MARKER).filter_map(|at| {
        let (size, _) = header(file, at)?;
        Some((at, size))
    })
}

/// Like [`record_headers`], reusing a prebuilt [`marker_finder`].
pub fn record_headers_with<'a>(
    file: &'a [u8],
    finder: &'a memchr::memmem::Finder<'static>,
) -> impl Iterator<Item = (usize, usize)> + 'a {
    finder.find_iter(file).filter_map(|at| {
        let (size, _) = header(file, at)?;
        Some((at, size))
    })
}

fn header(file: &[u8], at: usize) -> Option<(usize, usize)> {
    let u32_at = |o: usize| {
        file.get(o..o + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize)
    };
    let n = u32_at(at.checked_sub(4)?)?;
    let unpacked_size = u32_at(at + 8)?;
    if at < 6 || u32_at(at + 4)? != n || n < 12 || unpacked_size > MAX_UNPACKED {
        return None;
    }
    Some((n, unpacked_size))
}

fn record(file: &[u8], at: usize) -> Option<Record<'_>> {
    let (n, unpacked_size) = header(file, at)?;
    let nul = at - 6;
    Some(Record {
        offset: at,
        name: (file[nul] == 0).then(|| name_before(file, nul)).flatten(),
        kind: file[at - 5],
        packed: file.get(at + 12..at + n)?,
        unpacked_size,
    })
}

/// The printable name that ends at `nul` and follows its length byte.
fn name_before(file: &[u8], nul: usize) -> Option<&str> {
    let run = file[..nul]
        .iter()
        .rposition(|b| !b.is_ascii_graphic())
        .map_or(0, |p| p + 1);
    // From 32 characters on, the length byte is printable too.
    (run.saturating_sub(1)..nul)
        .find(|&l| usize::from(file[l]) == nul - l)
        .and_then(|l| std::str::from_utf8(&file[l + 1..nul]).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_archive(packed: &[u8], unpacked_size: u32) -> Vec<u8> {
        let n = (packed.len() + 12) as u32;
        let mut out = Vec::with_capacity(22 + packed.len());
        out.extend_from_slice(MAGIC);
        out.push(0);
        out.push(0x32);
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&MARKER);
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&unpacked_size.to_le_bytes());
        out.extend_from_slice(packed);
        out
    }

    #[test]
    fn unpack_fast_path_errors_and_reusable_finders() {
        // Raw deflate of a 32-byte empty DXBC header.
        const PACKED_DXBC: &[u8] = b"\x73\x89\x70\x72\x66\xc0\x02\x14\xa0\x34\x00";
        let mut expected = vec![0u8; 32];
        expected[..4].copy_from_slice(b"DXBC");
        expected[24] = 32;

        let archive = build_archive(PACKED_DXBC, 32);
        let magic = magic_finder();
        let marker = marker_finder();
        assert!(is_sgd5(&archive));
        assert!(magic.find(&archive).is_some());
        assert_eq!(
            record_headers_with(&archive, &marker).collect::<Vec<_>>(),
            record_headers(&archive).collect::<Vec<_>>(),
        );
        let found: Vec<_> = records_with(&archive, &marker).collect();
        assert_eq!(found, records(&archive).collect::<Vec<_>>());
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].unpack().as_deref(), Some(expected.as_slice()));

        // Corrupt stream and mismatched unpacked sizes must all return None.
        let mut corrupt = archive.clone();
        corrupt[22] = 0xff;
        assert!(records_with(&corrupt, &marker).next().unwrap().unpack().is_none());
        let short_size = build_archive(PACKED_DXBC, 31);
        assert!(records_with(&short_size, &marker).next().unwrap().unpack().is_none());
        let long_size = build_archive(PACKED_DXBC, 33);
        assert!(records_with(&long_size, &marker).next().unwrap().unpack().is_none());

        // Thread-local decompressor remains reusable after errors.
        assert_eq!(found[0].unpack().as_deref(), Some(expected.as_slice()));
    }

    #[test]
    fn unpack_streaming_fallback_handles_high_ratio_and_corrupt_huge_sizes() {
        // Raw deflate of 70,000 zero bytes (exceeds packed.len() * 16 and 65536).
        const PACKED_70K_ZEROS: &[u8] = &[
            237, 193, 49, 1, 0, 0, 0, 194, 160, 245, 79, 109, 9, 79, 160, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 128, 183, 1,
        ];
        assert!(70_000 > PACKED_70K_ZEROS.len().saturating_mul(16).max(65536));
        let archive = build_archive(PACKED_70K_ZEROS, 70_000);
        let rec = records(&archive).next().unwrap();
        let unpacked = rec.unpack().unwrap();
        assert_eq!(unpacked.len(), 70_000);
        assert!(unpacked.iter().all(|&b| b == 0));

        // Corrupt stream with a huge declared unpacked size fails without upfront allocation.
        let mut corrupt_packed = PACKED_70K_ZEROS.to_vec();
        corrupt_packed[0] = 0xff;
        let corrupt = build_archive(&corrupt_packed, 10_000_000);
        assert!(records(&corrupt).next().unwrap().unpack().is_none());
    }
}
