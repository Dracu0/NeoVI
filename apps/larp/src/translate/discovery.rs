//! Locate possible shader containers before reading their bodies. An archive can
//! carry its SGD5 signature after the records, and packed shaders precede raw
//! ones in the preparation order regardless of their offsets.

use std::borrow::Cow;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;

use larp_game::sgd5;
use larp_shader::Container;
use memchr::memmem;

use super::{MAX_FILE, sources};

const BLOCK: usize = 1 << 20;
const READ_BLOCK: usize = 4 << 20;
// Match larp-shader/src/dxbc.rs. Reject impossible tables before a large
// body can coalesce every other valid candidate into a single read.
const MAX_DXBC_PARTS: usize = 256;

// Cover a marker at the last byte of a block, including the preceding
// kind and size in an SGD5 record or the rest of a raw DXBC header.
const BEFORE: usize = 6;
const AFTER: usize = 31;
const WINDOW: usize = READ_BLOCK + BEFORE + AFTER;

fn reset_with<E>(
    buf: &mut Vec<u8>,
    size: usize,
    window: usize,
    mut reserve_exact: impl FnMut(&mut Vec<u8>, usize) -> Result<(), E>,
) -> io::Result<()> {
    buf.clear();
    if size <= buf.capacity() {
        return Ok(());
    }
    // Avoid copying old file data on growth. For successively larger
    // inputs, try doubling within the window before asking for just enough.
    let next = buf.capacity().saturating_mul(2).min(window);
    *buf = Vec::new();
    if size < next && reserve_exact(buf, next).is_ok() {
        return Ok(());
    }
    reserve_exact(buf, size).map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))
}

fn reset_with_window(buf: &mut Vec<u8>, size: usize, window: usize) -> io::Result<()> {
    reset_with(buf, size, window, Vec::try_reserve_exact)
}

// Nearby candidates share a read. Never split an overlapping pair:
// a nested marker must be visited only once, in its original order.
fn cover(spans: &mut Vec<Range<usize>>, bytes: Range<usize>, block: usize) {
    if let Some(last) = spans.last_mut()
        && (bytes.start < last.end || bytes.end - last.start <= block)
    {
        last.end = last.end.max(bytes.end);
    } else {
        spans.push(bytes);
    }
}

/// Reuse one read window across files in a preparation pass.
#[derive(Default)]
pub(super) struct Scanner {
    buf: Vec<u8>,
}

impl Scanner {
    /// Stop reading candidates as soon as the downstream queue declines a record.
    pub(super) fn visit(
        &mut self,
        path: &Path,
        emit: impl FnMut(Cow<'_, [u8]>) -> bool,
    ) -> io::Result<()> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        if len > MAX_FILE {
            return Ok(());
        }
        let result = scan_with_block(&mut file, len as usize, READ_BLOCK, &mut self.buf, emit);
        // Overlapping candidates can require a much larger read. Release it
        // even when the scan failed or the queue stopped accepting records.
        if self.buf.capacity() > WINDOW {
            self.buf = Vec::new();
        }
        result
    }
}

fn scan_with_block(
    input: &mut (impl Read + Seek),
    mut len: usize,
    block: usize,
    buf: &mut Vec<u8>,
    mut emit: impl FnMut(Cow<'_, [u8]>) -> bool,
) -> io::Result<()> {
    let window = block + BEFORE + AFTER;
    reset_with_window(buf, len.min(window), window)?;
    if len <= BLOCK {
        input.by_ref().take(len as u64).read_to_end(buf)?;
        for source in sources(buf) {
            if let Some(bytes) = source.bytes()
                && !emit(bytes)
            {
                return Ok(());
            }
        }
        return Ok(());
    }

    let dxbc = memmem::Finder::new(b"DXBC");
    let magic = sgd5::magic_finder();
    let marker = sgd5::marker_finder();

    let mut raw = Vec::new();
    let mut packed = Vec::new();
    let mut archive = false;
    let mut previous = 0;
    let mut start = 0usize;
    while start < len {
        let left = start.saturating_sub(BEFORE);
        let right = (start + block + AFTER).min(len);
        buf.drain(..left - previous);
        previous = left;
        // A file can shrink between metadata and either read. Only inspect
        // the bytes we received, including any complete records before EOF.
        let need = right - left - buf.len();
        if input.by_ref().take(need as u64).read_to_end(buf)? < need {
            len = left + buf.len();
        }
        let until = (start + block).min(len);
        let data = &buf[..];
        if !archive {
            archive = magic.find(data).is_some();
        }
        let from = start - left;
        let markers = &data[from..(until - left + 3).min(data.len())];
        for pos in dxbc.find_iter(markers) {
            // Size is only a read hint. Container::parse still validates
            // the complete header, offsets and parts below.
            let at = start + pos;
            if len - at >= 32 {
                let word = from + pos + 24;
                let size = u32::from_le_bytes(data[word..word + 4].try_into().unwrap()) as usize;
                let parts =
                    u32::from_le_bytes(data[word + 4..word + 8].try_into().unwrap()) as usize;
                if (32..=len - at).contains(&size)
                    && parts <= MAX_DXBC_PARTS
                    && parts <= (size - 32) / 4
                {
                    cover(&mut raw, at..at + size, block);
                }
            }
        }
        for (offset, size) in sgd5::record_headers_with(data, &marker) {
            let at = left + offset;
            if (start..until).contains(&at) && size <= len - at {
                cover(&mut packed, at - BEFORE..at + size, block);
            }
        }
        start = until;
    }

    for (spans, is_packed) in [(&packed, true), (&raw, false)] {
        if is_packed && !archive {
            continue;
        }
        for range in spans {
            if range.start >= len {
                break;
            }
            input.seek(SeekFrom::Start(range.start as u64))?;
            let size = range.end.min(len) - range.start;
            reset_with_window(buf, size, window)?;
            if input.by_ref().take(size as u64).read_to_end(buf)? < size {
                len = range.start + buf.len();
            }
            let data = &buf[..];
            if is_packed {
                for record in sgd5::records_with(data, &marker) {
                    if let Some(bytes) = record.unpack()
                        && !emit(Cow::Owned(bytes))
                    {
                        return Ok(());
                    }
                }
            } else {
                for at in dxbc.find_iter(data) {
                    if let Ok(shader) = Container::parse(&data[at..])
                        && !emit(Cow::Borrowed(shader.raw))
                    {
                        return Ok(());
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn scan(
        input: &mut (impl Read + Seek),
        len: usize,
        mut emit: impl FnMut(Cow<'_, [u8]>),
    ) -> io::Result<()> {
        super::scan_with_block(input, len, BLOCK, &mut Vec::new(), |bytes| {
            emit(bytes);
            true
        })
    }

    // Raw deflate containing the same empty DXBC as the small-file scan fixture.
    const PACKED: &[u8] = b"\x00\x32\x17\0\0\0\xe7\xdc\x0d\0\x17\0\0\0\x20\0\0\0\x73\x89\x70\x72\x66\xc0\x02\x14\xa0\x34\x00";

    fn raw(id: u8, size: usize) -> Vec<u8> {
        let mut data = vec![0; size];
        data[..4].copy_from_slice(b"DXBC");
        data[4] = id;
        data[24..28].copy_from_slice(&(size as u32).to_le_bytes());
        data
    }

    fn compare(data: &[u8]) -> Vec<Vec<u8>> {
        let expected: Vec<_> = sources(data)
            .into_iter()
            .filter_map(|source| source.bytes().map(Cow::into_owned))
            .collect();
        let mut got = Vec::new();
        scan(&mut Cursor::new(data), data.len(), |s| {
            got.push(s.into_owned())
        })
        .unwrap();
        assert_eq!(got, expected);
        got
    }

    #[test]
    fn packed_records_precede_raw_and_can_stop_both_scan_paths() -> io::Result<()> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("neovi-mixed-{}-{nonce}", std::process::id()));
        let mut scanner = Scanner::default();
        for padding in [0, BLOCK] {
            let mut data = raw(1, 32);
            data.extend_from_slice(PACKED);
            data.resize(data.len() + padding, 0);
            data.extend_from_slice(b"SGD5");
            std::fs::write(&path, data)?;
            let mut ids = Vec::new();
            scanner.visit(&path, |bytes| {
                ids.push(bytes[4]);
                false
            })?;
            assert_eq!(ids, [0]);
            ids.clear();
            scanner.visit(&path, |bytes| {
                ids.push(bytes[4]);
                true
            })?;
            assert_eq!(ids, [0, 1]);
        }
        std::fs::remove_file(&path)?;
        Ok(())
    }

    #[test]
    fn reuses_a_window_without_carrying_bytes_or_oversized_reads_between_files() -> io::Result<()> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let path =
            std::env::temp_dir().join(format!("neovi-window-{}-{nonce}", std::process::id()));
        let mut scanner = Scanner::default();
        let mut ids = Vec::new();
        let mut storage = None;
        for size in [READ_BLOCK + 1, BLOCK + 1, BLOCK, 32, READ_BLOCK + 1] {
            let mut data = raw(1, 32);
            data.resize(size, 0);
            std::fs::write(&path, data)?;
            scanner.visit(&path, |bytes| {
                ids.push(bytes[4]);
                true
            })?;
            assert!((READ_BLOCK + 1..=WINDOW).contains(&scanner.buf.capacity()));
            if let Some(ptr) = storage {
                assert_eq!(scanner.buf.as_ptr(), ptr);
            } else {
                storage = Some(scanner.buf.as_ptr());
            }
        }
        assert_eq!(ids, [1, 1, 1, 1, 1]);
        std::fs::write(&path, [])?;
        scanner.visit(&path, |_| unreachable!())?;
        std::fs::write(&path, raw(2, WINDOW + 1))?;
        scanner.visit(&path, |bytes| {
            ids.push(bytes[4]);
            false
        })?;
        std::fs::remove_file(&path)?;
        assert_eq!(ids, [1, 1, 1, 1, 1, 2]);
        assert!(scanner.buf.capacity() <= WINDOW);
        Ok(())
    }

    #[test]
    fn reused_buffer_preserves_window_overlap_across_files() -> io::Result<()> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let path =
            std::env::temp_dir().join(format!("neovi-overlap-{}-{nonce}", std::process::id()));
        let mut scanner = Scanner::default();

        // Prime the scanner buffer with a previous file containing a different shader.
        let mut first = vec![0xAA; READ_BLOCK + 64];
        first[..32].copy_from_slice(&raw(9, 32));
        std::fs::write(&path, &first)?;
        let mut first_ids = Vec::new();
        scanner.visit(&path, |bytes| {
            first_ids.push(bytes[4]);
            true
        })?;
        assert_eq!(first_ids, [9]);
        let ptr = scanner.buf.as_ptr();
        let cap = scanner.buf.capacity();

        // Second file places raw DXBC and packed SGD5 records across READ_BLOCK boundaries.
        let mut second = vec![0; 2 * READ_BLOCK + 128];
        second[..32].copy_from_slice(&raw(1, 32));
        let raw_at = READ_BLOCK - 3;
        second[raw_at..raw_at + 32].copy_from_slice(&raw(2, 32));
        let packed_at = 2 * READ_BLOCK - BEFORE;
        second[packed_at..packed_at + PACKED.len()].copy_from_slice(PACKED);
        let magic_at = second.len() - 4;
        second[magic_at..].copy_from_slice(b"SGD5");
        std::fs::write(&path, &second)?;

        let mut got = Vec::new();
        scanner.visit(&path, |bytes| {
            got.push(bytes.into_owned());
            true
        })?;
        std::fs::remove_file(&path)?;

        assert_eq!(scanner.buf.as_ptr(), ptr);
        assert_eq!(scanner.buf.capacity(), cap);
        assert_eq!(got, [raw(0, 32), raw(1, 32), raw(2, 32)]);
        Ok(())
    }

    #[test]
    fn split_headers_and_late_archive_magic_keep_packed_then_raw_order() {
        for offset in [
            BLOCK - 31,
            BLOCK - 3,
            BLOCK - 1,
            BLOCK,
            BLOCK + 1,
            BLOCK + 5,
        ] {
            let mut data = vec![0; 3 * BLOCK + 2];
            data[..32].copy_from_slice(&raw(1, 32));
            data[offset..offset + 32].copy_from_slice(&raw(2, 32));
            let start = BLOCK + offset - BEFORE;
            data[start..start + PACKED.len()].copy_from_slice(PACKED);
            data[3 * BLOCK - 2..].copy_from_slice(b"SGD5");
            let got = compare(&data);
            assert_eq!(got, [raw(0, 32), raw(1, 32), raw(2, 32)]);
            data[3 * BLOCK - 2] = 0;
            assert_eq!(compare(&data).len(), 2);
        }
    }

    #[test]
    fn nested_and_repeated_raw_containers_are_emitted_once_per_offset() {
        let mut data = raw(1, 2 * BLOCK + 32);
        for at in [BLOCK - 1, BLOCK + 31, 2 * BLOCK] {
            data[at..at + 32].copy_from_slice(&raw(2, 32));
        }
        assert_eq!(compare(&data).len(), 4);
    }

    #[test]
    fn invalid_lengths_corrupt_bodies_and_incomplete_tails_do_not_hide_valid_records() {
        let mut data = vec![0; BLOCK + 512];
        data[..4].copy_from_slice(b"SGD5");
        data[16..48].copy_from_slice(&raw(1, 32));
        data[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
        data[64..96].copy_from_slice(&raw(2, 32));
        data[92..96].copy_from_slice(&1u32.to_le_bytes());
        data[128..128 + PACKED.len()].copy_from_slice(PACKED);
        data[146] = 0xff;
        data[BLOCK..BLOCK + 32].copy_from_slice(&raw(3, 32));
        data.extend_from_slice(&PACKED[..PACKED.len() - 1]);
        assert_eq!(compare(&data), [raw(3, 32)]);
        data.extend_from_slice(b"DXBC");
        compare(&data);
    }

    #[test]
    fn dense_input_handles_short_reads_without_requesting_the_whole_file() {
        struct ShortReads(Cursor<Vec<u8>>);
        impl Read for ShortReads {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                assert!(buf.len() <= BLOCK + BEFORE + AFTER);
                let len = buf.len().min(8191);
                self.0.read(&mut buf[..len])
            }
        }
        impl Seek for ShortReads {
            fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
                self.0.seek(pos)
            }
        }

        let data = raw(7, 16384).repeat(192);
        let len = data.len();
        let mut input = ShortReads(Cursor::new(data));
        let mut count = 0;
        scan(&mut input, len, |s| {
            assert_eq!(s.len(), 16384);
            count += 1;
        })
        .unwrap();
        assert_eq!(count, 192);
    }

    #[test]
    fn invalid_part_count_does_not_force_a_whole_file_reread() {
        let mut data = vec![0; 3 * BLOCK];
        data[..4].copy_from_slice(b"DXBC");
        data[24..28].copy_from_slice(&(3 * BLOCK as u32).to_le_bytes());
        data[BLOCK..BLOCK + 32].copy_from_slice(&raw(1, 32));
        data[2 * BLOCK..2 * BLOCK + 32].copy_from_slice(&raw(2, 32));
        // 257 offsets fit in the declared body but exceed the parser's limit.
        for count in [257u32, u32::MAX] {
            data[28..32].copy_from_slice(&count.to_le_bytes());
            assert!(Container::parse(&data).is_err());
            let mut input = Cursor::new(&data);
            let mut ids = Vec::new();
            scan(&mut input, data.len(), |bytes| ids.push(bytes[4])).unwrap();
            assert_eq!(ids, [1, 2]);
            assert_eq!(input.position(), (2 * BLOCK + 32) as u64);
        }
    }

    #[test]
    fn smaller_reads_reuse_the_existing_allocation() -> io::Result<()> {
        let mut buf = vec![1; 4096];
        let storage = buf.as_ptr();
        let capacity = buf.capacity();
        reset_with_window(&mut buf, 32, WINDOW)?;
        assert!(buf.is_empty());
        assert_eq!(buf.capacity(), capacity);
        assert_eq!(buf.as_ptr(), storage);
        Ok(())
    }

    #[test]
    fn growth_retries_exact_size_when_speculative_doubling_fails() -> io::Result<()> {
        let mut buf = Vec::with_capacity(1024);
        buf.extend_from_slice(&[0x55; 1024]);
        let mut attempts = Vec::new();
        reset_with(&mut buf, 1500, WINDOW, |vec, n| {
            attempts.push(n);
            if n > 1500 {
                Err(())
            } else {
                vec.try_reserve_exact(n).map_err(|_| ())
            }
        })?;
        assert_eq!(attempts, [2048, 1500]);
        assert!(buf.is_empty());
        assert!(buf.capacity() >= 1500);

        let cap = buf.capacity();
        let next = cap.saturating_mul(2).min(WINDOW);
        let want = cap + 100;
        assert!(want < next);
        attempts.clear();
        let err = reset_with(&mut buf, want, WINDOW, |_, n| {
            attempts.push(n);
            Err::<(), ()>(())
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::OutOfMemory);
        assert_eq!(attempts, [next, want]);
        assert_eq!(buf.capacity(), 0);
        Ok(())
    }

    #[test]
    fn failed_buffer_growth_is_reported_as_out_of_memory() {
        let err = reset_with_window(&mut Vec::new(), usize::MAX, WINDOW).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::OutOfMemory);
    }

    #[test]
    fn truncation_on_either_pass_preserves_complete_records() {
        struct Shrinking(Cursor<Vec<u8>>);
        impl Read for Shrinking {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.0.read(buf)
            }
        }
        impl Seek for Shrinking {
            fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
                self.0.get_mut().truncate(BLOCK + 63);
                self.0.seek(pos)
            }
        }

        let mut data = vec![0; BLOCK];
        data.extend(raw(1, 32));
        data.extend(raw(2, 32));
        let mut prefix = Cursor::new(&data[..data.len() - 1]);
        let mut first = Vec::new();
        scan(&mut prefix, data.len(), |s| first.push(s.into_owned())).unwrap();
        assert_eq!(first, [raw(1, 32)]);
        let len = data.len();
        let mut second = Vec::new();
        scan(&mut Shrinking(Cursor::new(data)), len, |s| {
            second.push(s.into_owned())
        })
        .unwrap();
        assert_eq!(second, first);
    }

    #[test]
    fn read_block_scan_matches_sources_across_window_boundary() {
        let mut data = vec![0; READ_BLOCK + 128];
        data[..32].copy_from_slice(&raw(1, 32));
        let raw_at = READ_BLOCK - 3;
        data[raw_at..raw_at + 32].copy_from_slice(&raw(2, 32));
        let packed_at = READ_BLOCK + 48;
        data[packed_at..packed_at + PACKED.len()].copy_from_slice(PACKED);
        let magic_at = data.len() - 4;
        data[magic_at..].copy_from_slice(b"SGD5");

        let expected: Vec<_> = sources(&data)
            .into_iter()
            .filter_map(|source| source.bytes().map(Cow::into_owned))
            .collect();
        let mut got = Vec::new();
        scan_with_block(
            &mut Cursor::new(&data),
            data.len(),
            READ_BLOCK,
            &mut Vec::new(),
            |s| {
                got.push(s.into_owned());
                true
            },
        )
        .unwrap();
        assert_eq!(got, expected);
        assert_eq!(got, [raw(0, 32), raw(1, 32), raw(2, 32)]);
    }
}
