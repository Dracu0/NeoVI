//! A one-table compute stage whose `t252` reads have a proven finite span.
//! Native NVIDIA drivers can refuse the descriptor-table PSO for strand
//! interpolation with `E_OUTOFMEMORY`. A root SRV has no descriptor bounds,
//! so the interface alone (in particular the named views) is insufficient.
//!
//! Ported from GimzzyLarp `b64ac7ad60` (adapted from Legend,
//! github.com/fixafail/Legend, GPL-3.0-or-later).

use super::{Shader, TablePlan, Translated};
use larp_shader::emit::{SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};
use larp_shader::gfx10::{Fields, NULL, Operand};
use larp_shader::ir::Reg;
use larp_shader::resource::{self, Source};
use larp_shader::{Container, FourCC, HwStage, RootType, spill, structure};
use windows::Win32::Graphics::Direct3D12::D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT;

pub(crate) const LIST_WORDS: usize = 37;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FixedList {
    pub(crate) slot: u8,
    pub(crate) words: usize,
}

impl FixedList {
    pub(super) fn prove(shader: &Shader, t: &Translated, tables: &[TablePlan]) -> Option<Self> {
        // Restrict the alternative to the affected compute interface. Its
        // root cost is 12 constants + 3 SRVs (18 DWORDs). No replacements,
        // per-lane table indices, or custom view transformations.
        let h = &t.host;
        let [table] = tables else { return None };
        if t.replaced
            || t.threads != Some([32, 1, 1])
            || h.stage != HwStage::Cs
            || h.user_data_dwords() != 12
            || h.root_srvs != [SLOT_TABLES, SLOT_STRIDES, SLOT_SHIFTS]
            || !h.root_cbvs.is_empty()
            || !h.root_uavs.is_empty()
            || h.static_samplers.len() != 1
            || !h.root_indexed_views.is_empty()
            || !h.half_views.is_empty()
            || table.every_slot
            || table.named.len() != LIST_WORDS
        {
            return None;
        }
        let mut roots = h.user_data.iter().filter(|u| u.root == RootType::Table);
        let root = roots.next()?;
        if roots.next().is_some()
            || root.slot != table.slot
            || root.slot != 0
            || root.index != 4
            || root.dword != 0
            || h.user_data.iter().filter(|u| u.index == root.index).count() != 1
        {
            return None;
        }

        // Recreate the emitter's resource analysis even on a shader-cache
        // hit. Only immediate SMEM offsets directly off the table's input
        // SGPR are admissible. Inspect every leaf, including both sides of
        // selects. Resource-heap loads take a separate path from t252.
        let bytes = shader.container_bytes()?;
        let container = Container::parse(&bytes).ok()?;
        let programs = larp_shader::native_programs(container.part(FourCC::DXIL)?.data).ok()?;
        let [native] = programs.as_slice() else {
            return None;
        };
        if native.stage != HwStage::Cs || spill::is_spilled(native) {
            return None;
        }
        let p = spill::build(native).ok()?;
        let st = structure::structure(&p).ok()?;
        let tracked = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
        let mut last = None;
        for descriptor in &tracked.descriptors {
            for source in descriptor.source.leaves() {
                let (load, first) = match source {
                    Source::Constant(_) => continue,
                    Source::Loaded { load, first } => (*load, *first),
                    _ => return None,
                };
                let (_, a) = tracked.scalar.iter().find(|(site, _)| *site == load)?;
                let param = native.layout.get(a.param)?;
                if param.root == RootType::ResourceHeap {
                    continue;
                }
                let inst = p.blocks.get(load.0)?.insts.get(load.1)?;
                let Fields::Smem {
                    base: Operand::Scalar { code, .. },
                    soffset: Operand::Scalar { code: NULL, .. },
                    offset,
                    ..
                } = inst.fields
                else {
                    return None;
                };
                let input = inst.read(Reg::S(code))?;
                if offset < 0
                    || param.root != RootType::Table
                    || param.slot != root.slot
                    || u32::from(param.user_data) != root.index
                    || !tracked.params.contains(&(input, a.param, 0))
                    || a.dynamic.is_some()
                    || a.offset != offset as u32
                {
                    return None;
                }
                let byte = a.offset.checked_add(4 * u32::from(first))?;
                let k = (byte / 32) as usize;
                if byte % 32 != 0 || table.named.get(k)?.is_none() {
                    return None;
                }
                last = Some(last.map_or(k, |n: usize| n.max(k)));
            }
        }
        (last? + 1 == LIST_WORDS).then_some(Self {
            slot: root.slot,
            words: LIST_WORDS,
        })
    }

    /// The shader reads `(((8*offset + 32*k) mod 2^32) >> 5) << 2`.
    /// Checking the exclusive end bounds every load and precludes wrap.
    #[allow(dead_code)]
    pub(crate) fn binding(
        self,
        base: u64,
        width: u64,
        offset: u64,
        len: usize,
    ) -> Option<(u64, u32)> {
        let bytes = u64::try_from(self.words).ok()?.checked_mul(4)?;
        let end = offset.checked_add(bytes)?;
        if base == 0
            || base % u64::from(D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT) != 0
            || bytes == 0
            || len < self.words
            || offset % 4 != 0
            || end > width.min(1 << 29)
        {
            return None;
        }
        base.checked_add(end - 1)?;
        Some((base, u32::try_from(offset * 8).ok()?))
    }

    /// Bind the newly allocated subrange itself after relocating a list.
    #[allow(dead_code)]
    pub(crate) fn rebased(self, base: u64, width: u64, at: u64) -> Option<(u64, u32)> {
        if base == 0 {
            return None;
        }
        self.binding(base.checked_add(at)?, width.checked_sub(at)?, 0, self.words)
    }

    /// The same null fill as a short table in `stage_lists`.
    #[allow(dead_code)]
    pub(crate) fn padded(self, source: &[u32], null: u32) -> [u32; LIST_WORDS] {
        let mut words = [null; LIST_WORDS];
        let n = self.words.min(source.len());
        words[..n].copy_from_slice(&source[..n]);
        words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIST: FixedList = FixedList {
        slot: 0,
        words: LIST_WORDS,
    };
    const CHUNK: u64 = 0x1_0001_0000;

    #[test]
    fn every_aligned_list_in_a_page_matches_the_shader_address() {
        for offset in (0..=4096 - 148u64).step_by(4) {
            let (base, word) = LIST.binding(CHUNK, 4096, offset, 37).unwrap();
            assert_eq!(base, CHUNK);
            for k in 0..37u32 {
                let byte = (word.wrapping_add(32 * k) >> 5) << 2;
                assert_eq!(base + u64::from(byte), CHUNK + offset + u64::from(4 * k));
            }
        }
        assert_eq!(LIST.binding(CHUNK, 4095, 3948, 37), None);
        assert_eq!(LIST.binding(CHUNK, 4096, 3952, 37), None);
    }

    #[test]
    fn rejects_missing_short_unaligned_and_wrapping_ranges() {
        for (addr, offset, len) in [
            (0, 0, 37),
            (CHUNK + 4, 0, 37),
            (CHUNK, 2, 37),
            (CHUNK, 0, 0),
            (CHUNK, 0, 36),
            (CHUNK, u64::MAX - 3, 37),
            (CHUNK, (1 << 29) - 144, 37),
            (u64::MAX - 15, 0, 37),
        ] {
            assert_eq!(LIST.binding(addr, u64::MAX, offset, len), None);
        }
        let (_, word) = LIST.binding(CHUNK, 1 << 29, (1 << 29) - 148, 37).unwrap();
        assert_eq!(word.checked_add(36 * 32), Some(0xffff_ffe0));
    }

    #[test]
    fn relocation_keeps_real_slots_and_uses_the_new_chunks_address_once() {
        let null = 0x1234;
        assert_eq!(LIST.padded(&[], null), [null; 37]);
        let short = LIST.padded(&[1, 0, u32::MAX], null);
        assert_eq!(&short[..3], &[1, 0, u32::MAX]);
        assert_eq!(&short[3..], &[null; 34]);
        assert_eq!(LIST.padded(&[9; 39], null), [9; 37]);
        let fresh = CHUNK + 65536;
        assert_eq!(LIST.rebased(fresh, 404, 256), Some((fresh + 256, 0)));
        assert_eq!(LIST.rebased(fresh, 403, 256), None);
        assert_eq!(LIST.rebased(fresh, 404, 4), None);
        assert_eq!(LIST.rebased(0, 404, 256), None);
        assert_eq!(LIST.rebased(fresh, 255, 256), None);
    }
}
