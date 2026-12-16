//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So active records are copied and clamped
//! on the GPU into a device-local scratch buffer, just before execution, by a
//! compute shader of ours (HLSL compiled by the system's compiler; a 5.1
//! shader with its root signature inside), leaving the title's argument and
//! count buffers untouched.
//!
//! Each clamp of a recording writes a place of the list's scratch buffer
//! of its own (`HostList::indirect_slot`), which stays in the common state
//! as the host copies do: what orders the record's write before the
//! clamp's read is the title's barrier to execute-indirect, widened to the
//! clamp's compute read (`crate::barriers` `Read::widen`), and the clamp's
//! write before the fetch one global barrier after it
//! (`crate::barriers::Wait::ClampAfter`). The budget's words are touched
//! by atomics only (in the source below), between clamps unordered. The
//! executions that read the scratch record no barrier of their own.
//!
//! When a count buffer is given, threads at or past `min(max, count)` return
//! immediately without charging the list's budget or reading uninitialized
//! tail slots. Each list has a budget (2^27 vertex instances or threads,
//! groups counted as 64 threads, mesh groups as 128): active records past it
//! run empty, saturating without 32-bit wraparound so a list of thousands of
//! garbage records cannot run for seconds either.
//!
//! A draw record of 2^23 or more vertices or indices an instance, and a
//! mesh record over 65,535 groups, is a slot the title has not filled (it
//! leaves all ones there): such a record runs empty and charges nothing.
//!
//! shortcut: the bounds (below 2^23 vertices an instance, 2^26 vertex
//! instances, 65,535 groups per dimension and 2^20 per dispatch,
//! one-dimensional mesh dispatches, the budget) cut legitimate work beyond them; raise them if
//! the title needs more.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

// Build once when compiling the clamp. The shader writes exactly the records
// draw.rs executes, with the same group bases and scratch stride.
fn clamp_source(parts: u32) -> String {
    format!(
        "static const uint SPLIT = {parts}u;\n\
         static const uint BUDGET = {BUDGET}u;\n\
         static const uint FINAL_GATHER = {FINAL_GATHER}u;\n\
         #define DIAGNOSTICS {DIAGNOSTICS}\n\
         static const uint PART = {PART}u;\n\
         static const uint PART_WORDS = {}u;\n{SOURCE}",
        PART_BYTES / 4
    )
}

// Written for both compilers `D3DCompile` may be: Microsoft's and, under
// Wine, vkd3d-shader's, which lacks `ByteAddressBuffer`/`RWByteAddressBuffer`
// methods, `[allow_uav_condition]`, and embedded `[RootSignature(...)]`.
// Root SRVs/UAVs take structured word buffers identically.
const SOURCE: &str = r#"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records. Bit 2: one dispatch,
    // written as SPLIT records of at most 65,535 groups in x each. Bit 3:
    // the check below. Bit 4: zero-GS TOPO(19) DRAW expansion (3 -> 6
    // vertices/rect). Bit 5: zero-GS TOPO(19) DRAW_INDEXED -> packed
    // 16-byte DRAW expansion. Bit 6: FinalGather diagnostics.
    uint has_count;
    // (In the check: the program's tag.)
    uint count_offset;
};
StructuredBuffer<uint> src_args : register(t0);
StructuredBuffer<uint> count_buf : register(t1);
RWStructuredBuffer<uint> dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWStructuredBuffer<uint> budget : register(u1);
// The vertices or indices an instance from which a draw record runs empty.
static const uint MOST_DRAW = 1u << 23;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
// Each group charges the budget once: the costs of its records go here,
// one thread charges their sum, saturating as each record would in lane
// order, and every thread then reads whether its own record fitted. A
// compare and swap per record, 64 threads racing for one word, cost a
// round for each record, and in memory the CPU maps (where the
// budget was) every atomic crosses the bus on a card of its own.
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint group_all_fit;
#if DIAGNOSTICS
groupshared uint largest_asked;
groupshared uint all_asked;
groupshared uint changed_count;
#endif
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint eff_count = records;
    // Bit 3: the check of one dispatch record executed as made (one group,
    // diagnostics): budget word 7 counts a record that asks more than
    // 65,535 groups in a dimension, word 8 takes the largest x, word 9 the
    // tag of a program whose record did. No record is active then: nothing
    // else is charged or written.
    if ((has_count & 8u) != 0) {
        if (id.x == 0) {
            uint at = args_offset / 4u;
            uint3 given = uint3(src_args[at], src_args[at + 1u], src_args[at + 2u]);
            uint was;
            if (max(given.x, max(given.y, given.z)) > PART) {
                InterlockedAdd(budget[7], 1u, was);
                InterlockedMax(budget[9], count_offset, was);
            }
            InterlockedMax(budget[8], given.x, was);
        }
        eff_count = 0;
    }
    // Bits 4 and 5 (uniform across the dispatch): zero-GS TOPO(19)
    // rectangle-list indirect argument expansion (3 vertices/rect -> 6
    // triangle-list vertices/rect). No budget atomics or group sync.
    if ((has_count & 48u) != 0) {
        if ((has_count & 1u) != 0) {
            eff_count = min(eff_count, count_buf[count_offset / 4u]);
        }
        if (id.x < eff_count) {
            uint stride_words = stride / 4u;
            uint src_at = (args_offset / 4u) + id.x * stride_words;
            uint raw_v = src_args[src_at];
            uint raw_i = src_args[src_at + 1u];
            uint raw_svert = src_args[src_at + 2u];
            uint eff_svert = raw_svert;
            bool svert_ok = raw_svert < 0x80000000u;
            if ((has_count & 32u) != 0) {
                // `D3D12_DRAW_INDEXED_ARGUMENTS::BaseVertexLocation` is signed;
                // fold it into `StartVertexLocation` without 32-bit UB/overflow
                // so zero-GS shaders reading `SV_VertexID` see the shifted grid.
                // A zero `BaseVertexLocation` matches the unshifted path.
                int raw_bvert = asint(src_args[src_at + 3u]);
                if (raw_bvert >= 0) {
                    uint pos_bvert = uint(raw_bvert);
                    if (svert_ok && pos_bvert < 0x80000000u - raw_svert) {
                        eff_svert = raw_svert + pos_bvert;
                    } else {
                        svert_ok = false;
                    }
                } else {
                    uint mag = 0u - uint(raw_bvert);
                    if (svert_ok && mag <= raw_svert) {
                        eff_svert = raw_svert - mag;
                    } else {
                        svert_ok = false;
                    }
                }
            }
            uint vcount = 0u;
            uint icount = 0u;
            uint svert = 0u;
            // Guard before scaling so unfilled sentinels (>= MOST_DRAW) and
            // start offsets that would overflow 32-bit * 2 run empty, and
            // cap instances to match the normal draw clamp without group sync.
            if (raw_v < MOST_DRAW && svert_ok) {
                vcount = (raw_v / 3u) * 6u;
                icount = min(raw_i, (1u << 26) / max(vcount, 1u));
                svert = (eff_svert / 3u) * 6u;
            }
            if ((has_count & 32u) != 0) {
                uint dst_at = id.x * 4u;
                dst_args[dst_at] = vcount;
                dst_args[dst_at + 1u] = icount;
                dst_args[dst_at + 2u] = svert;
                dst_args[dst_at + 3u] = src_args[src_at + 4u];
            } else {
                uint dst_at = id.x * stride_words;
                dst_args[dst_at] = vcount;
                dst_args[dst_at + 1u] = icount;
                dst_args[dst_at + 2u] = svert;
                dst_args[dst_at + 3u] = src_args[src_at + 3u];
                for (uint off = 4u; off < stride_words; off += 1u) {
                    dst_args[dst_at + off] = src_args[src_at + off];
                }
            }
        }
        return;
    }
    bool split = (has_count & 4u) != 0;
    if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, count_buf[count_offset / 4u]);
    }
    // Threads past the records take part in the group's charge (cost 0)
    // and store nothing.
    bool active = id.x < eff_count;
    uint stride_words = stride / 4u;
    uint src_at = (args_offset / 4u) + id.x * stride_words;
    uint dst_at = id.x * stride_words;
    uint rkind = kind;
    uint cost = 0;
    uint asked = 0;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    uint3 orig = uint3(0, 0, 0);
    if (gi == 0) {
#if DIAGNOSTICS
        largest_asked = 0;
        all_asked = 0;
        changed_count = 0;
#endif
        group_all_fit = 0;
    }
    if (active && rkind <= 1) {
        // Draws: vertex or index count, then instances.
        uint2 want = uint2(src_args[src_at], src_args[src_at + 1u]);
        orig = uint3(want.x, want.y, 0u);
        // A record of MOST_DRAW vertices or indices an instance, or more, is
        // no draw of the title's (a slot it has not filled): it runs empty
        // and charges nothing (a window checker found 90 records of 2^24
        // vertices in one list).
        if (want.x >= MOST_DRAW) {
            want = uint2(0, 0);
        }
        uint count = want.x;
        uint instances = min(want.y, (1u << 26) / max(count, 1u));
        cost = count * instances;
        draw_counts = uint2(count, instances);
    } else if (active && rkind == 2) {
        uint3 given = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        orig = given;
        // Diagnostics only. Take the GPU writer's request before the clamp
        // or budget can change it. Words 3 and 4 already travel with the list.
        if ((has_count & FINAL_GATHER) != 0 && given.y == 1u && given.z == 1u) {
            uint was;
            InterlockedMax(budget[3], given.x, was);
            if (given.x > SPLIT * PART) {
                InterlockedAdd(budget[4], 1u, was);
            }
        }
        uint3 g = min(given, uint3(PART, PART, PART));
        // In parts: one dimension, and not the garbage of an argument
        // nothing wrote.
        if (split && g.y <= 1u && g.z <= 1u && given.x <= SPLIT * PART) {
            g.x = given.x;
        }
        // x * y fits 32 bits; the whole count may not.
        if (g.z != 0 && g.x * g.y > GROUPS / g.z) {
            g = uint3(0, 0, 0);
        }
        cost = split ? 0u : g.x * g.y * g.z * 64u;
        groups = g;
    } else if (active) {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        orig = g;
        // A record with any dimension over the most a dispatch runs is a slot
        // the title has not filled (all ones): empty, and not counted as asked
        // either. As 65,535 groups, its meshlets would read through the garbage
        // beside it, past every buffer.
        if (max(g.x, max(g.y, g.z)) > PART) {
            g = uint3(0, 0, 0);
        }
        g = uint3(g.x, min(g.y, 1u), min(g.z, 1u));
        asked = g.x * g.y * g.z;
        cost = asked * 128u;
        groups = g;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
#if DIAGNOSTICS
    if (active && rkind > 2 && asked != 0) {
        // Diagnostics, in the budget buffer's next words (below): the
        // largest group count a mesh record asked for, and the groups
        // asked in all.
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
#endif
    // The group's own records: none for a group past a count buffer's
    // count (an execution may ask for thousands and count a few), which
    // touches the budget not at all, as its threads did not before.
    uint first = id.x - gi;
    uint n = eff_count > first ? min(64u, eff_count - first) : 0u;
    if (gi == 0 && n > 0) {
        // Pre-sum the group's cost once, breaking immediately with sticky
        // `BUDGET + 1u` on overflow so `BUDGET - total_cost` can never
        // underflow or wrap 32-bit unsigned arithmetic. When the whole group
        // fits, the CAS retries in O(1) and skips the per-record `fits[]`
        // pass; otherwise we fall back to the exact lane-order saturating walk.
        uint total_cost = 0;
        for (uint j = 0; j < n; j++) {
            uint c = costs[j];
            if (c > BUDGET - total_cost) {
                total_cost = BUDGET + 1u;
                break;
            }
            total_cost += c;
        }
        if (total_cost == 0) {
            group_all_fit = 1u;
        } else {
            uint before;
            InterlockedOr(budget[0], 0, before);
            bool all_fit = false;
            while (before < BUDGET) {
                uint next;
                if (total_cost <= BUDGET - before) {
                    next = before + total_cost;
                    all_fit = true;
                } else {
                    all_fit = false;
                    next = before;
                    for (uint j = 0; j < n; j++) {
                        uint c = costs[j];
                        if (c > 0 && next < BUDGET) {
                            next = (BUDGET - next <= c) ? BUDGET : (next + c);
                        }
                    }
                }
                if (next == before) break;
                uint prev;
                InterlockedCompareExchange(budget[0], before, next, prev);
                if (prev == before) break;
                before = prev;
            }
            if (all_fit && before < BUDGET) {
                group_all_fit = 1u;
            } else {
                uint at = before;
                for (uint k = 0; k < n; k++) {
                    uint c = costs[k];
                    uint fit = 1;
                    if (c > 0) {
                        fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                        at = (at >= BUDGET || BUDGET - at <= c) ? BUDGET : (at + c);
                    }
                    fits[k] = fit;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    bool over = active && group_all_fit == 0u && fits[gi] == 0u;
#if DIAGNOSTICS
    if (active) {
        // Diagnostics, budget words 5 and 6: aggregate changed records in
        // group-shared memory instead of issuing per-thread global atomics,
        // reusing the cached original words instead of re-reading src_args.
        bool changed;
        if (rkind <= 1) {
            uint2 out2 = over ? uint2(0, 0) : draw_counts;
            changed = out2.x != orig.x || out2.y != orig.y;
        } else {
            uint3 out3 = over ? uint3(0, 0, 0) : groups;
            changed = out3.x != orig.x || out3.y != orig.y || out3.z != orig.z;
        }
        if (changed) {
            uint was;
            InterlockedAdd(changed_count, 1u, was);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0) {
        uint was;
        if (rkind > 2 && all_asked != 0) {
            InterlockedMax(budget[1], largest_asked, was);
            InterlockedAdd(budget[2], all_asked, was);
        }
        InterlockedAdd(budget[6], n, was);
        if (changed_count != 0) {
            InterlockedAdd(budget[5], changed_count, was);
        }
    }
#endif
    if (!active) {
        return;
    }
    if (rkind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args[dst_at] = draw_counts.x;
        dst_args[dst_at + 1u] = draw_counts.y;
        for (uint off = 2u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        if (split) {
            for (uint part = 0; part < SPLIT; part++) {
                uint before = part * PART;
                uint x = groups.x > before ? min(groups.x - before, PART) : 0u;
                uint at = dst_at + part * PART_WORDS;
                dst_args[at] = x;
                dst_args[at + 1u] = groups.y;
                dst_args[at + 2u] = groups.z;
            }
            return;
        }
        dst_args[dst_at] = groups.x;
        dst_args[dst_at + 1u] = groups.y;
        dst_args[dst_at + 2u] = groups.z;
        for (uint off = 3u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    }
}
"#;

struct Clamp {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn clamp() -> Option<&'static Clamp> {
    clamp_for(SPLIT)
}

/// Lazy per-split-count clamp PSOs (`SPLIT_MIN..=SPLIT_MAX`), so each
/// resolution only compiles the split width it actually uses (UP-098,
/// adapted from vodka 30e05efba7 / readmet3xt-lab/Beer-by-Foxhound 1f0317d,
/// GPL-3.0-or-later).
fn clamp_for(parts: u32) -> Option<&'static Clamp> {
    let parts = parts.clamp(SPLIT_MIN, SPLIT_MAX);
    static CLAMPS: [std::sync::OnceLock<Option<Clamp>>; (SPLIT_MAX - SPLIT_MIN + 1) as usize] =
        [const { std::sync::OnceLock::new() }; (SPLIT_MAX - SPLIT_MIN + 1) as usize];
    CLAMPS[(parts - SPLIT_MIN) as usize]
        .get_or_init(|| match make_parts(parts) {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(parts, error = %e, "no argument clamp: indirect execution dropped");
                None
            }
        })
        .as_ref()
}

/// The clamp's pipeline: one of our own that any run can make, for what
/// the host says of itself in a pipeline's cached blob
/// (`crate::pipeline::blobs`).
pub(crate) fn own_pipeline() -> Option<&'static ID3D12PipelineState> {
    clamp().map(|c| &c.pso)
}

fn make_parts(parts: u32) -> windows::core::Result<Clamp> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    make_from(device, &clamp_source(parts))
}

#[cfg(test)]
fn make_for(device: &ID3D12Device) -> windows::core::Result<Clamp> {
    make_from(device, &clamp_source(SPLIT))
}

/// The clamp compiled from `source`.
fn make_from(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("argument clamp: its shader did not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    let root = root_signature(device)?;
    // SAFETY: the blob's own bytes.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Clamp { root, pso })
    }
}

/// Constants b0 (six words), SRVs t0..t1, and UAVs u0..u1.
fn root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 6),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )
}

/// Minimum record byte stride for a supported PC indirect argument `kind`.
fn min_stride(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        2 | 10 => Some(12),
        _ => None,
    }
}

/// Check both the title's resource-relative offsets and the host offsets
/// after resolving aliases. Their buffer starts need not coincide.
pub(crate) fn aligned_offsets(src: u64, count: Option<u64>) -> bool {
    src.is_multiple_of(4) && count.is_none_or(|off| off.is_multiple_of(4))
}

/// Shared by ordinary indirect execution and the scratch passes.
fn record_bytes(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let min = min_stride(kind)?;
    if stride < min || !stride.is_multiple_of(4) || !aligned_offsets(src_offset, count_offset) {
        return None;
    }
    Some(u64::from(stride) * u64::from(records))
}

// Each scratch pass uses 32-bit byte offsets and dispatches a single
// row of groups with 64 threads each. Neither limit applies to the
// original argument buffer when the host executes it directly.
const RECORDS_PER_GROUP: u32 = 64;

fn validate_layout(
    spec: (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let bytes = record_bytes(spec, src_offset, count_offset)?;
    (bytes <= u64::from(u32::MAX) && spec.2.div_ceil(RECORDS_PER_GROUP) <= PART).then_some(bytes)
}

/// A title buffer before a shadow lookup can widen it to an alias or an
/// entire allocation. Offsets are relative to this particular resource.
#[derive(Clone, Copy)]
pub(crate) struct Buffer {
    pub base: u64,
    pub width: u64,
    pub offset: u64,
}

impl Buffer {
    fn address(self, len: u64) -> Option<u64> {
        if self.base == 0 || self.offset.checked_add(len)? > self.width {
            return None;
        }
        let at = self.base.checked_add(self.offset)?;
        at.checked_add(len)?;
        Some(at)
    }
}

pub(crate) struct Records {
    pub buffer_start: u64,
    pub address: u64,
    pub bytes: u64,
    pub counter: Option<u64>,
}

/// The GPU count may be written later. Validate the full maximum now,
/// even when a counter will limit execution to fewer records.
pub(crate) fn records(
    spec: (u32, u32, u32),
    arguments: Buffer,
    count: Option<Buffer>,
) -> Option<Records> {
    let bytes = record_bytes(spec, arguments.offset, count.map(|b| b.offset))?;
    Some(Records {
        buffer_start: arguments.base,
        address: arguments.address(bytes)?,
        bytes,
        counter: match count {
            Some(b) => Some(b.address(4)?),
            None => None,
        },
    })
}

/// Shared by the clamp and the host's spending diagnostics (rinsrevenge,
/// #904). Keep the work limit independent of the number of split records.
pub(crate) const BUDGET: u32 = 1 << 27;

/// FinalGather needs up to eight groups per 16x16 tile (four in checkerboard
/// mode). Six parts cover 49,151 full-rate tiles, including native 5120x2160.
/// Dynamic split chooses `2..=6` from the active render grid via
/// [`split_for_size`] so smaller resolutions avoid empty `ExecuteIndirect` tail
/// calls and extra scratch (adapted from vodka 30e05efba7, clancy a0f12ef74f,
/// Darner 8d56175828 #987, jaxe 82b5623879, GPL-3.0-or-later).
/// Under `diagnostics`, `FINAL_GATHER` requests above `SPLIT * PART` are
/// counted on the GPU in `budget[4]` (`host.rs` `GATHER_ASKED`).
pub(crate) const SPLIT_MIN: u32 = 2;
pub(crate) const SPLIT_MAX: u32 = 6;
pub(crate) const SPLIT: u32 = SPLIT_MAX;
pub(crate) const PART: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
pub(crate) const PART_BYTES: u64 = size_of::<D3D12_DISPATCH_ARGUMENTS>() as u64;
#[cfg(test)]
const SPLIT_BYTES: u64 = SPLIT as u64 * PART_BYTES;

/// Split count (`SPLIT_MIN..=SPLIT_MAX`) required for eight 16x16-tile groups
/// per tile across `width x height`: `2` ≤1440p, `3` 3440×1440, `4` 4K,
/// `6` 5K2K.
pub(crate) fn split_for_size(width: u32, height: u32) -> u32 {
    let tiles = width.div_ceil(16).saturating_mul(height.div_ceil(16));
    tiles.saturating_mul(8).div_ceil(PART).clamp(SPLIT_MIN, SPLIT_MAX)
}

/// Active split width for the current render resolution (defaults to
/// [`SPLIT_MAX`] when no upscaler dispatch has reported dimensions yet).
pub(crate) fn active_split() -> u32 {
    crate::dlss::dispatch_sizes().map_or(SPLIT_MAX, |[rw, rh, _, _]| split_for_size(rw, rh))
}

/// Split width for an indirect dispatch (`water_needs_split` accounts for
/// full-resolution output grids under upscaling).
pub(crate) fn split_parts(water_needs_split: bool) -> u32 {
    if water_needs_split {
        crate::dlss::dispatch_sizes()
            .map_or(SPLIT_MAX, |[rw, rh, ow, oh]| split_for_size(rw.max(ow), rh.max(oh)))
    } else {
        active_split()
    }
}

/// Whether `Bound::Unread` indirect dispatches should be split: only when
/// render pixels exceed 4,000,000 (overridable via `LARP_SPLIT_UNREAD=0|1`).
pub(crate) fn big_render() -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    if let Some(on) = *OVERRIDE.get_or_init(|| {
        let raw = std::env::var_os("LARP_SPLIT_UNREAD");
        match larp_core::switch::word_in(
            "LARP_SPLIT_UNREAD",
            raw.as_deref(),
            &["0", "off", "false", "no", "1", "on", "true", "yes"],
        ) {
            Some("0" | "off" | "false" | "no") => Some(false),
            Some("1" | "on" | "true" | "yes") => Some(true),
            _ => None,
        }
    }) {
        return on;
    }
    is_big_render(crate::dlss::dispatch_sizes().map(|[rw, rh, _, _]| (rw, rh)))
}

fn is_big_render(size: Option<(u32, u32)>) -> bool {
    size.is_some_and(|(w, h)| u64::from(w) * u64::from(h) > 4_000_000)
}

/// Records, in `list`, the non-destructive clamp of the record at `src` of
/// one dispatch that a program with a group base runs
/// (`larp_shader::emit::USER_GROUP_BASE`), from [`OVER`], a large unread
/// dispatch, or a large redirected full-resolution water resolve, into a
/// device-local scratch buffer ([`record_clamp_at`]). Each of the `parts`
/// (`SPLIT_MIN..=SPLIT_MAX`) consecutive records covers up to [`PART`] groups
/// in x, with unused records set to zero groups. Returns the buffer, its
/// starting offset, and the clamped part count.
pub(crate) fn bound_split(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    hash: &str,
    parts: u32,
) -> Option<(ID3D12Resource, u64, u32)> {
    let parts = parts.clamp(SPLIT_MIN, SPLIT_MAX);
    let spec = (2, PART_BYTES as u32, 1);
    validate_layout(spec, src.1, None)?;
    let (c, budget) = (clamp_for(parts)?, list.budget()?);
    let (dst, at) = list.indirect_slot(u64::from(parts) * PART_BYTES)?;
    clamp_into_at(list, c, (&dst, at), budget, src, None, spec, split_flags(hash))
        .then_some((dst, at, parts))
}

/// Bits of the clamp's `has_count`.
const IN_PARTS: u32 = 4;
/// Bit 6 in diagnostics builds. A zero mask compiles the probe out of HLSL.
const FINAL_GATHER: u32 = if cfg!(feature = "diagnostics") { 64 } else { 0 };
/// Compiles diagnostic `budget[1,2,5,6]` groupshared reductions, sync barrier,
/// and global UAV atomics out of HLSL in release builds.
const DIAGNOSTICS: u32 = if cfg!(feature = "diagnostics") { 1 } else { 0 };

fn split_flags(hash: &str) -> u32 {
    if FINAL_GATHER != 0 && matches!(hash, "2dc364df5d3278b8" | "940c2635dc1312f4") {
        IN_PARTS | FINAL_GATHER
    } else {
        IN_PARTS
    }
}

/// The check of a record executed as made ([`record_check`]).
#[cfg(feature = "diagnostics")]
const CHECK: u32 = 8;
/// Zero-GS `TOPO(19)` indirect `DRAW` expansion (`3 -> 6` vertices per rect).
const RECT_EXPAND_DRAW: u32 = 16;
/// Zero-GS `TOPO(19)` indirect `DRAW_INDEXED` -> packed 16-byte `DRAW` expansion.
const RECT_EXPAND_INDEXED: u32 = 32;

/// Scales a console `TOPO(19)` (`RECTANGLES`) vertex/index count or start offset
/// (3 vertices per rectangle) to a host `TRIANGLELIST` count (6 vertices per
/// rectangle, 2 triangles).
pub(crate) fn expand_rect_vertices(count: u32) -> u32 {
    (count / 3).saturating_mul(6)
}

/// Folds a console `TOPO(19)` indexed draw's signed `BaseVertexLocation` into
/// `StartIndexLocation` before scaling `3 -> 6` triangle-list vertices per
/// rectangle. Returns `None` if the combined offset is negative or would
/// overflow 32-bit `StartVertexLocation` scaling.
pub(crate) fn expand_rect_start(first: u32, base: i32) -> Option<u32> {
    let eff = i64::from(first).checked_add(i64::from(base))?;
    if !(0..0x8000_0000).contains(&eff) {
        return None;
    }
    Some(expand_rect_vertices(eff as u32))
}

/// Single global 256-byte device-local UAV buffer bound to root UAV 4
/// (`budget`) for clamp modes such as `RECT_EXPAND_*` that never read or write
/// the budget words, keeping a valid root UAV address without allocating a
/// per-list budget slot or recording zero/readback barriers.
fn dummy_budget() -> Option<u64> {
    struct Dummy(#[allow(dead_code)] ID3D12Resource, u64);
    // SAFETY: D3D12 buffer resources are free-threaded.
    unsafe impl Send for Dummy {}
    // SAFETY: as above.
    unsafe impl Sync for Dummy {}

    static DUMMY: std::sync::OnceLock<Option<Dummy>> = std::sync::OnceLock::new();
    DUMMY
        .get_or_init(|| {
            let buffer = host()?.uav_buffer(crate::hostmem::Pool::Bind, 256)?;
            crate::host::name(&buffer, || "indirect dummy budget".to_owned());
            // SAFETY: live device-local UAV buffer kept alive for the process.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            gpu.is_multiple_of(4).then_some(Dummy(buffer, gpu))
        })
        .as_ref()
        .map(|d| d.1)
}

/// Records, in `list`, a fast zero-GS compute pass that expands `TOPO(19)`
/// indirect `DRAW` (`kind == 0`) or `DRAW_INDEXED` (`kind == 1`) argument
/// records (`3 -> 6` vertices per rectangle) into device-local scratch memory
/// followed by [`crate::barriers::Wait::ClampAfter`]. Returns the scratch
/// buffer, byte offset, and resulting `DRAW` record stride.
pub(crate) fn expand_rect_draw(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    kind: u32,
    stride: u32,
    records: u32,
) -> Option<(ID3D12Resource, u64, u32)> {
    let (how, dst_stride) = match kind {
        0 => (RECT_EXPAND_DRAW, stride),
        1 => (RECT_EXPAND_INDEXED, 16),
        _ => return None,
    };
    let spec = (kind, stride, records);
    validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    if records == 0 {
        return Some((src.0.clone(), src.1, dst_stride));
    }
    // `RECT_EXPAND_*` returns before touching `budget`; bind the shared dummy
    // UAV so root UAV 4 stays valid without allocating or zeroing a list budget.
    let (c, budget) = (clamp()?, dummy_budget()?);
    let dst_bytes = u64::from(dst_stride).checked_mul(u64::from(records))?;
    let (dst, at) = list.indirect_slot(dst_bytes)?;
    clamp_into_at(list, c, (&dst, at), budget, src, count, spec, how).then_some((dst, at, dst_stride))
}

/// Why an indirect dispatch of a program with a group base is executed as
/// the title made it ([`bounded`]). Screen passes assume the tile grid fits
/// in [`PART`] groups. Larger grids (e.g. native 7680x4320) can exceed that
/// even with a wider FinalGather split.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Bound {
    /// The CPU writes the count and caps it: the batch cull's blocks
    /// (at most 17 and 1,024).
    Cpu = 0,
    /// The writer adds a fixed amount once per group of a dispatch of its
    /// own (the classified gathers, at most 9,180 at 2160p; the
    /// reconstruction, 1,170 at 1080p; the water simulation, 1,024).
    Writer = 1,
    /// The writer adds once per 16x16 tile (32,640 at padded 3840x2176).
    /// The separate packed lighting list also needs its X coordinate
    /// widened past 4096 render pixels (larp-ultrawide's tiles module).
    Screen = 2,
    /// No bound is read for it, and nothing read says its record can pass
    /// the limit (it is not one of [`OVER`]); a diagnostics build checks
    /// every such record ([`record_check`]).
    Unread = 3,
}

/// The programs whose indirect dispatches are executed in parts
/// ([`bound_split`]): by their writer's arithmetic the record can pass
/// [`PART`] groups in x at a render size the layer gives.
/// By hash, in order.
const OVER: &[&str] = &[
    "0ea6fac38d096770", // DenoiseShadowMaskLDSPacked: by content
    "1f1fbd86759b3da2", // ProjDecalReduceClassification_Scalarized: 129,600 at 2160p
    "2dc364df5d3278b8", // FinalGather_0_1_1_0: 115,200 at 1440p
    "34992f2b65a789a5", // TemporalResolve1_Alpha: 129,600 at 2160p
    "559d9f0184e15fe3", // TraceShadowRays_Checkerboard: by content
    "71883e40620a567a", // TemporalResolve2_Opaque_FrameStatistics: 129,600 at 2160p
    "940c2635dc1312f4", // FinalGather_1_1_1_0: 115,200 at 1440p
    "b96880482a17f632", // ProjDecalReduceClassification_Vectorized
    "c4183d3cbee28e8e", // ProjDecalResolve_Vectorized
    "cad2edef5ecea3ba", // Transmission: 129,600 at 2160p
    "e4a9f58e3acfcf7b", // ProjDecalResolve_Scalarized
];

/// The programs whose record's bound is read ([`Bound`]), by hash, in
/// order.
const BOUNDED: &[(&str, Bound)] = &[
    ("0184869d6e47e5fa", Bound::Writer), // Gather_Classified_8
    ("037ba4fa5aecbf89", Bound::Writer), // Gather_Classified_15
    ("06796b9a23b4a7b1", Bound::Writer), // GatherRaymarchedLocalLightsClassified13
    ("0a4eca09cad151c0", Bound::Writer), // Gather_Classified_31
    ("0d6e8ac93ccea91b", Bound::Writer), // GatherRaymarchedLocalLightsClassified6
    ("13f18b271bfdaca6", Bound::Writer), // GatherRaymarchedLocalLightsClassified28
    ("1ac5f63486c4698b", Bound::Writer), // GatherRaymarchedLocalLightsClassified30
    ("20ab5ea44cad8dca", Bound::Writer), // GatherRaymarchedLocalLightsClassified3
    ("26cf79a814c4a7c8", Bound::Writer), // Gather_Classified_25
    ("2854b7f2e22168ed", Bound::Screen), // NearPlaneTileClassificationSingleRender_UseEarlyOut
    ("2862e80ae0bfbd1f", Bound::Writer), // Gather_Classified_5
    ("2d1a812e23c2b70f", Bound::Writer), // GatherRaymarchedLocalLightsClassified11
    ("2dc1a06791036e46", Bound::Writer), // GatherRaymarchedLocalLightsClassified8
    ("374e035a642e7955", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck_UseEarlyOut
    ("38c735dff962d023", Bound::Writer), // Sweep
    ("3b471c122be79b3e", Bound::Cpu), // BatchCullMeshlets
    ("481d8caa494c661c", Bound::Writer), // Gather_Classified_22
    ("4a88a9732b2f30c4", Bound::Writer), // GatherRaymarchedLocalLightsClassified10
    ("4c97c2ac777ebc3c", Bound::Writer), // GatherRaymarchedLocalLightsClassified5
    ("4c9cd93d98b9347f", Bound::Writer), // GatherRaymarchedLocalLightsClassified15
    ("4fed4bf6248dbea2", Bound::Writer), // GatherRaymarchedLocalLightsClassified29
    ("542917a7b1af4dcd", Bound::Writer), // GatherRaymarchedLocalLightsClassified21
    ("5b919f378a79b1a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified19
    ("5d31643ffcd84085", Bound::Writer), // Gather_Classified_27
    ("5d6ccbb896943e8f", Bound::Screen), // NearPlaneTileClassificationSingleRender
    ("5e197ce95da2d6ad", Bound::Writer), // GatherRaymarchedLocalLightsClassified22
    ("63381c3250b287fa", Bound::Screen), // SpatialFilter_Std
    ("6697dff15287e544", Bound::Writer), // GatherRaymarchedLocalLightsClassified16
    ("6f47c21364591991", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck
    ("7398df71d31fc190", Bound::Writer), // GatherRaymarchedLocalLightsClassified4
    ("756fa3f4e4b4e935", Bound::Writer), // Gather_Classified_29
    ("764ca63daec9c616", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows
    ("776d835da5ffa646", Bound::Writer), // Gather_Classified_18
    ("782e8e19cfa21ce1", Bound::Writer), // GatherRaymarchedLocalLightsClassified12
    ("7a071f906f98311b", Bound::Writer), // GatherRaymarchedLocalLightsClassified20
    ("7c1419b5888b6d38", Bound::Writer), // Gather_Classified_4
    ("7cd148448c6f5f5e", Bound::Screen), // ClearTileSingleRender
    ("84eafa50504bc9ef", Bound::Writer), // Gather_Classified_16
    ("85f8e9aba7fde2a6", Bound::Writer), // Gather_Classified_20
    ("87df99711607dd60", Bound::Writer), // Gather_Classified_19
    ("8a7b68076089f7a8", Bound::Writer), // Gather_Classified_17
    ("8bbcbda6008eaa37", Bound::Writer), // Gather_Classified_2
    ("8d0899ce5fcf72a7", Bound::Writer), // GatherRaymarchedLocalLightsClassified9
    ("90f66a7ce8cd6085", Bound::Writer), // Gather_Classified_7
    ("9146291b38ea9ce1", Bound::Cpu), // BatchCullInitArgs
    ("915ed81ea580a276", Bound::Writer), // Gather_Classified_3
    ("919bafe017d59512", Bound::Writer), // Gather_Classified_11
    ("95233550c259a69e", Bound::Writer), // GatherRaymarchedLocalLightsClassified31
    ("962a7cfc5520cf4f", Bound::Writer), // GatherRaymarchedLocalLightsClassified7
    ("982f3cccd5c04294", Bound::Writer), // ReconstructRaymarchClassifiedNoAlpha
    ("9c15f00bc28065f6", Bound::Writer), // GatherRaymarchedLocalLightsClassified0
    ("9c6637ef8c1f1d96", Bound::Writer), // Gather_Classified_13
    ("a76402b7158613cf", Bound::Writer), // Gather_Classified_23
    ("a9983f75e1e974a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified14
    ("aa1b3f9d32f16240", Bound::Screen), // FillTileSingleRender
    ("ab8bd5a9904baf76", Bound::Writer), // GatherRaymarchedLocalLightsClassified2
    ("b3077d23eaff71b8", Bound::Writer), // Gather_Classified_14
    ("b461734931c923ed", Bound::Writer), // GatherRaymarchedLocalLightsClassified18
    ("b4939788e50c1ed7", Bound::Writer), // Gather_Classified_12
    ("b90ad53ea8b086b0", Bound::Writer), // GatherRaymarchedLocalLightsClassified26
    ("bba90b2f0ff2eada", Bound::Writer), // Gather_Classified_9
    ("bc6ca78d5425c179", Bound::Writer), // Gather_Classified_1
    ("c33149466b5352ed", Bound::Writer), // Gather_Classified_28
    ("c5c4a7e31b5aa399", Bound::Writer), // GatherRaymarchedLocalLightsClassified27
    ("c7feccae4e01e454", Bound::Writer), // Gather_Classified_0
    ("ce30cb330ef34306", Bound::Writer), // Gather_Classified_10
    ("d1934235b4c1a802", Bound::Writer), // GatherRaymarchedLocalLightsClassified17
    ("d6328cc01ebc6026", Bound::Screen), // FillTileSingleRender_BoundsCheck
    ("d650520811a54b13", Bound::Screen), // ClearTileSingleRender_BoundsCheck
    ("d9978c76c746d809", Bound::Writer), // ReconstructRaymarchClassifiedFull
    ("dafaedf3b3cf3c09", Bound::Writer), // GatherRaymarchedLocalLightsClassified1
    ("db18772fff8e2c62", Bound::Writer), // Gather_Classified_21
    ("dd1a1a8167ae636e", Bound::Writer), // Gather_Classified_24
    ("df3aef23e6df0b24", Bound::Writer), // Gather_Classified_6
    ("e1efefa86dc88889", Bound::Writer), // ComputeTimestep
    ("e5008781a83e9e6d", Bound::Writer), // Gather_Classified_26
    ("e510f34f4e2abadb", Bound::Writer), // GatherRaymarchedLocalLightsClassified23
    ("e71c92f2a86c8760", Bound::Writer), // GatherRaymarchedLocalLightsClassified24
    ("e8dae012dd07a9ba", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows_Prev
    ("ede59e0c382bd4d9", Bound::Writer), // Gather_Classified_30
    ("fb251bdc3c450bd3", Bound::Writer), // GatherRaymarchedLocalLightsClassified25
    ("fc5e66f8f873d3bb", Bound::Cpu), // BatchCullMeshlets_Prev
    ("ff6fdf23ce0b9048", Bound::Screen), // SpatialFilter
];

/// RT lighting dispatches that normally bypass the clamp. Adapted from
/// shadow9owo's iceboerg00/larp-amd#873 (82e580c). Keep sorted by hash.
const GUARDED: &[&str] = &[
    "08e50a381bf0a55d", // RaytraceVBuffer_RayBinning_ShaderBinning_Shared
    "0f9382de73901605", // ScreenProbes_TraceRays_BVH_Shared_ShaderBinning
    "0fa0a1fcb90a8d21", // RaytraceVBuffer_ShaderBinning
    "117143a278e9a631", // ScreenSpaceBentConesCheckerboard
    "306e8053bb5c7b83", // ScreenProbes_TraceRays_RayBinning_BVH_Shared_ShaderBinning_WithFar
    "3592426e3e9142d8", // Primary_GatherVBuffer_WithFar
    "36f04a4ed0ad1d9b", // GatherAlphaVBuffer_WithFar
    "381ef16494cc782d", // RaytraceVBuffer_ShaderBinning_WithFar
    "3adb6fc86da11a5b", // ScreenProbes_TraceRays_RayBinning_BVH_Shared_ShaderBinning
    "3d121c93c7f9a057", // GatherAlphaVBuffer
    "41d9434155880e8a", // RaytraceVBuffer_RayBinning_ShaderBinning_Mixed
    "6d7fe7745ab9c6d8", // RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar
    "8e5d070d8d4793ea", // RaytraceVBuffer_RayBinning_ShaderBinning_Shared_WithFar
    "9ac4b1d124bf5473", // ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning
    "a74a0746279f960d", // IrradianceCache_GatherVBuffer
    "aeb93e0888250bd3", // Primary_GatherVBuffer
    "b58eb3ca6ee46427", // IrradianceCache_GatherVBuffer_WithFar
    "ca91c1392fd098a4", // ScreenProbes_TraceRays_BVH_Shared_ShaderBinning_WithFar
    "d5f6125b52723fc9", // ScreenProbes_TraceRays_BVH_Mixed_ShaderBinning_WithFar
    "f22a76fcb967ee59", // ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar
    "f76abe011ea678b3", // ScreenProbes_TraceRays_BVH_Mixed_ShaderBinning
];

pub(crate) fn guard_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_GUARD_RT_DISPATCH").is_ok_and(|s| s.trim() == "1"))
}

/// Only apply to known lighting programs, never to all compute dispatches.
pub(crate) fn guarded(hash: &str) -> bool {
    GUARDED.binary_search(&hash).is_ok()
}

/// Copy the active records into list-owned scratch space. Preserve the
/// caller's count buffer and stride, and reuse the existing GPU budget.
pub(crate) fn bound_guarded(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    stride: u32,
    records: u32,
    count: Option<(&ID3D12Resource, u64)>,
) -> Option<(ID3D12Resource, u64)> {
    let spec = (2, stride, records);
    let bytes = validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    let (c, budget) = (clamp()?, list.budget()?);
    let (dst, at) = list.indirect_slot(bytes)?;
    clamp_into_at(list, c, (&dst, at), budget, src, count, spec, 0).then_some((dst, at))
}

/// Whether `hash` is a screen-grid shader from [`OVER`] whose worst-case group
/// count provably fits within [`PART`] (65,535) at the given active
/// `(render_w, render_h)` and `(output_w, output_h)` dimensions.
///
/// - `FinalGather_{0,1}_1_1_0` (`2dc364df5d3278b8`, `940c2635dc1312f4`): at most
///   `tiles(rw, rh) * 8` groups (`<= 65,280 <= 65,535` at `<= 1920x1080`).
/// - 8x8-tile passes (`ProjDecal*`, `TemporalResolve*`, `Transmission`): at most
///   `tiles(max(rw, ow), max(rh, oh)) * 4` groups (`<= 32,640 <= 65,535` at `<= 1920x1080`).
/// - Content-dependent passes (`DenoiseShadowMaskLDSPacked`,
///   `TraceShadowRays_Checkerboard`) are never exempt.
pub(crate) fn fits_single_part(hash: &str, render: (u32, u32), output: (u32, u32)) -> bool {
    let tiles_of = |w: u32, h: u32| w.div_ceil(16).saturating_mul(h.div_ceil(16));
    match hash {
        // FinalGather_0_1_1_0 / FinalGather_1_1_1_0: <= 8 groups per 16x16 render tile.
        "2dc364df5d3278b8" | "940c2635dc1312f4" => {
            let (rw, rh) = render;
            rw > 0 && rh > 0 && rw <= 1920 && rh <= 1080 && tiles_of(rw, rh).saturating_mul(8) <= PART
        }
        // 4 groups per 16x16 tile (1 group per 8x8 tile; bounded against max(render, output)).
        "1f1fbd86759b3da2"
        | "34992f2b65a789a5"
        | "71883e40620a567a"
        | "b96880482a17f632"
        | "c4183d3cbee28e8e"
        | "cad2edef5ecea3ba"
        | "e4a9f58e3acfcf7b" => {
            let (w, h) = (render.0.max(output.0), render.1.max(output.1));
            w > 0 && h > 0 && w <= 1920 && h <= 1080 && tiles_of(w, h).saturating_mul(4) <= PART
        }
        _ => false,
    }
}

/// Whether `hash` can safely skip `parts` split clamping at the current active
/// render/output grid (`<= 1920x1080` and `max_groups <= PART`). Always false
/// when `LARP_FORCE_SPLIT=1` or when active dimensions are not yet known.
pub(crate) fn skip_split_for_active_grid(hash: &str) -> bool {
    static FORCE_SPLIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *FORCE_SPLIT.get_or_init(|| {
        std::env::var("LARP_FORCE_SPLIT")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
    }) {
        return false;
    }
    crate::dlss::dispatch_sizes()
        .is_some_and(|[rw, rh, ow, oh]| fits_single_part(hash, (rw, rh), (ow, oh)))
}

/// Whether an indirect dispatch of program `hash` is executed as the title
/// made it, and why: every program but those of [`OVER`].
pub(crate) fn bounded(hash: &str) -> Option<Bound> {
    if OVER.binary_search(&hash).is_ok() {
        return None;
    }
    Some(BOUNDED.binary_search_by(|(h, _)| (*h).cmp(hash)).map_or(Bound::Unread, |i| BOUNDED[i].1))
}

/// Diagnostics: in `list`, before the execution of the record at `src` of a
/// program [`bounded`] exempts, one group of the clamp's pipeline that reads
/// the record and notes in the list's budget words whether a dimension
/// passes [`PART`] (word 7) and the largest x (word 8). It writes no record
/// and charges no budget: no barrier after it. The title's barrier that
/// orders the clamp's read of a record (`crate::barriers` `Read::widen`)
/// orders it. Replaces the list's compute root signature and pipeline
/// (callers bind theirs after). False, with nothing recorded, if the
/// record or the clamp is not there.
#[cfg(feature = "diagnostics")]
pub(crate) fn record_check(list: &HostList, (src, src_offset): (&ID3D12Resource, u64), tag: u32) -> bool {
    let Some(bytes) = validate_layout((2, 12, 1), src_offset, None) else { return false };
    let (Some(c), Some(budget)) = (clamp(), list.budget()) else { return false };
    // SAFETY: a live D3D12 buffer resource.
    let base = unsafe { src.GetGPUVirtualAddress() };
    let (src_gpu, args_offset) = match src_offset.checked_add(bytes).filter(|&end| end <= u64::from(u32::MAX)) {
        Some(_) => (base, src_offset as u32),
        None => (base + src_offset, 0),
    };
    if !src_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    list.note_op(|| "check (ours, the group counts of a record executed as made by its count's bound)".to_owned());
    let constants = [2u32, 12, 1, args_offset, CHECK, tag];
    list.note_gpu_work();
    // SAFETY: an open list; our root signature and pipeline; the record's
    // buffer and the list's budget words, live. Nothing is written but the
    // budget's words 7 and 8, by atomics.
    unsafe {
        let l = &list.list;
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRootUnorderedAccessView(4, budget);
        l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, src_gpu);
        // Not written in the check mode.
        l.SetComputeRootUnorderedAccessView(3, budget);
        l.Dispatch(1, 1, 1);
    }
    true
}

/// Diagnostics, from the budget words of a list's last run (word 7: exempt
/// records that asked more than [`PART`] groups in a dimension; word 8: the
/// largest x one asked; word 9: the tag of a program one of them was of,
/// its hash's first eight digits), since the last report.
#[cfg(feature = "diagnostics")]
pub(crate) static EXEMPT_ASKED: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The clamp into `list`'s scratch buffer `dst` from `at` bytes on, a place
/// no earlier clamp of the recording wrote (`HostList::indirect_slot`):
/// the scratch stays common, nothing orders the clamp's write after earlier
/// work (the title's barrier, widened, orders the record it reads), and one
/// global barrier orders it before the fetch.
#[allow(clippy::too_many_arguments)]
fn clamp_into_at(
    list: &HostList,
    c: &Clamp,
    (dst, at): (&ID3D12Resource, u64),
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    how: u32,
) -> bool {
    let recorded = record_clamp_at(c, &list.list, (dst, at), budget, src, count, spec, how);
    if recorded {
        list.note_gpu_work();
        crate::barriers::clamp_after(list, dst);
    }
    recorded
}

/// Records the clamp, the records written from `dst_at` bytes into `dst`,
/// with no barrier and no transition ([`record_passes`]). `how`:
/// [`IN_PARTS`], one dispatch in parts ([`bound_split`]); 0, not. False,
/// with nothing recorded, if the layout or the addresses do not fit the
/// clamp.
#[allow(clippy::too_many_arguments)]
fn record_clamp_at(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, dst_at): (&ID3D12Resource, u64),
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    how: u32,
) -> bool {
    let Some(bytes) = validate_layout(
        (kind, stride, records),
        src_offset,
        count.map(|(_, off)| off),
    ) else {
        return false;
    };
    // SAFETY: live D3D12 buffer resources.
    let (src_base, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress() + dst_at) };
    if !src_base.is_multiple_of(4) || !dst_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    let (src_gpu, args_offset) = match src_offset
        .checked_add(bytes)
        .filter(|&end| end <= u64::from(u32::MAX))
    {
        Some(_) => (src_base, src_offset as u32),
        None => {
            let Some(rebased) = src_base.checked_add(src_offset) else {
                return false;
            };
            (rebased, 0)
        }
    };
    let (count_gpu, has_count, count_offset) = match count {
        Some((buf, off)) => {
            // SAFETY: a live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            if !base.is_multiple_of(4) {
                return false;
            }
            match off.checked_add(4).filter(|&end| end <= u64::from(u32::MAX)) {
                Some(_) => (base, 1u32, off as u32),
                None => {
                    let Some(rebased) = base.checked_add(off) else {
                        return false;
                    };
                    (rebased, 1u32, 0u32)
                }
            }
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let constants = [kind, stride, records, args_offset, has_count | how, count_offset];
    record_passes(c, l, budget, &[(src_gpu, count_gpu, dst_gpu, constants, records)]);
    true
}

/// One pass of the clamp: the source, count (or table) and destination
/// GPU addresses, its constants, and its records.
type Pass = (u64, u64, u64, [u32; 6], u32);

/// Records `passes` into `l`, the passes alone (the caller orders them,
/// [`clamp_into_at`]).
fn record_passes(c: &Clamp, l: &ID3D12GraphicsCommandList, budget: u64, passes: &[Pass]) {
    // Diagnostics: counted.
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, scratch destination, and budget buffers. `src` and `count` stay
    // in `COMMON` / `GENERIC_READ` via implicit buffer promotion, and the
    // scratch destination stays `COMMON`, as the host copies do.
    unsafe {
        let mut bound = false;
        for &(src_gpu, count_gpu, dst_gpu, constants, records) in passes {
            if records == 0 {
                continue;
            }
            if !bound {
                l.SetComputeRootSignature(&c.root);
                l.SetPipelineState(&c.pso);
                l.SetComputeRootUnorderedAccessView(4, budget);
                bound = true;
            }
            l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.Dispatch(records.div_ceil(RECORDS_PER_GROUP), 1, 1);
        }
    }
}

#[cfg(test)]
mod guarded_tests {
    use super::*;

    #[test]
    fn guarded_is_sorted_and_unique() {
        assert!(GUARDED.windows(2).all(|w| w[0] < w[1]), "GUARDED must be sorted for its binary search");
    }

    #[test]
    fn every_guarded_program_is_found() {
        assert!(guarded("3592426e3e9142d8"));
        assert!(guarded("b58eb3ca6ee46427"));
        for h in GUARDED {
            assert!(guarded(h), "{h}");
        }
        assert!(!guarded("0000000000000000"));
    }

    #[test]
    fn indirect_records_use_the_supplied_buffers_even_with_wider_aliases() {
        let args = Buffer { base: 0x10000, width: 76, offset: 64 };
        let count = Buffer { base: 0x20000, width: 8, offset: 4 };
        for kind in [2, 10] {
            let spec = (kind, 12, 1);
            let r = records(spec, args, Some(count)).unwrap();
            assert_eq!((r.address, r.bytes, r.counter), (0x10040, 12, Some(0x20004)));
            assert!(records(spec, Buffer { width: 75, ..args }, None).is_none());
            assert!(records(spec, Buffer { offset: 62, ..args }, None).is_none());
            assert!(records(spec, args, Some(Buffer { width: 7, ..count })).is_none());
            assert!(records(spec, args, Some(Buffer { offset: 2, ..count })).is_none());
            assert!(records((kind, 12, 2), args, Some(count)).is_none());
        }
        let end = Buffer { base: 0x2000, width: 16, offset: 16 };
        assert!(records((0, 16, 1), end, None).is_none());
        let empty = records((0, 16, 0), end, None).unwrap();
        assert_eq!((empty.address, empty.bytes), (0x2010, 0));
        assert!(records((0, 16, 0), Buffer { offset: 20, ..end }, None).is_none());
    }

    #[test]
    fn indirect_records_check_both_ends_and_preserve_64_bit_ranges() {
        let args = Buffer { base: 4096, width: u64::MAX, offset: 0 };
        let spec = (1, 24, 2);
        assert_eq!(records(spec, args, None).unwrap().bytes, 48);
        assert!(records((1, 16, 1), args, None).is_none());
        assert!(records((1, 21, 1), args, None).is_none());
        assert!(records(spec, Buffer { offset: u64::MAX - 3, ..args }, None).is_none());
        assert!(records(spec, Buffer { base: u64::MAX - 15, ..args }, None).is_none());
        assert!(records(spec, Buffer { base: u64::MAX - 15, offset: 16, ..args }, None).is_none());
        assert!(records(spec, args, Some(Buffer { base: u64::MAX - 3, ..args })).is_none());
        let big = (2, 16, 1 << 28);
        assert_eq!(records(big, args, None).unwrap().bytes, 1 << 32);
        assert_eq!(validate_layout(big, 0, None), None);
    }

    #[test]
    fn indirect_host_offsets_and_scratch_dispatch_must_fit() {
        assert!(aligned_offsets(0, Some(4)));
        assert!(!aligned_offsets(2, Some(4)));
        assert!(!aligned_offsets(4, Some(2)));
        let limit = PART * RECORDS_PER_GROUP;
        assert_eq!(validate_layout((2, 12, limit), 0, None), Some(u64::from(limit) * 12));
        assert_eq!(validate_layout((2, 12, limit + 1), 0, None), None);
        assert!(record_bytes((2, 12, limit + 1), 0, None).is_some());
    }

    #[test]
    fn guarded_dispatch_layout_preserves_padding_and_checks_offsets() {
        assert_eq!(validate_layout((2, 12, 1), 0, None), Some(12));
        assert_eq!(validate_layout((2, 16, 3), 4, Some(8)), Some(48));
        assert_eq!(validate_layout((2, 8, 1), 0, None), None);
        assert_eq!(validate_layout((2, 12, 1), 0, Some(2)), None);
        assert_eq!(validate_layout((2, 16, u32::MAX), 0, None), None);
    }

    #[test]
    fn guarded_programs_otherwise_run_unclamped() {
        // The guard matters only where `bounded` would run the record as made.
        for h in GUARDED {
            assert!(bounded(h).is_some(), "{h} is already executed in parts");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_final_gathers_split_through_native_4k() {
        assert!(OVER.windows(2).all(|pair| pair[0] < pair[1]));
        for hash in ["2dc364df5d3278b8", "940c2635dc1312f4"] {
            assert_eq!(bounded(hash), None, "{hash}");
            assert_eq!(split_flags(hash), IN_PARTS | FINAL_GATHER);
        }
        for hash in OVER {
            if !matches!(*hash, "2dc364df5d3278b8" | "940c2635dc1312f4") {
                assert_eq!(split_flags(hash), IN_PARTS);
            }
        }
        for (width, height, parts) in [
            (2560u32, 1440u32, 2),
            (2400, 1728, 2),
            (2480, 1792, 3),
            (2560, 1856, 3),
            (2960, 1664, 3),
            (3440, 1440, 3),
            (2960, 2144, 4),
            (5120, 1440, 4),
            (3840, 2160, 4),
            (3840, 2176, 4), // padded to 136 tile rows
            (5120, 2160, 6),
            (5120, 2176, 6),
        ] {
            let groups = width.div_ceil(16) * height.div_ceil(16) * 8;
            assert_eq!(groups.div_ceil(PART), parts, "{width}x{height}");
            assert_eq!(split_for_size(width, height), parts, "{width}x{height}");
            assert!(groups <= SPLIT * PART, "{width}x{height}");
        }
    }

    // #904 (rinsrevenge): check the proposed eight parts against actual
    // render grids. A display resolution alone does not give the group count.
    #[test]
    fn final_gather_capacity_depends_on_render_grid_and_checkerboarding() {
        const BASE_SPLIT: u32 = 4;
        for (width, height, parts) in [
            (5120u32, 1440u32, 4), // 7680x2160 at 2/3 scale (#508)
            (3840, 2400, 5),
            (5120, 2160, 6),
            (7680, 2160, 8),
            (7680, 2176, 8), // padded to 136 rows
            (7680, 4320, 16),
        ] {
            let tiles = width.div_ceil(16) * height.div_ceil(16);
            assert_eq!((tiles * 8).div_ceil(PART), parts, "{width}x{height}");
            // At four groups per tile, even the padded 32:9 grid fits
            // the 4-part split wherever the unsplit one-group tile passes fit.
            assert_eq!(tiles <= PART, parts <= 8);
            assert_eq!(tiles * 4 <= BASE_SPLIT * PART, parts <= 8);
        }
    }

    #[test]
    fn dynamic_split_bounds_and_big_render_threshold() {
        assert_eq!(SPLIT_MIN, 2);
        assert_eq!(SPLIT_MAX, 6);
        assert_eq!(split_for_size(0, 0), 2);
        assert_eq!(split_for_size(1280, 720), 2);
        assert_eq!(split_for_size(1920, 1080), 2);
        assert_eq!(split_for_size(2560, 1440), 2);
        assert_eq!(split_for_size(3440, 1440), 3);
        assert_eq!(split_for_size(3840, 2160), 4);
        assert_eq!(split_for_size(5120, 2160), 6);
        assert_eq!(split_for_size(7680, 4320), 6);
        assert!(!is_big_render(None));
        assert!(!is_big_render(Some((1920, 1080))));
        assert!(!is_big_render(Some((2560, 1440))));
        assert!(!is_big_render(Some((2000, 2000))));
        assert!(is_big_render(Some((2001, 2000))));
        assert!(is_big_render(Some((3440, 1440))));
        assert!(is_big_render(Some((3840, 2160))));

        // FinalGather and 8x8-tile OVER passes provably fit in one PART (65,535) at <= 1920x1080.
        for hash in ["2dc364df5d3278b8", "940c2635dc1312f4"] {
            assert!(fits_single_part(hash, (1280, 720), (1920, 1080)), "{hash} 720p");
            assert!(fits_single_part(hash, (1920, 1080), (1920, 1080)), "{hash} 1080p");
            assert!(!fits_single_part(hash, (1920, 1200), (1920, 1200)), "{hash} 1200p");
            assert!(!fits_single_part(hash, (2560, 1440), (2560, 1440)), "{hash} 1440p");
            assert!(!fits_single_part(hash, (0, 0), (1920, 1080)), "{hash} zero");
        }
        assert!(fits_single_part("cad2edef5ecea3ba", (1280, 720), (1920, 1080)));
        assert!(!fits_single_part("cad2edef5ecea3ba", (1280, 720), (2560, 1440)));
        // Content-dependent OVER passes are never exempt from splitting.
        for hash in ["0ea6fac38d096770", "559d9f0184e15fe3"] {
            assert!(!fits_single_part(hash, (1280, 720), (1920, 1080)), "{hash}");
        }
    }

    #[test]
    fn split_records_fit_the_host_signature_and_scratch() {
        assert_eq!(PART, 65_535);
        assert_eq!(SPLIT_BYTES, 72);
        assert_eq!(BUDGET, 1 << 27);
        let source4 = clamp_source(4);
        assert!(source4.contains("static const uint SPLIT = 4u;"));
        assert!(source4.contains("static const uint GROUPS = 1u << 20;"));
        assert!(source4.contains(&format!("static const uint BUDGET = {BUDGET}u;")));
        assert!(source4.contains("cost = split ? 0u : g.x * g.y * g.z * 64u;"));
        assert_eq!(4 * PART_BYTES, 48);
        assert_eq!(4 * PART / 8, 32_767);
        assert_eq!(validate_layout((2, PART_BYTES as u32, 4), 0, None), Some(48));
        let source = clamp_source(SPLIT);
        assert!(source.contains(&format!("static const uint SPLIT = {SPLIT}u;")));
        assert!(source.contains("static const uint GROUPS = 1u << 20;"));
        assert!(source.contains(&format!("static const uint BUDGET = {BUDGET}u;")));
        assert_eq!(SPLIT * PART, 393_210);
        assert_eq!(SPLIT * PART / 8, 49_151);
        assert_eq!(Some(PART_BYTES as u32), min_stride(2));
        assert_eq!(validate_layout((2, PART_BYTES as u32, SPLIT), 0, None), Some(SPLIT_BYTES));
        assert_eq!(SPLIT_BYTES, size_of::<[[u32; 3]; SPLIT as usize]>() as u64);
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires a physical AMD D3D12 adapter"]
    fn amd_hardware_clamp_readback() -> windows::core::Result<()> {
        let device = crate::host::amd_test_device()?;
        let (records, words) = amd_readback::<{ SPLIT as usize }>(&device, 345_600, 0)?;
        assert_eq!(records, [PART, PART, PART, PART, PART, 17_925].map(|x| [x, 1, 1]));
        assert_eq!(words[0], 0);
        assert_eq!(words[5], 0);

        let (records, words) = amd_readback::<4>(&device, 2 * PART + 7, 0)?;
        assert_eq!(records, [[PART, 1, 1], [PART, 1, 1], [7, 1, 1], [0, 1, 1]]);
        assert_eq!(words[0], 0);

        let (records, words) = amd_readback::<4>(&device, 230_400, 0)?;
        assert_eq!(records, [PART, PART, PART, 33_795].map(|x| [x, 1, 1]));
        assert_eq!(words[0], 0);
        assert_eq!(words[5], 0);

        // Compare the same 480 x 136 full-rate request with #904's eight
        // parts, on isolated buffers only. Never execute the generated work.
        let groups = 480 * 136 * 8;
        let (records, words) = amd_readback::<4>(&device, groups, 0)?;
        assert_eq!(records, [PART, 0, 0, 0].map(|x| [x, 1, 1]));
        assert_eq!(words[0], 0);
        assert_eq!(words[5], 1);

        let cost = groups * 64;
        let (records, words) = amd_readback::<8>(&device, groups, BUDGET - cost)?;
        assert_eq!(records, [PART, PART, PART, PART, PART, PART, PART, 63_495].map(|x| [x, 1, 1]));
        assert_eq!(words[0], BUDGET - cost);
        assert_eq!(words[5], 0);

        let (records, words) = amd_readback::<8>(&device, groups, BUDGET - cost + 1)?;
        assert_eq!(records, [PART, PART, PART, PART, PART, PART, PART, 63_495].map(|x| [x, 1, 1]));
        assert_eq!(words[0], BUDGET - cost + 1);
        assert_eq!(words[5], 0);
        Ok(())
    }

    #[cfg(windows)]
    fn amd_readback<const N: usize>(
        device: &ID3D12Device,
        groups: u32,
        spent: u32,
    ) -> windows::core::Result<([[u32; 3]; N], [u32; 10])> {
        use crate::host::transition;
        use std::time::{Duration, Instant};
        use windows::core::Interface;

        let clamp = if N == SPLIT as usize {
            make_for(device)?
        } else {
            make_from(device, &clamp_source(N as u32))?
        };
        let split_bytes = N as u64 * PART_BYTES;
        // Only four tiny committed buffers. No global host, pools, or presentation.
        let buffer = |kind, bytes, state| -> windows::core::Result<ID3D12Resource> {
            let mut desc = crate::poolheap::buffer_desc(bytes);
            if kind != D3D12_HEAP_TYPE_DEFAULT {
                desc.Flags = D3D12_RESOURCE_FLAG_NONE;
            }
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let mut resource = None;
            // SAFETY: the heap, buffer description and out pointer live through creation.
            unsafe {
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut resource,
                )?
            };
            resource.ok_or_else(windows::core::Error::empty)
        };
        const BUDGET_BYTES: u64 = 10 * 4;
        let upload = buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            PART_BYTES + BUDGET_BYTES,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        let budget = buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            BUDGET_BYTES,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;
        let dst = buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            split_bytes,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let back = buffer(
            D3D12_HEAP_TYPE_READBACK,
            split_bytes + BUDGET_BYTES,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
        // SAFETY: the upload holds one argument and ten initialized budget words.
        // All resources stay alive through submission and fence completion.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            upload.Map(0, Some(&D3D12_RANGE::default()), Some(&mut ptr))?;
            ptr.cast::<[u32; 3]>().write_unaligned([groups, 1, 1]);
            let mut initial = [0u32; 10];
            initial[0] = spent;
            ptr.cast::<u8>().add(PART_BYTES as usize).cast::<[u32; 10]>().write_unaligned(initial);
            upload.Unmap(0, None);

            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: direct,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(direct)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, direct, &allocator, None)?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            list.CopyBufferRegion(&budget, 0, &upload, PART_BYTES, BUDGET_BYTES);
            list.ResourceBarrier(&[transition(&budget, D3D12_RESOURCE_STATE_COPY_DEST, uav)]);
            // One clamp group only. The generated indirect records are never executed.
            assert!(record_clamp_at(
                &clamp,
                &list,
                (&dst, 0),
                budget.GetGPUVirtualAddress(),
                (&upload, 0),
                None,
                (2, PART_BYTES as u32, 1),
                split_flags("2dc364df5d3278b8")
            ));
            list.ResourceBarrier(&[
                transition(&dst, uav, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&budget, uav, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            list.CopyBufferRegion(&back, 0, &dst, 0, split_bytes);
            list.CopyBufferRegion(&back, split_bytes, &budget, 0, BUDGET_BYTES);
            list.Close()?;
            queue.ExecuteCommandLists(&[Some(list.cast()?)]);
            queue.Signal(&fence, 1)?;
            let start = Instant::now();
            while fence.GetCompletedValue() < 1 {
                assert!(
                    start.elapsed() < Duration::from_secs(10),
                    "AMD clamp fence timed out"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            device.GetDeviceRemovedReason()?;

            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&mut mapped))?;
            let records = mapped.cast::<[[u32; 3]; N]>().read_unaligned();
            let words = mapped
                .cast::<u8>()
                .add(split_bytes as usize)
                .cast::<[u32; 10]>()
                .read_unaligned();
            back.Unmap(0, Some(&D3D12_RANGE::default()));
            eprintln!("AMD clamp readback parts={N} groups={groups} spent={spent}: {records:?}, budget {words:?}");
            let probe = cfg!(feature = "diagnostics");
            assert_eq!(words[3], if probe { groups } else { 0 });
            assert_eq!(words[4], u32::from(probe && groups > N as u32 * PART));
            assert_eq!(words[6], 1);
            Ok((records, words))
        }
    }

    // Adapted from larpcity/larp via KleynArt's #601. Read the real clamp
    // output so a shader regression cannot pass by matching a CPU model.
    fn split_on_card<const N: usize>(given: [u32; 3]) -> [[u32; 3]; N] {
        split_on_card_for::<N>("2dc364df5d3278b8", given)
    }

    fn split_on_card_for<const N: usize>(hash: &str, given: [u32; 3]) -> [[u32; 3]; N] {
        use crate::hostmem::Pool;

        let host = host().expect("D3D12 host");
        let (src, data) = host.upload_buffer(Pool::Upload, PART_BYTES).unwrap();
        // SAFETY: the mapped upload buffer holds one dispatch record.
        unsafe { data.cast::<[u32; 3]>().write_unaligned(given) };
        let clamp = host.new_list().unwrap();
        let (dst, at, parts) = bound_split(&clamp, (&src, 0), hash, N as u32).unwrap();
        assert_eq!(parts, N as u32);
        clamp.close();
        host.execute(&[&clamp]);

        let split_bytes = N as u64 * PART_BYTES;
        let back = host.read_back_buffer(Pool::ReadBack, split_bytes).unwrap();
        let copy = host.new_list().unwrap();
        // SAFETY: the clamp has completed and both ranges cover N records.
        unsafe { copy.list.CopyBufferRegion(&back, 0, &dst, at, split_bytes) };
        copy.note_gpu_work();
        copy.close();
        host.execute(&[&copy]);
        // SAFETY: execute waits for the copy. Read the mapped records before unmapping.
        let records = unsafe {
            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&mut mapped)).unwrap();
            let records = mapped.cast::<[[u32; 3]; N]>().read_unaligned();
            back.Unmap(0, Some(&D3D12_RANGE::default()));
            records
        };
        clamp.release();
        copy.release();
        records
    }

    #[test]
    #[ignore = "requires D3D12 to run the clamp and read back its records"]
    fn water_resolve_records_preserve_every_group_at_native_4k() {
        for (tiles, expected) in [
            (16_383, [65_532, 0, 0, 0, 0, 0]),
            (16_384, [PART, 1, 0, 0, 0, 0]),
            (240 * 135, [PART, 64_065, 0, 0, 0, 0]),
            (240 * 136, [PART, 65_025, 0, 0, 0, 0]),
        ] {
            let records = split_on_card_for::<{ SPLIT as usize }>("9a33a94e28209a2f", [4 * tiles, 1, 1]);
            assert_eq!(records, expected.map(|x| [x, 1, 1]));
        }
    }

    #[test]
    #[ignore = "requires D3D12 to run the clamp and read back its records"]
    fn the_card_writes_every_group_into_one_part() {
        for (given, expected) in [
            (0, [0, 0, 0, 0, 0, 0]),
            (1, [1, 0, 0, 0, 0, 0]),
            (PART, [PART, 0, 0, 0, 0, 0]),
            (PART + 1, [PART, 1, 0, 0, 0, 0]),
            (131_070, [PART, PART, 0, 0, 0, 0]),
            (131_071, [PART, PART, 1, 0, 0, 0]),
            (16_384 * 8, [PART, PART, 2, 0, 0, 0]),
            (153_920, [PART, PART, 22_850, 0, 0, 0]),
            (3 * PART, [PART, PART, PART, 0, 0, 0]),
            (3 * PART + 1, [PART, PART, PART, 1, 0, 0]),
            (259_200, [PART, PART, PART, 62_595, 0, 0]),
            (262_140, [PART, PART, PART, PART, 0, 0]),
            (262_141, [PART, PART, PART, PART, 1, 0]),
            (345_600, [PART, PART, PART, PART, PART, 17_925]),
            (393_210, [PART; 6]),
            // Beyond capacity the original single-dispatch clamp still applies.
            (393_211, [PART, 0, 0, 0, 0, 0]),
            (u32::MAX, [PART, 0, 0, 0, 0, 0]),
        ] {
            assert_eq!(split_on_card::<{ SPLIT as usize }>([given, 1, 1]), expected.map(|x| [x, 1, 1]), "{given}");
        }
        // Multi-dimensional dispatches must never opt into the extended X range.
        let mut expected = [[0, 2, 1]; SPLIT as usize];
        expected[0][0] = PART;
        assert_eq!(split_on_card::<{ SPLIT as usize }>([PART + 1, 2, 1]), expected);
    }

    #[test]
    fn expand_rect_vertices_scales_three_to_six() {
        assert_eq!(expand_rect_vertices(0), 0);
        assert_eq!(expand_rect_vertices(1), 0);
        assert_eq!(expand_rect_vertices(2), 0);
        assert_eq!(expand_rect_vertices(3), 6);
        assert_eq!(expand_rect_vertices(6), 12);
        assert_eq!(expand_rect_vertices(9), 18);
        assert_eq!(expand_rect_vertices(300), 600);
        assert_eq!(expand_rect_vertices(u32::MAX), u32::MAX);
    }

    #[test]
    fn expand_rect_start_preserves_signed_base_vertex() {
        assert_eq!(expand_rect_start(0, 0), Some(0));
        assert_eq!(expand_rect_start(6, 0), Some(12));
        assert_eq!(expand_rect_start(0, 3), Some(6));
        assert_eq!(expand_rect_start(1, 2), Some(6));
        assert_eq!(expand_rect_start(6, -3), Some(6));
        assert_eq!(expand_rect_start(0, -1), None);
        assert_eq!(expand_rect_start(0, i32::MIN), None);
        assert_eq!(expand_rect_start(1, i32::MAX), None);
        assert_eq!(expand_rect_start(0x8000_0000, 0), None);
    }

    #[test]
    fn validate_layout_accepts_draw_and_indexed_rect_expand() {
        assert_eq!(validate_layout((0, 16, 4), 0, None), Some(64));
        assert_eq!(validate_layout((1, 20, 4), 4, Some(8)), Some(80));
        assert_eq!(validate_layout((0, 12, 1), 0, None), None);
        assert_eq!(validate_layout((1, 16, 1), 0, None), None);
        assert_eq!(validate_layout((0, 16, 1), 2, None), None);
        assert_eq!(validate_layout((0, 16, 1), 0, Some(2)), None);
    }

    #[test]
    fn validate_layout_checks_mesh_and_overflow() {
        assert_eq!(min_stride(0), Some(16));
        assert_eq!(min_stride(1), Some(20));
        assert_eq!(min_stride(2), Some(12));
        assert_eq!(min_stride(10), Some(12));
        assert_eq!(min_stride(3), None);
        assert_eq!(validate_layout((10, 12, 0), 0, None), Some(0));
        assert_eq!(validate_layout((10, 12, 3), 0, Some(4)), Some(36));
        assert_eq!(validate_layout((10, 14, 1), 0, None), None);
        assert_eq!(validate_layout((3, 16, 1), 0, None), None);
        assert_eq!(validate_layout((0, 16, u32::MAX), 0, None), None);
    }

    #[test]
    fn indirect_clamp_source_compiles_with_rect_expand() {
        assert!(SOURCE.contains("if (raw_v < MOST_DRAW && svert_ok)"));
        assert!(SOURCE.contains("int raw_bvert = asint(src_args[src_at + 3u]);"));
        assert!(SOURCE.contains("uint mag = 0u - uint(raw_bvert);"));
        assert!(SOURCE.contains("if (max(g.x, max(g.y, g.z)) > PART)"));
        assert!(SOURCE.contains("asked = g.x * g.y * g.z;"));
        assert!(SOURCE.contains("icount = min(raw_i, (1u << 26) / max(vcount, 1u));"));
        let _ = clamp_shader_tests::compile_hlsl(&clamp_source(4));
        let _ = clamp_shader_tests::compile_hlsl(&clamp_source(SPLIT));
    }
}

#[cfg(test)]
mod clamp_shader_tests {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::{Interface, PCSTR, s};

    use super::{
        BUDGET, IN_PARTS, PART, PART_BYTES, SOURCE, SPLIT, clamp_source, make_for, record_clamp_at,
    };

    pub(super) fn compile_hlsl(source: &str) -> Vec<u8> {
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: source string and entry/target literals live through the call.
        let res = unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                PCSTR::null(),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = res {
            let msg = errors.map(|b| {
                // SAFETY: valid D3DBlob memory returned by D3DCompile.
                let slice = unsafe {
                    std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
                };
                String::from_utf8_lossy(slice).into_owned()
            });
            panic!("indirect clamp HLSL failed to compile ({e}): {msg:?}");
        }
        let blob = code.expect("compiled DXBC blob");
        // SAFETY: valid COM blob returned by D3DCompile.
        let bytes = unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
        };
        assert!(!bytes.is_empty());
        bytes.to_vec()
    }

    #[test]
    fn clamp_shader_compiles_and_uses_group_aggregated_atomics() {
        assert!(SOURCE.contains("InterlockedAdd(budget[6], n, was)"));
        assert!(SOURCE.contains("InterlockedAdd(budget[5], changed_count, was)"));
        assert!(SOURCE.contains("InterlockedMax(budget[1], largest_asked, was)"));
        assert!(SOURCE.contains("InterlockedAdd(budget[2], all_asked, was)"));
        assert!(!SOURCE.contains("InterlockedAdd(budget[6], 1u"));
        assert!(!SOURCE.contains("InterlockedAdd(budget[5], 1u"));
        assert!(!SOURCE.contains("InterlockedMax(budget[1], asked"));
        assert!(!SOURCE.contains("InterlockedAdd(budget[2], min("));
        assert!(SOURCE.contains(
            "if (c > BUDGET - total_cost) {\n                total_cost = BUDGET + 1u;\n                break;\n            }"
        ));

        let active_source = clamp_source(4);
        let _ = compile_hlsl(&active_source);
        let _ = compile_hlsl(&clamp_source(SPLIT));
        // Verify release and diagnostics shader variants compile cleanly under cs_5_1.
        for (fg, diag) in [(0u32, 0u32), (64u32, 1u32)] {
            let variant = format!(
                "static const uint SPLIT = {SPLIT}u;\n\
                 static const uint BUDGET = {BUDGET}u;\n\
                 static const uint FINAL_GATHER = {fg}u;\n\
                 #define DIAGNOSTICS {diag}\n\
                 static const uint PART = {PART}u;\n\
                 static const uint PART_WORDS = {}u;\n{SOURCE}",
                PART_BYTES / 4
            );
            let _ = compile_hlsl(&variant);
        }
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn clamp_shader_executes_bit_exact_on_hardware() {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }
            .expect("D3D12CreateDevice failed");
        let device = device.expect("D3D12 device");
        let clamp = make_for(&device).expect("compile clamp pipeline");

        // Helper for a mapped shared UAV buffer (CPU write-back + GPU read/write).
        let make_shared = |bytes: u64| -> (ID3D12Resource, *mut u32) {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buf: Option<ID3D12Resource> = None;
            let mut ptr = std::ptr::null_mut();
            // SAFETY: plain creation and mapping of a CPU-accessible UAV buffer.
            unsafe {
                device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buf,
                    )
                    .expect("CreateCommittedResource failed");
                let b = buf.unwrap();
                b.Map(0, None, Some(&mut ptr)).expect("Map failed");
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes as usize);
                (b, ptr.cast::<u32>())
            }
        };

        // 1. Multi-group draw clamping fast path (70 records across 2 groups: 69 valid + 1 sentinel).
        let (src, src_p) = make_shared(4096);
        let (dst, dst_p) = make_shared(4096);
        let (budget, budget_p) = make_shared(256);
        // SAFETY: writing within the 4096-byte mapped src buffer (70 * 16 = 1120 bytes).
        unsafe {
            let src_words = std::slice::from_raw_parts_mut(src_p, 70 * 4);
            for i in 0..70usize {
                let base = i * 4;
                if i == 5 {
                    // Unfilled sentinel slot (>= 2^23) -> clamped to (0, 0), changed = true.
                    src_words[base] = 1 << 24;
                    src_words[base + 1] = 1;
                } else {
                    src_words[base] = 100;
                    src_words[base + 1] = 3;
                }
                src_words[base + 2] = 7;
                src_words[base + 3] = 11;
            }
        }

        // 1b. Single-group budget saturation slow path (deterministic lane order).
        let (ov_src, ov_src_p) = make_shared(256);
        let (ov_dst, ov_dst_p) = make_shared(256);
        let (ov_budget, ov_budget_p) = make_shared(256);
        // SAFETY: writing 4 draw records (64 bytes) and pre-seeding budget[0].
        unsafe {
            let ov_words = std::slice::from_raw_parts_mut(ov_src_p, 4 * 4);
            for i in 0..4usize {
                let base = i * 4;
                ov_words[base] = if i == 3 { 0 } else { 500 };
                ov_words[base + 1] = if i == 3 { 0 } else { 2 }; // cost = 1000 each
                ov_words[base + 2] = i as u32;
                ov_words[base + 3] = (i + 10) as u32;
            }
            // Room for 2,500 -> records 0 & 1 fit (2,000), record 2 overflows (1,000 > 500),
            // record 3 has cost 0 so still passes unchanged.
            *ov_budget_p = (1u32 << 27) - 2_500;
        }

        // 2. Compute split (IN_PARTS) for 115,200 groups in x across SPLIT = 4 parts.
        let (split_src, split_src_p) = make_shared(256);
        let (split_dst, split_dst_p) = make_shared(256);
        let (split_budget, split_budget_p) = make_shared(256);
        // SAFETY: writing 3 dwords into 256-byte buffer.
        unsafe {
            let split_words = std::slice::from_raw_parts_mut(split_src_p, 3);
            split_words[0] = 115_200;
            split_words[1] = 1;
            split_words[2] = 1;
        }

        // 3. Mesh indirect (rkind = 10) with 3 records: 2 valid (10, 50) + 1 invalid (u32::MAX).
        let (mesh_src, mesh_src_p) = make_shared(256);
        let (mesh_dst, mesh_dst_p) = make_shared(256);
        let (mesh_budget, mesh_budget_p) = make_shared(256);
        // SAFETY: writing 9 dwords into 256-byte buffer.
        unsafe {
            let mesh_words = std::slice::from_raw_parts_mut(mesh_src_p, 9);
            mesh_words.copy_from_slice(&[10, 1, 1, 50, 1, 1, u32::MAX, 1, 1]);
        }

        // 4. Upper-bound saturation stress test: 64 active draw records each at the
        // max per-record draw cost (vertex_count = 1, instance_count = 1 << 26 -> cost = 2^26).
        // Verifies sticky `total_cost` overflow guard prevents 32-bit wraparound so only
        // records 0 and 1 fit (2 * 2^26 == BUDGET == 2^27) and records 2..64 clamp to 0.
        let (wrap_src, wrap_src_p) = make_shared(4096);
        let (wrap_dst, wrap_dst_p) = make_shared(4096);
        let (wrap_budget, wrap_budget_p) = make_shared(256);
        // SAFETY: writing 64 * 16 = 1024 bytes into 4096-byte buffer.
        unsafe {
            let wrap_words = std::slice::from_raw_parts_mut(wrap_src_p, 64 * 4);
            for i in 0..64usize {
                let base = i * 4;
                wrap_words[base] = 1;
                wrap_words[base + 1] = 1u32 << 26;
                wrap_words[base + 2] = i as u32;
                wrap_words[base + 3] = (i + 1) as u32;
            }
        }

        // SAFETY: plain D3D12 command queue/list execution and fence sync.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("CreateCommandQueue");
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("CreateCommandList");

            assert!(record_clamp_at(
                &clamp,
                &list,
                (&dst, 0),
                budget.GetGPUVirtualAddress(),
                (&src, 0),
                None,
                (0, 16, 70),
                0,
            ));
            assert!(record_clamp_at(
                &clamp,
                &list,
                (&ov_dst, 0),
                ov_budget.GetGPUVirtualAddress(),
                (&ov_src, 0),
                None,
                (0, 16, 4),
                0,
            ));
            assert!(record_clamp_at(
                &clamp,
                &list,
                (&split_dst, 0),
                split_budget.GetGPUVirtualAddress(),
                (&split_src, 0),
                None,
                (2, 12, 1),
                IN_PARTS,
            ));
            assert!(record_clamp_at(
                &clamp,
                &list,
                (&mesh_dst, 0),
                mesh_budget.GetGPUVirtualAddress(),
                (&mesh_src, 0),
                None,
                (10, 12, 3),
                0,
            ));
            assert!(record_clamp_at(
                &clamp,
                &list,
                (&wrap_dst, 0),
                wrap_budget.GetGPUVirtualAddress(),
                (&wrap_src, 0),
                None,
                (0, 16, 64),
                0,
            ));

            list.Close().expect("Close");
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence =
                device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            let event = CreateEventW(None, false, false, None).expect("CreateEventW");
            queue.Signal(&fence, 1).expect("Signal");
            fence.SetEventOnCompletion(1, event).expect("SetEventOnCompletion");
            WaitForSingleObject(event, INFINITE);
            let _ = CloseHandle(event);

            // Verify Case 1 (70 draws across 2 groups: record 5 sentinel -> 0, all 69 valid preserved).
            let dst_words = std::slice::from_raw_parts(dst_p, 70 * 4);
            let budget_words = std::slice::from_raw_parts(budget_p, 10);
            assert_eq!((dst_words[0], dst_words[1], dst_words[2], dst_words[3]), (100, 3, 7, 11));
            assert_eq!((dst_words[5 * 4], dst_words[5 * 4 + 1]), (0, 0));
            assert_eq!((dst_words[69 * 4], dst_words[69 * 4 + 1]), (100, 3));
            assert_eq!(budget_words[0], 69 * 300);
            assert_eq!(budget_words[1], 0, "non-mesh dispatch must not touch largest_asked");
            assert_eq!(budget_words[2], 0, "non-mesh dispatch must not touch all_asked");
            assert_eq!(budget_words[5], 1, "only sentinel draw changed");
            assert_eq!(budget_words[6], 70, "all 70 draw records counted");

            // Verify Case 1b (budget saturation slow path).
            let ov_dst_words = std::slice::from_raw_parts(ov_dst_p, 4 * 4);
            let ov_budget_words = std::slice::from_raw_parts(ov_budget_p, 10);
            assert_eq!((ov_dst_words[0], ov_dst_words[1]), (500, 2));
            assert_eq!((ov_dst_words[4], ov_dst_words[5]), (500, 2));
            assert_eq!((ov_dst_words[8], ov_dst_words[9]), (0, 0));
            assert_eq!((ov_dst_words[12], ov_dst_words[13]), (0, 0));
            assert_eq!(ov_budget_words[0], 1u32 << 27, "budget should saturate cleanly");
            assert_eq!(ov_budget_words[5], 1, "only record 2 overflowed");
            assert_eq!(ov_budget_words[6], 4, "all 4 records counted");

            // Verify Case 2 (compute split: 65535 + 49665 = 115200 across 4 parts).
            let split_dst_words = std::slice::from_raw_parts(split_dst_p, 12);
            let split_budget_words = std::slice::from_raw_parts(split_budget_p, 10);
            assert_eq!(&split_dst_words[0..3], &[65_535, 1, 1]);
            assert_eq!(&split_dst_words[3..6], &[49_665, 1, 1]);
            assert_eq!(&split_dst_words[6..9], &[0, 1, 1]);
            assert_eq!(&split_dst_words[9..12], &[0, 1, 1]);
            assert_eq!(split_budget_words[0], 0);
            assert_eq!(split_budget_words[5], 0);
            assert_eq!(split_budget_words[6], 1);

            // Verify Case 3 (mesh: 10 + 50 valid, u32::MAX clamped to 0).
            let mesh_dst_words = std::slice::from_raw_parts(mesh_dst_p, 9);
            let mesh_budget_words = std::slice::from_raw_parts(mesh_budget_p, 10);
            assert_eq!(&mesh_dst_words[0..3], &[10, 1, 1]);
            assert_eq!(&mesh_dst_words[3..6], &[50, 1, 1]);
            assert_eq!(&mesh_dst_words[6..9], &[0, 0, 0]);
            assert_eq!(mesh_budget_words[0], 60 * 128);
            assert_eq!(mesh_budget_words[1], 50, "largest_asked = 50");
            assert_eq!(mesh_budget_words[2], 60, "all_asked = 10 + 50");
            assert_eq!(mesh_budget_words[5], 1, "1 mesh sentinel record changed");
            assert_eq!(mesh_budget_words[6], 3, "all 3 mesh records counted");

            // Verify Case 4 (64 * 2^26 upper-bound saturation stress test: only records 0 and 1 fit).
            let wrap_dst_words = std::slice::from_raw_parts(wrap_dst_p, 64 * 4);
            let wrap_budget_words = std::slice::from_raw_parts(wrap_budget_p, 10);
            for i in 0..64usize {
                let expected = if i < 2 { (1, 1u32 << 26) } else { (0, 0) };
                assert_eq!(
                    (wrap_dst_words[i * 4], wrap_dst_words[i * 4 + 1]),
                    expected,
                    "record {i} mismatch in 64x2^26 upper-bound saturation test"
                );
            }
            assert_eq!(wrap_budget_words[0], 1u32 << 27, "budget must saturate at BUDGET");
            assert_eq!(wrap_budget_words[5], 62, "records 2..64 (62 records) must be clamped");
            assert_eq!(wrap_budget_words[6], 64, "all 64 records counted");
        }
    }
}
