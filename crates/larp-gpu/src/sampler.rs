//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        // Do not force D3D12_FILTER_ANISOTROPIC at 1x (or 0): ANISO_POINT at 1x
        // must stay point-filtered (UP-016 / GimzzyLarp b64ac7ad60 Pt C).
        let aniso = (self.mag >= 2 || self.min >= 2) && self.anisotropy > 1;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            // Tequila 94e3ef8: leave LARP_MIP_BIAS to the shared host policy.
            MipLODBias: self.bias,
            MaxAnisotropy: if aniso {
                raised(self.anisotropy.clamp(1, 16), anisotropy_floor())
            } else {
                1
            },
            ComparisonFunc: if reduction == 1 {
                D3D12_COMPARISON_FUNC(self.compare as i32)
            } else {
                D3D12_COMPARISON_FUNC_NEVER
            },
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        }
    }
}

/// Queries `device` directly for `D3D12_OPTIONS19::AnisoFilterWithPointMipSupported`.
/// Older runtimes may reject `D3D12_FEATURE_D3D12_OPTIONS19`, which means no
/// (larpcity/larp 300595df6b, #6531, GPL-3.0-or-later).
fn query_aniso_point_mip(device: &ID3D12Device) -> bool {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
    // SAFETY: `device` is a live COM reference, `options` is exclusively owned,
    // and its type and size match `D3D12_FEATURE_D3D12_OPTIONS19`.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS19,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    }
    .is_ok()
        && options.AnisoFilterWithPointMipSupported.as_bool()
}

/// Whether `device` supports anisotropic filtering with point mips
/// (`D3D12_OPTIONS19::AnisoFilterWithPointMipSupported`), cached once for the
/// owning host device (larpcity-neo 8b896792e9, GPL-3.0-or-later).
pub(crate) fn aniso_point_mip(device: &ID3D12Device) -> bool {
    use windows::core::Interface;
    static CACHED: OnceLock<(usize, bool)> = OnceLock::new();
    let raw = device.as_raw() as usize;
    if let Some(&(owner, supported)) = CACHED.get()
        && owner == raw
    {
        return supported;
    }
    if crate::host::host().is_some_and(|h| h.device.as_raw() as usize == raw) {
        let (_, supported) = *CACHED.get_or_init(|| {
            let supported = query_aniso_point_mip(device);
            tracing::info!(
                supported,
                "host sampler anisotropic point-mip support (D3D12_OPTIONS19)"
            );
            (raw, supported)
        });
        return supported;
    }
    query_aniso_point_mip(device)
}

/// Maps a console/PC address mode (`1..=5`) to host D3D12, falling back to `CLAMP`.
fn address_mode(mode: u32) -> D3D12_TEXTURE_ADDRESS_MODE {
    match mode {
        1..=5 => D3D12_TEXTURE_ADDRESS_MODE(mode as i32),
        _ => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    }
}

/// Maps a console/PC comparison function (`1..=8`) to host D3D12, falling back to `NEVER`.
fn comparison_func(func: u32) -> D3D12_COMPARISON_FUNC {
    match func {
        1..=8 => D3D12_COMPARISON_FUNC(func as i32),
        _ => D3D12_COMPARISON_FUNC_NEVER,
    }
}

/// Sanitizes an LOD bound for D3D12, substituting `fallback` for `NaN` and clamping infinities.
fn finite_lod(value: f32, fallback: f32) -> f32 {
    if value.is_nan() {
        fallback
    } else {
        value.clamp(-D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX)
    }
}

/// Sanitizes a border color component for D3D12, replacing `NaN` with `0.0` and clamping to `[0.0, 1.0]`.
fn border_component(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(
            D3D12_MIN_BORDER_COLOR_COMPONENT,
            D3D12_MAX_BORDER_COLOR_COMPONENT,
        )
    }
}

/// Applies D3D12 bounds to a host sampler descriptor (shared by decoded console
/// samplers and direct PC `CreateSampler` descriptors).
pub(crate) fn sanitize_desc(d: D3D12_SAMPLER_DESC) -> D3D12_SAMPLER_DESC {
    let min_lod = finite_lod(d.MinLOD, 0.0);
    let max_lod = finite_lod(d.MaxLOD, D3D12_FLOAT32_MAX).max(min_lod);
    let reduction = (d.Filter.0 >> 7) & 3;
    let is_aniso = d.Filter.0 & 0x40 != 0;
    D3D12_SAMPLER_DESC {
        Filter: d.Filter,
        AddressU: address_mode(d.AddressU.0 as u32),
        AddressV: address_mode(d.AddressV.0 as u32),
        AddressW: address_mode(d.AddressW.0 as u32),
        MipLODBias: if d.MipLODBias.is_nan() {
            0.0
        } else {
            d.MipLODBias
                .clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
        },
        MaxAnisotropy: if is_aniso {
            d.MaxAnisotropy.clamp(1, 16)
        } else {
            1
        },
        ComparisonFunc: if reduction == 1 {
            comparison_func(d.ComparisonFunc.0 as u32)
        } else {
            D3D12_COMPARISON_FUNC_NEVER
        },
        BorderColor: d.BorderColor.map(border_component),
        MinLOD: min_lod,
        MaxLOD: max_lod,
    }
}

/// `LARP_SECONDARY_BIAS=0|off|false|no`: disable console sampler word 12 (secondary LOD bias).
fn secondary_bias_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_SECONDARY_BIAS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// `LARP_ANISOTROPY=<2..16>` (accepts optional `x` suffix): floor for anisotropic samplers.
fn anisotropy_floor() -> Option<u32> {
    static FLOOR: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        let raw = std::env::var("LARP_ANISOTROPY").ok()?;
        let trimmed = raw.trim().trim_end_matches(['x', 'X']);
        let n = trimmed.parse::<u32>().ok()?;
        (2..=16).contains(&n).then_some(n)
    })
}

#[inline]
fn raised(level: u32, floor: Option<u32>) -> u32 {
    match floor {
        Some(n) if level > 1 => level.max(n).min(16),
        _ => level,
    }
}

/// Combines word 11 (primary bias) and word 12 (secondary bias, clamped to [-2, 1.9375]).
/// Skips word 12 when `LARP_MIP_BIAS` suppresses it (numeric overrides, or `auto`/`auto-soft` while upscaling) so the two never double-count.
pub(crate) fn title_bias(words: &[u32; 27]) -> f32 {
    const SECOND: (f32, f32) = (-2.0, 31.0 / 16.0);
    let number = |v: f32| if v.is_finite() { v } else { 0.0 };
    let second = if secondary_bias_on() && !crate::mip_bias::suppresses_secondary_bias() {
        number(f32::from_bits(words[12])).clamp(SECOND.0, SECOND.1)
    } else {
        0.0
    };
    let primary = number(f32::from_bits(words[11]));
    let total = if second == 0.0 { primary } else { primary + second };
    total.clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words. Keep this pure
/// decoder independent of host device capabilities (larpcity-neo 8b896792e9).
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: title_bias(words),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}

/// Host adapter for `CreateSampler`: sanitizes all D3D12 fields and selects
/// anisotropic point-mip filtering (`0x54`) only when `aniso_point_mip` is true
/// and `mip != 2` (equivalent to `0x54 | u32::from(mip == 2 || !aniso_point_mip)`),
/// keeping `0x55` for reserved modes or hosts without `D3D12_OPTIONS19` support.
pub(crate) fn for_host(words: &[u32; 27], aniso_point_mip: bool) -> D3D12_SAMPLER_DESC {
    let mut desc = console(words);
    let known = words[1] <= 3 && words[2] <= 3 && words[5] <= 2;
    if known && (desc.Filter.0 & 0x40 != 0) {
        let base = desc.Filter.0 & !0x7f;
        let filter = 0x54 | i32::from(words[3] == 2 || !aniso_point_mip);
        desc.Filter = D3D12_FILTER(base | filter);
    }
    let mut desc = sanitize_desc(desc);
    // Without a mip filter the console fixes LOD at the sanitized minimum
    // (including mapping a NaN minimum to (0.0, 0.0)).
    if words[3] == 0 {
        desc.MaxLOD = desc.MinLOD;
    }
    desc
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Creates an isolated D3D12 device (default adapter, then WARP) without
    /// touching `crate::host`, returning `None` when no D3D12 device is available.
    fn bare_d3d12_device() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
        };

        let mut device: Option<ID3D12Device> = None;
        // SAFETY: `None` selects the default adapter; valid stack out-pointer.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_ok()
            && let Some(device) = device
        {
            return Some(device);
        }
        let mut warp: Option<ID3D12Device> = None;
        // SAFETY: valid DXGI flags and stack out-pointers; `adapter` lives across call.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter1 = factory.EnumWarpAdapter().ok()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut warp).ok()?;
        }
        warp
    }

    #[test]
    fn console_passes_title_bias_to_the_shared_policy_unchanged() {
        let mut words = [0; 27];
        words[10] = 8.0f32.to_bits();
        for filters in [[1, 1, 2], [3, 3, 2], [0, 0, 1], [1, 1, 0]] {
            words[1..=3].copy_from_slice(&filters);
            for bias in [-1.5f32, -0.0, 0.5] {
                words[11] = bias.to_bits();
                assert_eq!(console(&words).MipLODBias.to_bits(), words[11]);
            }
        }
    }

    #[test]
    fn non_comparison_samplers_clear_comparison_func_to_never() {
        let mut words = [0; 27];
        words[1] = 1;
        words[2] = 1;
        words[3] = 2;
        words[10] = 8.0f32.to_bits();
        // ALWAYS (8) is a plain sampler, not a comparison sampler.
        words[16] = 8;
        let always = console(&words);
        assert_eq!((always.Filter.0 >> 7) & 3, 0);
        assert_eq!(always.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);
        // Real comparison func (LESS_EQUAL = 4) stays a comparison sampler.
        words[16] = 4;
        let cmp = console(&words);
        assert_eq!((cmp.Filter.0 >> 7) & 3, 1);
        assert_eq!(cmp.ComparisonFunc, D3D12_COMPARISON_FUNC_LESS_EQUAL);
        // Min/max reduction overrides comparison filtering.
        words[5] = 1;
        let min_red = console(&words);
        assert_eq!((min_red.Filter.0 >> 7) & 3, 2);
        assert_eq!(min_red.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);
    }

    #[test]
    fn aniso_point_at_1x_does_not_force_anisotropic_filter() {
        let mut w = [0u32; 27];
        w[1] = 2; // anisotropic point mag
        w[2] = 2; // anisotropic point min
        w[3] = 1; // point mip
        for aniso in [0u32, 1] {
            w[13] = aniso;
            let decoded = console(&w);
            let hosted = for_host(&w, true);
            assert_eq!(decoded.Filter.0, 0x00, "aniso={aniso}");
            assert_eq!(hosted.Filter.0, 0x00, "aniso={aniso}");
            assert_eq!(hosted.MaxAnisotropy, 1);
        }
        w[1] = 3; // anisotropic bilinear
        w[2] = 3;
        w[3] = 2; // linear mip
        w[13] = 1;
        assert_eq!(console(&w).Filter.0, 0x15);
        assert_eq!(for_host(&w, true).Filter.0, 0x15);
        assert_eq!(for_host(&w, true).MaxAnisotropy, 1);
    }

    #[test]
    fn console_preserves_guest_fields_before_host_limits() {
        let mut w = [0u32; 27];
        w[1] = 3;
        w[2] = 3;
        w[3] = 1;
        w[5] = 1;
        w[6] = 0;
        w[7] = 6;
        w[8] = 4;
        w[9] = 4.25f32.to_bits();
        w[10] = 1.0f32.to_bits();
        w[11] = 24.0f32.to_bits();
        w[13] = 8;
        w[16] = 4;
        w[17] = 0x7fc1_2345;
        w[18] = (-1.0f32).to_bits();
        w[19] = 2.0f32.to_bits();
        w[20] = 0.75f32.to_bits();
        let d = console(&w);
        let h = for_host(&w, true);
        assert_eq!(d.Filter.0, 0x155);
        assert_eq!(h.Filter.0, 0x154);
        assert_eq!(d.AddressU.0, 0);
        assert_eq!(d.AddressV.0, 6);
        assert_eq!(h.AddressU, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
        assert_eq!(h.AddressV, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
        assert_eq!(h.AddressW, D3D12_TEXTURE_ADDRESS_MODE_BORDER);
        assert_eq!(h.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);
        assert_eq!((h.MinLOD, h.MaxLOD), (4.25, 4.25));
        assert_eq!(h.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);
        assert_eq!(h.BorderColor, [0.0, 0.0, 1.0, 0.75]);
    }

    #[test]
    fn anisotropic_samplers_keep_point_mips_where_supported() {
        let mut w = [0u32; 27];
        w[1] = 3;
        w[2] = 3;
        w[13] = 8;
        for (mip, supported, filter) in [
            (1, true, 0x54),
            (1, false, 0x55),
            (2, true, 0x55),
            (2, false, 0x55),
            (0, true, 0x54),
            (0, false, 0x55),
        ] {
            w[3] = mip;
            let d = for_host(&w, supported);
            assert_eq!(d.Filter.0, filter, "mip={mip} supported={supported}");
            assert_eq!(d.MaxAnisotropy, 8);
        }
        w[3] = 1;
        w[16] = 4;
        assert_eq!(for_host(&w, true).Filter.0, 0xd4);
        assert_eq!(for_host(&w, false).Filter.0, 0xd5);
        w[16] = 0;
        w[5] = 2;
        assert_eq!(for_host(&w, true).Filter.0, 0x1d4);
        assert_eq!(for_host(&w, false).Filter.0, 0x1d5);
        w[5] = 1;
        assert_eq!(for_host(&w, true).Filter.0, 0x154);
        assert_eq!(for_host(&w, false).Filter.0, 0x155);
        // Reserved modes retain 0x55 fallback.
        w[5] = 3;
        assert_eq!(for_host(&w, true).Filter.0, 0x55);
    }

    #[test]
    fn sanitizes_address_comparison_lod_bias_border_and_pc_desc() {
        assert_eq!(comparison_func(0), D3D12_COMPARISON_FUNC_NEVER);
        for valid in 1..=8 {
            assert_eq!(comparison_func(valid), D3D12_COMPARISON_FUNC(valid as i32));
        }
        assert_eq!(comparison_func(9), D3D12_COMPARISON_FUNC_NEVER);
        assert_eq!(comparison_func(u32::MAX), D3D12_COMPARISON_FUNC_NEVER);

        let mut w = [0u32; 27];
        w[3] = 0; // mip none
        w[9] = f32::NAN.to_bits();
        w[10] = 8.0f32.to_bits();
        w[6..9].copy_from_slice(&[0, 6, 99]);
        w[11] = (-24.0f32).to_bits();
        w[16] = 99;
        w[17] = f32::NAN.to_bits();
        w[18] = f32::NEG_INFINITY.to_bits();
        w[19] = f32::INFINITY.to_bits();
        w[20] = 2.5f32.to_bits();
        let d = for_host(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (0.0, 0.0));
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [D3D12_TEXTURE_ADDRESS_MODE_CLAMP; 3]
        );
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MIN);
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);
        assert_eq!(d.BorderColor, [0.0, 0.0, 1.0, 1.0]);

        w[3] = 2;
        w[9] = 2.5f32.to_bits();
        w[10] = f32::NAN.to_bits();
        let d = for_host(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (2.5, D3D12_FLOAT32_MAX));

        w[9] = f32::NEG_INFINITY.to_bits();
        w[10] = f32::INFINITY.to_bits();
        let d = for_host(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (-D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX));

        // Direct PC descriptor sanitization.
        let pc = sanitize_desc(D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_ANISOTROPIC,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(99),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(1),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(5),
            MipLODBias: f32::NAN,
            MaxAnisotropy: 32,
            ComparisonFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
            BorderColor: [-1.0, f32::NAN, 0.5, 4.0],
            MinLOD: f32::NAN,
            MaxLOD: f32::NAN,
        });
        assert_eq!(pc.AddressU, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
        assert_eq!(pc.AddressV, D3D12_TEXTURE_ADDRESS_MODE_WRAP);
        assert_eq!(pc.AddressW, D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE);
        assert_eq!(pc.MipLODBias, 0.0);
        assert_eq!(pc.MaxAnisotropy, 16);
        assert_eq!(pc.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);
        assert_eq!(pc.BorderColor, [0.0, 0.0, 0.5, 1.0]);
        assert_eq!((pc.MinLOD, pc.MaxLOD), (0.0, D3D12_FLOAT32_MAX));
    }

    #[test]
    fn the_host_takes_its_anisotropic_samplers() {
        let Some(device) = bare_d3d12_device() else {
            eprintln!("skipped: no D3D12 device available");
            return;
        };
        let supported = query_aniso_point_mip(&device);
        let mut w = [0u32; 27];
        (w[1], w[2], w[3], w[13]) = (3, 3, 1, 16);
        let point_mip = for_host(&w, supported);
        assert_eq!(point_mip.Filter.0, if supported { 0x54 } else { 0x55 });

        w[3] = 2;
        let linear_mip = for_host(&w, supported);
        assert_eq!(linear_mip.Filter.0, 0x55);

        let mut bad = [0u32; 27];
        bad[6..9].copy_from_slice(&[0, 6, 99]);
        bad[9] = f32::NAN.to_bits();
        bad[10] = f32::INFINITY.to_bits();
        bad[11] = f32::NAN.to_bits();
        bad[16] = u32::MAX;
        let sanitized = for_host(&bad, supported);

        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: `device` is live and `heap` owns the 1-slot sampler heap.
        unsafe {
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&heap_desc)
                .expect("create sampler descriptor heap");
            let slot = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateSampler(&point_mip, slot);
            device.CreateSampler(&linear_mip, slot);
            device.CreateSampler(&sanitized, slot);
            let reason = device.GetDeviceRemovedReason();
            assert!(reason.is_ok(), "point-mip support {supported}: {reason:?}");
        }
    }
}
