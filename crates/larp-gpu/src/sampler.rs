//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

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
        let aniso = self.mag >= 2 || self.min >= 2;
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
/// and threshold, comparison, border color, then tuning words.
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

#[cfg(test)]
mod tests {
    use super::console;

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
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_COMPARISON_FUNC_LESS_EQUAL, D3D12_COMPARISON_FUNC_NEVER,
        };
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
}
