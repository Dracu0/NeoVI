//! The sampler words' LOD bias fields: the bias and the secondary bias add (VODKA `#1099`'s
//! reading of `SQ_IMG_SAMP_WORD2`), within D3D12's limits.

use larp_shader::emit::StaticSampler;

fn bias(word2: u32) -> f32 {
    StaticSampler::from_words([0, 0, word2, 0]).mip_lod_bias
}

#[test]
fn the_primary_bias_alone_reads_as_before() {
    assert_eq!(bias(0), 0.0);
    assert_eq!(bias(0x0100), 1.0);
    assert_eq!(bias(0x3f00), -1.0); // 14-bit two's complement of -256
}

#[test]
fn the_secondary_bias_adds_in_sixteenths() {
    assert_eq!(bias(0x08 << 14), 0.5);
    assert_eq!(bias(0x38 << 14), -0.5); // 6-bit two's complement of -8
    assert_eq!(bias(0x0100 | (0x08 << 14)), 1.5);
}

#[test]
fn the_sum_stays_inside_the_hardware_range() {
    assert_eq!(bias(0x2000), -16.0); // the primary's minimum, -32 clamped to -16
    assert_eq!(bias(0x1fff), 15.99);
}
