//! `ROUNDED_POINT_SAMPLES` (larpcity/larp#4426): which programs get the point-sample move.
//! A test-only module, so editing it leaves every kept translation's key as it was.
use super::{Lowering, ROUNDED_POINT_SAMPLES, lowering_of};

/// Each program [`ROUNDED_POINT_SAMPLES`] names gets the move in its lowering details, and a
/// program it does not name does not.
#[test]
fn rounded_point_samples_reach_the_lowering() {
    assert!(!ROUNDED_POINT_SAMPLES.is_empty());
    for &h in ROUNDED_POINT_SAMPLES {
        assert!(lowering_of(h).rounded_points, "{h:016x}");
    }
    assert!(!lowering_of(0).rounded_points);
}

/// The sun shadow's min/max mip builder, and no other program, gets the move and nothing else.
#[test]
fn rounded_point_samples_name_the_sun_shadow_min_max_mips_only() {
    let on = Lowering { rounded_points: true, ..Lowering::default() };
    assert_eq!(lowering_of(0x52a8_6f2c_41d1_882b), on);
    assert_eq!(ROUNDED_POINT_SAMPLES.len(), 1);
}
