//! `ROUNDED_POINT_SAMPLES` (larpcity/larp#4426): which programs get the point-sample move.
//! A test-only module, so editing it leaves every kept translation's key as it was.
use super::{Feed, Lowering, ROUNDED_POINT_SAMPLES, feed_lowering, lowering_of};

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

fn digest(l: Lowering) -> Option<[u8; 32]> {
    let mut f = Feed(blake3::Hasher::new());
    feed_lowering(&mut f, l).then(|| *f.0.finalize().as_bytes())
}

/// The move is in the program's cache key (`rules_for`, tag 4) as marker 10, and only when on:
/// a listed program's key differs from an unlisted one's and from a program on
/// `BOUNDED_SCALAR_READS` (marker 9), and every other program's key stays as it was.
#[test]
fn rounded_points_enter_the_rules_digest_as_their_own_marker() {
    let rounded = Lowering { rounded_points: true, ..Lowering::default() };
    let bounded = Lowering { bounded_scalar_reads: true, ..Lowering::default() };
    let both = Lowering { rounded_points: true, bounded_scalar_reads: true, ..Lowering::default() };
    assert_eq!(digest(Lowering::default()), None);
    let [r, b, rb] = [rounded, bounded, both].map(|l| digest(l).expect("fed"));
    assert!(r != b && r != rb && b != rb);
    // Exactly tag 4, the lists as off, then marker 10.
    let mut f = Feed(blake3::Hasher::new());
    f.u64(4);
    for _ in 0..5 {
        f.bool(false);
    }
    f.u64(0);
    f.bool(false);
    f.bool(false);
    f.u64(10);
    assert_eq!(r, *f.0.finalize().as_bytes());
    // A program on another list keeps the key it had before the marker existed.
    let alike = Lowering { alike: true, ..Lowering::default() };
    let mut f = Feed(blake3::Hasher::new());
    f.u64(4);
    f.bool(true);
    for _ in 0..4 {
        f.bool(false);
    }
    f.u64(0);
    f.bool(false);
    f.bool(false);
    assert_eq!(digest(alike), Some(*f.0.finalize().as_bytes()));
}
