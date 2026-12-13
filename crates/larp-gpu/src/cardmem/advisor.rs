//! A line for the player when the system takes back part of the card's
//! memory during a run. Adapted from LarpCity Neo's patch
//! `0003-card-budget-advisor` (refs/larpcity-neo `4b7f78ff`,
//! `patches/rust/common/`).
//!
//! The system's budget for this program can fall by hundreds of MB during a
//! run as other programs take memory of the card, and frames stall where the
//! use is at or over the budget. The layer says the budget at debug level
//! only. This says it at info level, in the player's words, when the budget
//! is 256 MB or more under its first figure and again at each further 128 MB,
//! and once (warning) when the use first passes the budget. A log line only:
//! nothing is decided by it. `LARP_BUDGET_ADVISOR=0` turns it off.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(
        &ON,
        "LARP_BUDGET_ADVISOR",
        "a line when the system lowers the card's memory budget during the run",
    )
}

/// The first fall that is said, and the step of the later ones.
const FIRST: u64 = 256 << 20;
const STEP: u64 = 128 << 20;

/// The system's first budget, the lowest one said, the highest use, and
/// whether the use passing the budget was said (0 or 1).
static START: AtomicU64 = AtomicU64::new(0);
static SAID_AT: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static OVER_SAID: AtomicU64 = AtomicU64::new(0);

/// Whether a budget of `budget` is said: it is [`FIRST`] under `start` and
/// [`STEP`] under the last one said (`said_at`; 0: none said yet).
fn says(start: u64, said_at: u64, budget: u64) -> bool {
    let under = |by: u64, of: u64| budget.checked_add(by).is_some_and(|b| b <= of);
    under(FIRST, start) && (said_at == 0 || under(STEP, said_at))
}

/// A fresh look at the card's memory (`super::advise`, outside the look's
/// lock): the system's budget and the use, in bytes. Threads may look at
/// once: a fall is said by the one that moves [`SAID_AT`].
pub(super) fn looked(system_budget: u64, used: u64) {
    if system_budget == 0 || !on() {
        return;
    }
    let start = match START.compare_exchange(0, system_budget, Relaxed, Relaxed) {
        Ok(_) => system_budget,
        Err(start) => start,
    };
    let peak = PEAK.fetch_max(used, Relaxed).max(used);
    let said_at = SAID_AT.load(Relaxed);
    if says(start, said_at, system_budget)
        && SAID_AT
            .compare_exchange(said_at, system_budget, Relaxed, Relaxed)
            .is_ok()
    {
        tracing::info!(
            "card memory advisor: Windows lowered this game's share of the graphics card's memory from {} MB at the \
             start to {} MB; it uses {} MB now, {} MB at most so far. Other programs are using the card: closing \
             browsers, video players, recorders and overlays gives it back. If it stutters, lower the texture detail.",
            start >> 20,
            system_budget >> 20,
            used >> 20,
            peak >> 20
        );
    }
    if used > system_budget && OVER_SAID.swap(1, Relaxed) == 0 {
        tracing::warn!(
            "card memory advisor: the game uses {} MB of the graphics card's memory, more than the {} MB Windows gives \
             it ({} MB at the start). Windows moves the rest to the PC's memory, which shows as long stutters. Close \
             other programs that use the card, or lower the texture detail.",
            used >> 20,
            system_budget >> 20,
            start >> 20
        );
    }
}

#[cfg(test)]
mod tests {
    use super::says;

    #[test]
    fn a_fall_is_said_at_256_mb_and_then_at_each_128_more() {
        let mb = |n: u64| n << 20;
        assert!(!says(mb(11_264), 0, mb(11_264)));
        assert!(!says(mb(11_264), 0, mb(11_009)));
        assert!(says(mb(11_264), 0, mb(11_008)));
        assert!(!says(mb(11_264), mb(11_008), mb(10_900)));
        assert!(says(mb(11_264), mb(11_008), mb(10_880)));
        // A budget that rose again is not said, and neither is the same fall twice.
        assert!(!says(mb(11_264), mb(10_500), mb(10_900)));
        assert!(!says(mb(11_264), mb(10_500), mb(10_500)));
        // Figures at the top of the range do not wrap into a fall.
        assert!(!says(u64::MAX, 0, u64::MAX));
        assert!(!says(u64::MAX, u64::MAX, u64::MAX - 1));
    }
}
