// SPDX-License-Identifier: MPL-2.0
//! What a game does when its window cannot show a frame.
//!
//! A covered window is normal, not a fault: skip the frame, look again a little
//! later, and carry on. Real display faults are retried sooner. Timed test runs
//! (`bounded`) count shown frames only, so they give up in the end instead of
//! hanging: soon on faults, much later when the window is merely covered.
use crate::SurfaceError;
use std::time::{Duration, Instant};

/// How long a timed run puts up with faults before it gives up.
const FAULT_LIMIT: Duration = Duration::from_secs(6);
/// How long a timed run waits for somebody to uncover its window.
const COVERED_LIMIT: Duration = Duration::from_secs(120);

/// Keep one per window. Call [`Retry::miss`] when `acquire_frame` fails and
/// [`Retry::presented`] after each shown frame. Wait until [`Retry::retry_at`]
/// before drawing again, and [`Retry::wake`] on `WindowEvent::Occluded(false)`.
#[derive(Debug, Default)]
pub struct Retry {
    first_fault: Option<Instant>,
    first_covered: Option<Instant>,
    retry_at: Option<Instant>,
}

impl Retry {
    /// Skip this frame. `Err` says why the game should stop, which for a game
    /// somebody is playing (`bounded` false) is only ever a validation error.
    pub fn miss(&mut self, now: Instant, err: SurfaceError, bounded: bool) -> Result<(), String> {
        if err == SurfaceError::Validation {
            return Err(format!("the display refused a frame ({err})"));
        }
        let wait = if err == SurfaceError::Occluded {
            self.first_covered.get_or_insert(now);
            self.first_fault = None;
            250
        } else {
            self.first_fault.get_or_insert(now);
            50
        };
        let over = |first: Option<Instant>, limit| {
            bounded && first.is_some_and(|first| now.duration_since(first) >= limit)
        };
        if over(self.first_fault, FAULT_LIMIT) {
            return Err(format!(
                "no frame shown for {} seconds ({err})",
                FAULT_LIMIT.as_secs()
            ));
        }
        // Kept through faults, so a mix of the two cannot run forever.
        if over(self.first_covered, COVERED_LIMIT) {
            return Err(format!(
                "the window stayed covered for {} seconds",
                COVERED_LIMIT.as_secs()
            ));
        }
        self.retry_at = Some(now + Duration::from_millis(wait));
        Ok(())
    }

    /// When to try drawing again. `None` means now.
    #[must_use]
    pub fn retry_at(&self) -> Option<Instant> {
        self.retry_at
    }

    /// The window can be seen again: do not wait out the delay.
    pub fn wake(&mut self) {
        self.retry_at = None;
    }

    /// A frame reached the screen, so all is well.
    pub fn presented(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use SurfaceError::*;

    const SECOND: Duration = Duration::from_secs(1);

    #[test]
    fn a_covered_window_never_stops_a_game() {
        let (mut r, start) = (Retry::default(), Instant::now());
        for s in 0..36_000 {
            r.miss(start + SECOND * s, Occluded, false).unwrap();
        }
        let last = start + SECOND * 35_999;
        assert_eq!(r.retry_at(), Some(last + Duration::from_millis(250)));
        r.wake();
        assert_eq!(r.retry_at(), None);
    }

    #[test]
    fn a_timed_run_waits_for_its_window_but_not_forever() {
        let (mut r, start) = (Retry::default(), Instant::now());
        for s in 0..120 {
            r.miss(start + SECOND * s, Occluded, true).unwrap();
        }
        let why = r.miss(start + SECOND * 120, Occluded, true).unwrap_err();
        assert!(why.contains("covered"), "{why}");
        r.presented();
        r.miss(start + SECOND * 121, Occluded, true).unwrap();
    }

    #[test]
    fn covered_time_is_not_counted_as_a_fault() {
        let (mut r, start) = (Retry::default(), Instant::now());
        r.miss(start, Occluded, true).unwrap();
        r.miss(start + SECOND * 30, Timeout, true).unwrap();
        assert_eq!(
            r.retry_at(),
            Some(start + SECOND * 30 + Duration::from_millis(50))
        );
        r.miss(start + SECOND * 35, Lost, true).unwrap();
        assert!(r.miss(start + SECOND * 36, Outdated, true).is_err());
    }

    #[test]
    fn covered_and_faulty_in_turn_still_ends_a_timed_run() {
        let (mut r, start) = (Retry::default(), Instant::now());
        let stopped = (0..200).find(|s| {
            let err = if s % 2 == 0 { Occluded } else { Timeout };
            r.miss(start + SECOND * *s, err, true).is_err()
        });
        assert_eq!(stopped, Some(120));
    }

    #[test]
    fn a_validation_error_always_stops() {
        assert!(
            Retry::default()
                .miss(Instant::now(), Validation, false)
                .is_err()
        );
    }
}
