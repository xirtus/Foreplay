// SPDX-License-Identifier: MPL-2.0
//! Avoid busy-polling Metal when a window cannot be shown. A requested
//! frame limit counts actual presents only, with bounded failure in CI.
use foreplay_render::zero_copy_viewport::SurfaceError;
use std::time::{Duration, Instant};

#[derive(Default)]
pub(super) struct Retry {
    first_miss: Option<Instant>,
    retry_at: Option<Instant>,
}

impl Retry {
    pub(super) fn miss(
        &mut self,
        now: Instant,
        err: SurfaceError,
        bounded: bool,
    ) -> Result<(), String> {
        let first = *self.first_miss.get_or_insert(now);
        if err == SurfaceError::Validation
            || (bounded && now.duration_since(first) >= Duration::from_secs(6))
        {
            return Err(format!(
                "No display frame presented ({err}). Use --gallery with a mounted game to test offscreen."
            ));
        }
        let ms = match err {
            SurfaceError::Occluded => 250,
            SurfaceError::Outdated | SurfaceError::Lost | SurfaceError::Timeout => 50,
            SurfaceError::Validation => unreachable!(),
        };
        self.retry_at = Some(now + Duration::from_millis(ms));
        Ok(())
    }
    pub(super) fn retry_at(&self) -> Option<Instant> {
        self.retry_at
    }
    pub(super) fn wake(&mut self) {
        self.retry_at = None;
    }
    pub(super) fn presented(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_presented_frames_reset_the_failure_budget() {
        let mut r = Retry::default();
        let start = Instant::now();
        r.miss(start, SurfaceError::Occluded, true).unwrap();
        assert_eq!(r.retry_at(), Some(start + Duration::from_millis(250)));
        r.wake();
        assert_eq!(r.retry_at(), None);
        let next = start + Duration::from_secs(7);
        assert!(r.miss(next, SurfaceError::Timeout, true).is_err());
        r.presented();
        r.miss(next, SurfaceError::Outdated, true).unwrap();
        assert_eq!(r.retry_at(), Some(next + Duration::from_millis(50)));
        r.miss(
            next + Duration::from_secs(30),
            SurfaceError::Occluded,
            false,
        )
        .unwrap();
        assert!(
            r.miss(
                next + Duration::from_secs(30),
                SurfaceError::Validation,
                false
            )
            .is_err()
        );
    }
}
