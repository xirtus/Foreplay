// SPDX-License-Identifier: MPL-2.0

//! Footfall cadence for the granular shore bed.
//!
//! `TrackTrail` is deliberately only gait: it turns a walked polyline into
//! alternating left/right foot placements every [`STRIDE_M`] with the current
//! heading and the live sand wetness. The authoritative geometry lives in
//! `shore_bed::ShoreBed`; the old translucent +9 mm decal stamp mesh is gone.

use bevy_math::Vec2;

const STRIDE_M: f32 = 0.51;
const TELEPORT_M: f32 = 2.0;
const GAIT_HALF_WIDTH_M: f32 = 0.098;

/// One foot landing in the local Surf Cove metre frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FootPlacement {
    pub center: Vec2,
    /// Unit walking direction.
    pub heading: Vec2,
    /// Live two-layer contact wetness at the foot (0..=1).
    pub wetness: f32,
    pub left: bool,
    pub tick: u32,
}

pub(super) struct TrackTrail {
    last: Option<(Vec2, u32)>,
    remaining_m: f32,
    left: bool,
    /// Total placements emitted (diagnostic only).
    emitted: u32,
}

impl Default for TrackTrail {
    fn default() -> Self {
        Self {
            last: None,
            remaining_m: STRIDE_M * 0.5,
            left: true,
            emitted: 0,
        }
    }
}

impl TrackTrail {
    /// Advance the walked polyline. Every stride that completes inside the
    /// segment is emitted through `on_foot` in order, alternating the gait side.
    /// A teleport (> 2 m between fixed ticks) breaks the cadence without
    /// stamping a bridge of footprints, exactly as the old trail did.
    pub(super) fn step(
        &mut self,
        local_at: Vec2,
        tick: u32,
        wetness: f32,
        mut on_foot: impl FnMut(FootPlacement),
    ) {
        if !local_at.is_finite() || self.last.is_some_and(|(_, previous)| tick <= previous) {
            return;
        }
        let Some((previous, _)) = self.last.replace((local_at, tick)) else {
            return;
        };
        let displacement = local_at - previous;
        let distance = displacement.length();
        if distance > TELEPORT_M {
            self.remaining_m = STRIDE_M * 0.5;
            self.left = true;
            return;
        }
        if distance < 0.0001 {
            return;
        }
        let heading = displacement / distance;
        let right = Vec2::new(heading.y, -heading.x);
        while self.remaining_m <= distance {
            let gait_offset = if self.left {
                -GAIT_HALF_WIDTH_M
            } else {
                GAIT_HALF_WIDTH_M
            };
            on_foot(FootPlacement {
                center: previous + heading * self.remaining_m + right * gait_offset,
                heading,
                wetness: wetness.clamp(0.0, 1.0),
                left: self.left,
                tick,
            });
            self.left = !self.left;
            self.remaining_m += STRIDE_M;
            self.emitted = self.emitted.wrapping_add(1);
        }
        self.remaining_m -= distance;
    }

    pub(super) fn emitted(&self) -> u32 {
        self.emitted
    }

    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walks_emit_alternating_unmirrored_foot_events() {
        let mut trail = TrackTrail::default();
        let mut events = Vec::new();
        trail.step(Vec2::ZERO, 0, 0.7, |event| events.push(event));
        trail.step(Vec2::ZERO, 1, 0.7, |event| events.push(event));
        assert!(events.is_empty());
        for tick in 2..38 {
            trail.step(
                Vec2::new(0.0, (tick - 1) as f32 * 0.045),
                tick,
                0.7,
                |event| events.push(event),
            );
        }
        assert_eq!(events.len(), 3);
        assert!(events.len() == trail.emitted() as usize);
        assert!(events.windows(2).all(|pair| {
            pair[0].left != pair[1].left
                && pair[0].center.x.signum() != pair[1].center.x.signum()
                && pair[0].center.x.abs() > 0.05
        }));
        assert!(events.iter().all(|foot| (foot.wetness - 0.7).abs() < 1e-6));
        assert!(
            events
                .iter()
                .all(|foot| (foot.heading.length() - 1.0).abs() < 1e-4)
        );

        // A teleport breaks the cadence and does not emit a bridge.
        let count = events.len();
        trail.step(Vec2::splat(5.0), 39, 0.7, |event| events.push(event));
        assert_eq!(events.len(), count);
        // A repeated tick is ignored.
        trail.step(Vec2::splat(5.1), 39, 0.7, |event| events.push(event));
        assert_eq!(events.len(), count);
    }

    #[test]
    fn cadence_matches_the_old_stride_and_wetness_is_clamped() {
        let mut trail = TrackTrail::default();
        let mut events = Vec::new();
        trail.step(Vec2::new(0.0, 0.0), 0, 2.0, |event| events.push(event));
        for tick in 1..=120 {
            trail.step(Vec2::new(tick as f32 * 0.04, 0.0), tick, -1.0, |event| {
                events.push(event)
            });
        }
        assert!(events.len() >= 7);
        for pair in events.windows(2) {
            let gap = pair[1].center.distance(pair[0].center);
            assert!(gap > 0.3 && gap < 0.8, "stride gap {gap}");
        }
        assert!(events.iter().all(|foot| foot.wetness == 0.0));
        assert_eq!(trail.emitted() as usize, events.len());
    }
}
