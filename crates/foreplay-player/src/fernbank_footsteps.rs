// SPDX-License-Identifier: MPL-2.0
//! Authoritative fixed-step gait phase for Fernbank's player. The renderer
//! consumes this phase, never the other way around.
use super::FootSide;

pub(crate) const SAMPLES: usize = 32;
/// Unwarped actor-space shoe centers, ordered left then right. The second
/// coordinate is the lower of heel and toe, measured from the bind floor.
pub(crate) type Soles = [[f32; 3]; 2];

pub(crate) struct Cycle {
    samples: [Soles; SAMPLES],
    pub(crate) strides: f64,
    left_peak: f64,
}

impl Cycle {
    pub(crate) fn from_samples(mut samples: [Soles; SAMPLES]) -> Option<Self> {
        for foot in 0..2 {
            let mut low = f32::INFINITY;
            for pair in &samples {
                let [x, y, z] = pair[foot];
                if !(x.is_finite() && y.is_finite() && z.is_finite()) || x.hypot(z) > 1.6 {
                    return None;
                }
                low = low.min(y);
            }
            // Remove constant footwear/retarget offsets. A clip that never
            // lifts either foot cannot supply a reliable cadence.
            if !samples.iter().any(|pair| pair[foot][1] - low >= 0.045) {
                return None;
            }
            for pair in &mut samples {
                pair[foot][1] -= low;
            }
        }
        // A clip may contain several strides. The strongest harmonic of
        // left-minus-right lift identifies the stride count and phase
        // without treating a heel roll as an extra swing.
        let mut best = (0., 0., 0.);
        for k in 1..=6 {
            let mut c = 0.;
            let mut s = 0.;
            for (i, pair) in samples.iter().enumerate() {
                let lift = f64::from(pair[0][1] - pair[1][1]);
                let angle = std::f64::consts::TAU * (i * k) as f64 / SAMPLES as f64;
                c += lift * angle.cos();
                s += lift * angle.sin();
            }
            let power = c * c + s * s;
            if power > best.0 {
                best = (power, k as f64, s.atan2(c) / std::f64::consts::TAU);
            }
        }
        (best.0 > 1e-8).then_some(Self {
            samples,
            strides: best.1,
            left_peak: best.2,
        })
    }

    pub(crate) fn phase(&self, stride: f64) -> f64 {
        ((stride + self.left_peak) / self.strides).rem_euclid(1.)
    }

    pub(crate) fn sample(&self, phase: f64) -> Soles {
        let t = phase.rem_euclid(1.) * SAMPLES as f64;
        let i = t as usize % SAMPLES;
        mix(
            self.samples[i],
            self.samples[(i + 1) % SAMPLES],
            t.fract() as f32,
        )
    }
}

pub(crate) fn mix(a: Soles, b: Soles, weight: f32) -> Soles {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + (b[i][j] - a[i][j]) * weight))
}

/// Same role crossfade used by the mounted player when changing gait direction.
pub(crate) const ROLE_FADE_S: f32 = 0.12;

#[derive(Default)]
pub(crate) struct Steps {
    phase: f64,
    lifted: [bool; 2],
    distance: f32,
    next: FootSide,
    since_strike: Option<f32>,
    last_role: Option<usize>,
    last_soles: Soles,
    from: Soles,
    fade: f32,
    landing_hold: f32,
}

impl Steps {
    /// Clear in-flight edges on pause, warp and focus changes without
    /// snapping the visible gait to a different point in its cycle.
    pub(crate) fn suspend(&mut self) {
        self.lifted = [false; 2];
        self.since_strike = None;
        self.distance = 0.;
        self.last_role = None;
        self.landing_hold = 0.;
    }

    /// The landing sound already fires on the airborne-to-support edge.
    /// Suppress early gait events during its attack, even after a brief stop.
    pub(crate) fn touchdown(
        &mut self,
        dt: f32,
        airborne: bool,
        travel: f32,
        pose: Option<(usize, Soles)>,
    ) -> Option<(FootSide, [f32; 2])> {
        if airborne {
            self.suspend();
            self.landing_hold = 0.09;
            return None;
        }
        let holding = self.landing_hold > 0.;
        self.landing_hold = (self.landing_hold - dt).max(0.);
        if travel <= 0. || !travel.is_finite() {
            self.lifted = [false; 2];
            self.since_strike = None;
            self.distance = 0.;
            self.last_role = None;
            return None;
        }
        let Some((role, soles)) = pose else {
            self.last_role = None;
            return if holding {
                None
            } else {
                self.strike(travel, None)
            };
        };
        if self.last_role != Some(role) {
            self.from = self.last_soles;
            self.fade = if self.last_role.is_some() { 0. } else { 1. };
            self.last_role = Some(role);
        }
        let t = self.fade;
        self.last_soles = if t < 1. {
            self.fade = (t + dt / ROLE_FADE_S).min(1.);
            mix(self.from, soles, t * t * (3. - 2. * t))
        } else {
            soles
        };
        // Sample during the hold so a foot lifted here can land naturally
        // once the landing transient has finished.
        let event = self.strike(travel, Some(self.last_soles));
        if holding {
            self.since_strike = None;
            None
        } else {
            event
        }
    }

    pub(crate) fn advance(&mut self, dt: f32, rate: f64) -> f64 {
        if dt.is_finite() && rate.is_finite() && dt > 0. && rate > 0. {
            if let Some(age) = &mut self.since_strike {
                *age += dt;
            }
            // 60 is divisible by every supported stride count (1..=6).
            self.phase = (self.phase + f64::from(dt) * rate).rem_euclid(60.);
        }
        self.phase
    }

    /// Returns one sole offset in actor space (forward, right) on touchdown.
    /// Hysteresis keeps a planted boot from retriggering as heel rolls to toe.
    pub(crate) fn strike(
        &mut self,
        travel: f32,
        soles: Option<Soles>,
    ) -> Option<(FootSide, [f32; 2])> {
        if !travel.is_finite() || travel <= 0. {
            self.suspend();
            return None;
        }
        if let Some(pair) = soles {
            self.distance = 0.;
            let mut event = None;
            for (i, [x, y, z]) in pair.into_iter().enumerate() {
                if y >= 0.030 {
                    self.lifted[i] = true;
                } else if y <= 0.022 && self.lifted[i] {
                    self.lifted[i] = false;
                    let foot = [FootSide::Left, FootSide::Right][i];
                    // Ignore toe rolls on the same shoe and loop-seam
                    // double hits. Either shoe can start a new gait.
                    if self
                        .since_strike
                        .is_none_or(|age| age >= 0.09 && foot == self.next)
                        && (event.is_none() || foot == self.next)
                    {
                        event = Some((foot, [x, z]));
                    }
                }
            }
            if let Some((side, _)) = event {
                self.next = opposite(side);
                self.since_strike = Some(0.);
            }
            return event;
        }
        // Missing or degenerate clip. Keep the original headless cadence.
        self.lifted = [false; 2];
        self.distance += travel;
        if self.distance < 0.92 {
            return None;
        }
        self.distance %= 0.92;
        let side = self.next;
        self.next = opposite(side);
        self.since_strike = Some(0.);
        Some((side, [0., lateral(side)]))
    }
}

fn opposite(side: FootSide) -> FootSide {
    match side {
        FootSide::Left => FootSide::Right,
        FootSide::Right => FootSide::Left,
    }
}

pub(super) fn lateral(side: FootSide) -> f32 {
    match side {
        FootSide::Left => -0.11,
        FootSide::Right => 0.11,
    }
}

pub(crate) fn ground_point(
    origin: [f32; 3],
    yaw: f32,
    [forward, right]: [f32; 2],
    floor: impl FnOnce(f32, f32, f32) -> f32,
) -> Option<[f32; 3]> {
    let (s, c) = yaw.sin_cos();
    let x = origin[0] + forward * s + right * c;
    let z = origin[2] - forward * c + right * s;
    // Match the mounted support solver's reach. A missing floor or a
    // vertical wall must not leave suspended footprints or play a step.
    let y = floor(x, z, origin[1] + 0.235);
    ((y - origin[1]).abs() <= 0.235).then_some([x, y, z])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_strikes_per_stride_even_through_wrap() {
        let cycle = Cycle::from_samples(std::array::from_fn(|i| {
            let h = (i as f32 * std::f32::consts::TAU / SAMPLES as f32).sin() * 0.08;
            [
                [0.22, h.max(0.) + 0.03, -0.15],
                [0.24, (-h).max(0.) + 0.03, 0.18],
            ]
        }))
        .unwrap();
        let mut state = Steps::default();
        let mut strikes = Vec::new();
        for _ in 0..1200 {
            let p = state.advance(1. / 120., 1.5);
            if let Some(event) = state.strike(2. / 120., Some(cycle.sample(p))) {
                strikes.push(event);
            }
        }
        assert_eq!(strikes.len(), 30);
        for pair in strikes.chunks_exact(2) {
            assert_eq!(
                pair,
                [
                    (FootSide::Left, [0.22, -0.15]),
                    (FootSide::Right, [0.24, 0.18])
                ]
            );
        }
    }

    #[test]
    fn ignore_held_stance_and_stale_airborne_edges() {
        let mut state = Steps::default();
        for h in [0.06, 0.030, 0.024, 0.03] {
            assert_eq!(state.strike(0.1, Some([[0., h, 0.], [0.; 3]])), None);
        }
        assert_eq!(state.strike(0., None), None);
        for _ in 0..100 {
            assert_eq!(state.strike(0.1, Some([[0.; 3]; 2])), None);
        }
        assert!(Cycle::from_samples([[[0.; 3]; 2]; SAMPLES]).is_none());
        assert_eq!(
            state.strike(0.93, None),
            Some((FootSide::Left, [0., -0.11]))
        );
        assert_eq!(
            state.strike(0.93, None),
            Some((FootSide::Right, [0., 0.11]))
        );
    }

    #[test]
    fn toe_roll_and_loop_seam_do_not_double_fire() {
        let mut state = Steps::default();
        let mut next = |dt, left, right| {
            state.advance(dt, 1.);
            state
                .strike(0.02, Some([[0., left, 0.], [0., right, 0.]]))
                .map(|e| e.0)
        };
        assert_eq!(next(0.01, 0.05, 0.04), None);
        assert_eq!(next(0.01, 0.04, 0.), Some(FootSide::Right));
        assert_eq!(next(0.02, 0., 0.05), None);
        assert_eq!(next(0.1, 0.05, 0.), None);
        assert_eq!(next(0.1, 0., 0.), Some(FootSide::Left));
    }

    #[test]
    fn resume_requires_a_new_lift_and_clears_fallback_distance() {
        let mut steps = Steps::default();
        let phase = steps.advance(0.25, 1.);
        assert_eq!(steps.strike(0.01, Some([[0., 0.12, 0.], [0.; 3]])), None);
        steps.suspend();
        assert_eq!(steps.phase, phase);
        assert_eq!(steps.strike(0.01, Some([[0.; 3]; 2])), None);
        assert_eq!(steps.strike(0.91, None), None);
        steps.suspend();
        assert_eq!(steps.strike(0.02, None), None);
    }

    #[test]
    fn different_length_loops_stay_in_step_through_the_crossfade() {
        let cycle = |strides: f32, offset: f32| {
            Cycle::from_samples(std::array::from_fn(|i| {
                let t = strides * i as f32 / SAMPLES as f32 + offset;
                let h = (t * std::f32::consts::TAU).sin() * 0.09;
                [[0., h.max(0.), -0.1], [0., (-h).max(0.), 0.1]]
            }))
            .unwrap()
        };
        let walk = cycle(2., 0.);
        let run = cycle(3., 0.45);
        assert_eq!((walk.strides, run.strides), (2., 3.));
        let mut steps = Steps::default();
        let mut hits = [0; 2];
        for i in 0..5280 {
            let stride = steps.advance(1. / 120., 1.5);
            let weight = ((i % 480) as f32 / 240. - 1.).abs();
            let a = walk.sample(walk.phase(stride));
            let b = run.sample(run.phase(stride));
            if let Some((side, _)) = steps.strike(0.02, Some(mix(a, b, weight)))
                && i >= 480
            {
                hits[side as usize] += 1;
            }
        }
        assert_eq!(hits, [60, 60]);
    }

    #[test]
    fn turn_interpolates_before_placing_the_new_foot() {
        let mut steps = Steps::default();
        let raised = [[0.2, 0.08, -0.12], [0.; 3]];
        let planted = [[0.0, 0., -0.25], [0.; 3]];
        let dt = 1. / 120.;
        assert!(
            steps
                .touchdown(dt, false, 0.02, Some((0, raised)))
                .is_none()
        );
        let hits: Vec<_> = (0..30)
            .filter_map(|tick| {
                steps.advance(dt, 1.);
                steps
                    .touchdown(dt, false, 0.02, Some((2, planted)))
                    .map(|event| (tick, event))
            })
            .collect();
        assert_eq!(hits.len(), 1);
        let (tick, (side, [x, z])) = hits[0];
        assert!((1..15).contains(&tick));
        assert_eq!(side, FootSide::Left);
        assert!((0.0..0.2).contains(&x));
        assert!((-0.25..-0.12).contains(&z));
    }

    #[test]
    fn landing_and_restart_never_replay_a_pre_jump_contact() {
        let mut state = Steps::default();
        let dt = 1. / 120.;
        let mut tick = |airborne, travel, height| {
            state.advance(dt, 1.);
            state.touchdown(dt, airborne, travel, Some((0, [[0., height, 0.], [0.; 3]])))
        };
        assert!(tick(false, 0.02, 0.1).is_none());
        assert!(tick(true, 0.02, 0.).is_none());
        for i in 0..11 {
            assert!(tick(false, 0.02, if i % 2 == 0 { 0. } else { 0.1 }).is_none());
        }
        assert!(tick(false, 0.02, 0.1).is_none());
        assert!(tick(false, 0., 0.).is_none());
        assert!(tick(false, 0.02, 0.).is_none());
        assert!(tick(false, 0.02, 0.1).is_none());
        assert_eq!(tick(false, 0.02, 0.).unwrap().0, FootSide::Left);
    }

    #[test]
    fn project_to_real_floor_and_reject_ledges() {
        let site = ground_point([0.; 3], 0., [0.3, -0.1], |x, z, _| 0.5 * x + 0.25 * z).unwrap();
        assert_eq!(site, [-0.1, -0.125, -0.3]);
        for h in [0.24, -0.24, f32::NAN] {
            assert!(ground_point([0.; 3], 0., [0.; 2], |_, _, _| h).is_none());
        }
    }
}
