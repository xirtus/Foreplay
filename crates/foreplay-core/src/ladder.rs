// SPDX-License-Identifier: MPL-2.0
//! Upright ladder movement and hand/foot contact targets at 60 Hz.
//! Mirrors the roles of UpdateLadderIdle, ClampLadderCamera, GetRailGrip and
//! UpdateLadderSlide (BP_ActionLadderClimb.uasset) and rung spacing (BP_Ladder.uasset).
//! See docs/ports/voyager-fps/ladder.md for the optional measured profile.
use bevy_math::Vec3;

pub const HZ: u16 = 60;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profile {
    pub rung: f32,
    pub standoff: f32,
    pub exit_rise: f32,
    pub landing_depth: f32,
    pub align_speed: f32,
    pub min_slide: f32,
    pub slide_speed: f32,
    pub slide_accel: f32,
    pub slide_offset: f32,
    pub rail_half_width: f32,
    pub grip_depth: f32,
    pub grip_outset: f32,
    pub hand_limit: f32,
    pub foot_height: [f32; 2],
    pub heel_depth: f32,
    pub foot_outset: f32,
    pub hand_height: f32,
    pub yaw_limit: f32,
    pub min_pitch: f32,
    pub max_pitch: f32,
    pub cycle: u16,
    pub mount: u16,
    pub crest: u16,
    pub approach: u16,
    pub step_off: u16,
    pub blend: u16,
    pub hold: u16,
    pub slide_blend: u16,
}

impl Profile {
    pub fn from_bytes(data: &[u8]) -> Result<Self, &'static str> {
        if data.len() != 108 || &data[..8] != b"FPLDR001" {
            return Err("ladder header or length");
        }
        let f = |index: usize| {
            let i = 8 + index * 4;
            f32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]])
        };
        let t = |index: usize| {
            let i = 92 + index * 2;
            u16::from_le_bytes([data[i], data[i + 1]])
        };
        let result = Self {
            rung: f(0),
            standoff: f(1),
            exit_rise: f(2),
            landing_depth: f(3),
            align_speed: f(4),
            min_slide: f(5),
            slide_speed: f(6),
            slide_accel: f(7),
            slide_offset: f(8),
            rail_half_width: f(9),
            grip_depth: f(10),
            grip_outset: f(11),
            hand_limit: f(12),
            foot_height: [f(13), f(14)],
            heel_depth: f(15),
            foot_outset: f(16),
            hand_height: f(17),
            yaw_limit: f(18),
            min_pitch: f(19),
            max_pitch: f(20),
            cycle: t(0),
            mount: t(1),
            crest: t(2),
            approach: t(3),
            step_off: t(4),
            blend: t(5),
            hold: t(6),
            slide_blend: t(7),
        };
        result.validate()?;
        Ok(result)
    }

    fn validate(&self) -> Result<(), &'static str> {
        let ranges = [
            self.rung,
            self.standoff,
            self.exit_rise,
            self.landing_depth,
            self.align_speed,
            self.min_slide,
            self.slide_speed,
            self.slide_accel,
            self.rail_half_width,
            self.hand_limit,
            self.hand_height,
        ];
        let offsets = [
            self.grip_depth,
            self.grip_outset,
            self.foot_height[0],
            self.foot_height[1],
            self.heel_depth,
            self.foot_outset,
            self.slide_offset,
        ];
        if !ranges.into_iter().all(|x| (0.001..=100.).contains(&x))
            || !offsets.into_iter().all(|x| (0.0..=3.).contains(&x))
            || !(0.0..=180.).contains(&self.yaw_limit)
            || !(-90.0..=90.0).contains(&self.min_pitch)
            || !(self.min_pitch..=90.).contains(&self.max_pitch)
            || self.hand_height > self.hand_limit
            || [
                self.cycle,
                self.mount,
                self.crest,
                self.approach,
                self.step_off,
                self.blend,
                self.hold,
                self.slide_blend,
            ]
            .into_iter()
            .any(|n| n < 2)
        {
            return Err("invalid ladder profile");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ladder {
    /// Durable world surface handle. Include a generation when IDs can be recycled.
    pub id: u64,
    /// Center of bottom rung projected onto the approach floor.
    pub base: Vec3,
    /// Normal from ladder toward a climber.
    pub outward: Vec3,
    pub height: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Bottom,
    Top,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Align,
    Mount,
    Hold,
    Up,
    Down,
    Slide,
    Crest,
    StepOff,
    Done(End),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub feet: Vec3,
    pub facing: Vec3,
    /// Left and right targets for the host's two-bone solver.
    pub hands: [Vec3; 2],
    pub boots: [Vec3; 2],
    pub weight: f32,
    pub phase: Phase,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    LostSurface,
    Obstructed,
    InvalidInput,
}

/// The caller validates the entire body sweep plus required support at either
/// landing. Every rejected tick leaves this snapshot unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Climber {
    profile: Profile,
    ladder: Ladder,
    out: Vec3,
    from: End,
    phase: Phase,
    feet: Vec3,
    start: Vec3,
    duration: u16,
    elapsed: u16,
    down: u16,
    speed: f32,
    grip: f32,
}

fn smooth(t: f32) -> f32 {
    t * t * (3. - 2. * t)
}

impl Climber {
    pub fn new(
        profile: Profile,
        ladder: Ladder,
        from: End,
        feet: Vec3,
    ) -> Result<Self, &'static str> {
        profile.validate()?;
        let out = ladder
            .outward
            .with_y(0.)
            .try_normalize()
            .ok_or("invalid direction")?;
        if !feet.is_finite()
            || !ladder.base.is_finite()
            || !ladder.outward.is_finite()
            || !(profile.exit_rise + profile.rung..=1000.).contains(&ladder.height)
        {
            return Err("ladder extent");
        }
        let mut c = Self {
            profile,
            ladder,
            out,
            from,
            phase: Phase::Align,
            feet,
            start: feet,
            duration: 0,
            elapsed: 0,
            down: 0,
            speed: 0.,
            grip: 0.,
        };
        let gap = c.approach().distance(feet);
        if gap > 2.0 {
            return Err("outside approach");
        }
        c.duration =
            ((gap / profile.align_speed * f32::from(HZ)).ceil() as u16).max(if from == End::Top {
                profile.approach
            } else {
                profile.blend
            });
        Ok(c)
    }

    fn root(&self, height: f32) -> Vec3 {
        self.ladder.base + self.out * self.profile.standoff + Vec3::Y * height
    }
    fn ledge(&self) -> Vec3 {
        self.ladder.base + Vec3::Y * self.ladder.height - self.out * self.profile.landing_depth
    }
    fn approach(&self) -> Vec3 {
        if self.from == End::Top {
            self.ledge()
        } else {
            self.root(0.)
        }
    }
    fn high(&self) -> f32 {
        self.ladder.height - self.profile.exit_rise
    }
    fn height(&self) -> f32 {
        self.feet.y - self.ladder.base.y
    }

    pub fn view(&self, yaw: f32, pitch: f32) -> Result<[f32; 2], Stop> {
        if !yaw.is_finite() || !pitch.is_finite() {
            return Err(Stop::InvalidInput);
        }
        let p = self.profile;
        Ok([
            yaw.clamp(-p.yaw_limit, p.yaw_limit),
            pitch.clamp(p.min_pitch, p.max_pitch),
        ])
    }

    pub fn pose(&self) -> Pose {
        let p = self.profile;
        let rail = Vec3::Y.cross(self.out);
        let h = self.height();
        let contact = |side: usize, hand: bool| {
            let sign = if side == 0 { -1. } else { 1. };
            let bias = if hand {
                p.hand_height + side as f32 * p.rung
            } else {
                p.foot_height[side]
            };
            // Interpolate over the middle of each reach. Endpoints plant on a
            // rung, with continuous rail contact during fast descent.
            let y = (h + bias) / p.rung;
            let grip = if self.phase == Phase::Slide {
                y
            } else {
                let cell = y.floor();
                cell + smooth(((y - cell - 0.25) * 2.).clamp(0., 1.))
            };
            let max = if hand {
                self.ladder.height.min(h + p.hand_limit)
            } else {
                self.ladder.height
            };
            let (depth, width) = if hand {
                (-p.grip_depth, p.grip_outset)
            } else {
                (p.heel_depth, p.foot_outset)
            };
            self.ladder.base
                + Vec3::Y * (grip * p.rung).clamp(0., max.max(0.))
                + self.out * depth
                + rail * (sign * (p.rail_half_width + width))
        };
        Pose {
            feet: self.feet,
            facing: -self.out,
            hands: std::array::from_fn(|i| contact(i, true)),
            boots: std::array::from_fn(|i| contact(i, false)),
            weight: self.grip,
            phase: self.phase,
        }
    }

    /// Positive axis climbs. Tap down and release for a single downward
    /// stride. Holding down beyond the measured delay can initiate a slide.
    pub fn tick(
        &mut self,
        surface: Option<Ladder>,
        axis: f32,
        mut clear: impl FnMut(Vec3, Vec3, Option<End>) -> bool,
    ) -> Result<Pose, Stop> {
        if matches!(self.phase, Phase::Done(_)) {
            return Ok(self.pose());
        }
        if surface != Some(self.ladder) {
            return Err(Stop::LostSurface);
        }
        if !(-1.0..=1.0).contains(&axis) {
            return Err(Stop::InvalidInput);
        }
        let mut next = *self;
        next.advance(axis);
        let support = match next.phase {
            Phase::Done(e) => Some(e),
            _ => None,
        };
        if !clear(self.feet, next.feet, support) {
            return Err(Stop::Obstructed);
        }
        *self = next;
        Ok(self.pose())
    }

    fn begin(&mut self, phase: Phase, duration: u16) {
        self.start = self.feet;
        self.phase = phase;
        self.duration = duration;
        self.elapsed = 0;
        self.down = 0;
    }
    fn advance(&mut self, axis: f32) {
        use Phase::*;
        let p = self.profile;
        if self.phase == Hold {
            if axis > 0.25 {
                if self.height() >= self.high() - 1e-4 {
                    self.begin(Crest, p.crest);
                } else {
                    self.begin(Up, p.cycle);
                }
            } else {
                if axis < -0.25 {
                    self.down += 1;
                } else if self.down == 0 {
                    return;
                }
                if self.height() <= 1e-4 {
                    self.begin(StepOff, p.step_off);
                } else if self.down >= p.hold && self.height() > p.min_slide {
                    self.begin(Slide, p.slide_blend);
                    self.speed = 0.;
                } else if self.down >= p.hold || axis >= -0.25 {
                    self.begin(Down, p.cycle);
                } else {
                    return;
                }
            }
        }
        self.elapsed = self.elapsed.saturating_add(1);
        let t = smooth((f32::from(self.elapsed) / f32::from(self.duration)).min(1.));
        let end = self.elapsed >= self.duration;
        match self.phase {
            Align => {
                self.feet = self.start.lerp(self.approach(), t);
                if self.from == End::Bottom {
                    self.grip = t;
                }
                if end {
                    if self.from == End::Bottom {
                        self.begin(Hold, 1);
                    } else {
                        self.begin(Mount, p.mount);
                    }
                }
            }
            Mount | Crest => {
                let mount = self.phase == Mount;
                let amount = if mount { 1. - t } else { t };
                let high = self.root(self.ladder.height);
                let vertical = smooth((amount * 2.).min(1.));
                let across = smooth((amount * 2. - 1.).max(0.));
                self.feet = self
                    .root(self.high())
                    .lerp(high, vertical)
                    .lerp(self.ledge(), across);
                self.grip = 1. - across;
                if end {
                    self.begin(if mount { Hold } else { Done(End::Top) }, 1);
                }
            }
            Up | Down => {
                let sign = if self.phase == Up { 1. } else { -1. };
                let target =
                    (self.start.y - self.ladder.base.y + sign * 2. * p.rung).clamp(0., self.high());
                self.feet = self.start.lerp(self.root(target), t);
                if end {
                    self.begin(Hold, 1);
                }
            }
            Slide => {
                self.speed = (self.speed + p.slide_accel / f32::from(HZ)).min(p.slide_speed);
                let y = (self.height() - self.speed / f32::from(HZ)).max(0.);
                self.feet = self.root(y) + self.out * (p.slide_offset * t);
                if y == 0. {
                    self.begin(StepOff, p.step_off);
                }
            }
            StepOff => {
                self.feet = self
                    .start
                    .lerp(self.root(0.) + self.out * p.slide_offset, t);
                self.grip = 1. - t;
                if end {
                    self.begin(Done(End::Bottom), 1);
                }
            }
            Hold | Done(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn settings() -> Profile {
        Profile {
            rung: 0.25,
            standoff: 0.4,
            exit_rise: 1.,
            landing_depth: 0.8,
            align_speed: 2.,
            min_slide: 1.5,
            slide_speed: 4.,
            slide_accel: 6.,
            slide_offset: 0.15,
            rail_half_width: 0.3,
            grip_depth: 0.02,
            grip_outset: 0.05,
            hand_limit: 1.6,
            foot_height: [0.25, 0.1],
            heel_depth: 0.05,
            foot_outset: 0.02,
            hand_height: 1.1,
            yaw_limit: 60.,
            min_pitch: -35.,
            max_pitch: 40.,
            cycle: 30,
            mount: 60,
            crest: 60,
            approach: 20,
            step_off: 12,
            blend: 15,
            hold: 18,
            slide_blend: 8,
        }
    }
    fn wall() -> Ladder {
        Ladder {
            id: 7,
            base: Vec3::new(-6., 2., 8.),
            height: 4.,
            outward: Vec3::X,
        }
    }
    fn start(p: Profile, end: End) -> Climber {
        let l = wall();
        Climber::new(
            p,
            l,
            end,
            l.base
                + match end {
                    End::Bottom => l.outward * p.standoff,
                    End::Top => Vec3::Y * l.height - l.outward * p.landing_depth,
                },
        )
        .unwrap()
    }
    fn run(c: &mut Climber, ticks: u16, axis: f32) {
        for _ in 0..ticks {
            let pose = c.tick(Some(wall()), axis, |_, _, _| true).unwrap();
            assert!(
                pose.feet.is_finite()
                    && pose
                        .hands
                        .iter()
                        .chain(pose.boots.iter())
                        .all(|v| v.is_finite())
            );
            assert!((0.0..=1.0).contains(&pose.weight));
        }
    }
    #[test]
    fn missing_surface_and_blocked_crest_are_reversible() {
        let p = settings();
        let mut c = start(p, End::Bottom);
        run(&mut c, p.blend + 6 * p.cycle, 1.);
        let checkpoint = c;
        assert_eq!(c.tick(None, 1., |_, _, _| true), Err(Stop::LostSurface));
        assert_eq!(
            c.tick(Some(Ladder { id: 8, ..wall() }), 1., |_, _, _| true),
            Err(Stop::LostSurface)
        );
        assert_eq!(
            c.tick(Some(wall()), f32::NAN, |_, _, _| true),
            Err(Stop::InvalidInput)
        );
        assert_eq!(c, checkpoint);
        let mut blocked = false;
        for _ in 0..p.crest {
            let before = c;
            let outcome = c.tick(Some(wall()), 1., |from, to, _| {
                from.y.max(to.y) + 1.8 <= 7.6
            });
            if outcome == Err(Stop::Obstructed) {
                assert_eq!(c, before);
                blocked = true;
                break;
            }
        }
        assert!(blocked);
        while c.phase == Phase::Crest && c.elapsed + 1 < c.duration {
            run(&mut c, 1, 1.);
        }
        let edge = c;
        assert_eq!(
            c.tick(Some(wall()), 1., |_, _, landing| landing != Some(End::Top)),
            Err(Stop::Obstructed)
        );
        assert_eq!(c, edge);
        run(&mut c, 1, 1.);
        let mut replay = checkpoint;
        run(&mut replay, p.crest, 1.);
        assert_eq!(replay, c);
        assert_eq!(c.phase, Phase::Done(End::Top));
    }

    #[test]
    fn reverse_from_top_with_taps_and_slide_cutoff() {
        let p = settings();
        let mut c = start(p, End::Top);
        run(&mut c, p.approach + p.mount, 0.);
        assert_eq!(c.phase, Phase::Hold);
        for _ in 0..3 {
            run(&mut c, 1, -1.);
            run(&mut c, p.cycle, 0.);
        }
        assert!((c.height() - p.min_slide).abs() < 1e-5);
        run(&mut c, p.hold, -1.);
        assert_eq!(c.phase, Phase::Down);
        run(&mut c, 200, -1.);
        assert_eq!(c.phase, Phase::Done(End::Bottom));
    }

    #[test]
    fn reject_unstable_or_nonfinite_geometry() {
        let mut p = settings();
        assert!(
            Climber::new(
                p,
                Ladder {
                    outward: Vec3::Y,
                    ..wall()
                },
                End::Top,
                Vec3::ZERO
            )
            .is_err()
        );
        assert!(Climber::new(p, wall(), End::Top, Vec3::ZERO).is_err());
        p.slide_accel = f32::NAN;
        assert!(p.validate().is_err());
    }

    #[test]
    #[ignore = "requires local scripts/ue_voyager_ladder.py --write fixture"]
    fn measured_climb_and_reverse_slide() {
        let raw = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../port_mounts/port-archives/voyager-fps/gameplay/ladder.bin"
        ))
        .unwrap();
        for n in 0..raw.len() {
            assert!(Profile::from_bytes(&raw[..n]).is_err());
        }
        let p = Profile::from_bytes(&raw).unwrap();
        let mut up = start(p, End::Bottom);
        assert_eq!(up.view(-108., 75.), Ok([-75., 45.]));
        run(&mut up, 21, 0.);
        let a = up.pose();
        assert_eq!(a.phase, Phase::Hold);
        assert!(a.hands[0].z > a.hands[1].z);
        assert!(
            (a.hands[0].distance(a.hands[1])
                - ((2. * (p.rail_half_width + p.grip_outset)).hypot(a.hands[0].y - a.hands[1].y)))
            .abs()
                < 1e-5
        );
        run(&mut up, 66, 1.);
        assert!((up.height() - 0.743).abs() < 1e-5);
        run(&mut up, 3 * 66 + 100, 1.);
        assert_eq!(up.phase, Phase::Done(End::Top));
        let mut down = Climber::new(p, wall(), End::Top, up.feet).unwrap();
        run(&mut down, 30 + 188, 0.);
        assert!((down.height() - 2.92).abs() < 1e-5);
        run(&mut down, 35, -1.);
        assert_eq!(down.phase, Phase::Hold);
        run(&mut down, 1, -1.);
        assert_eq!(down.phase, Phase::Slide);
        assert!((down.speed - 14. / 60.).abs() < 1e-5);
        run(&mut down, 18, -1.);
        assert!((down.speed - 4.2).abs() < 1e-5);
        run(&mut down, 100, -1.);
        assert_eq!(down.phase, Phase::Done(End::Bottom));
        assert_eq!(down.pose().weight, 0.);
        assert_eq!(down.feet.y, wall().base.y);
    }
}
