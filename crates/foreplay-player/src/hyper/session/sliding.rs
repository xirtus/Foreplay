// SPDX-License-Identifier: MPL-2.0
//! Grounded slide policy. Mirrors Evaluate (BP_MovementTransition_ToSlide,
//! BP_MovementTransition_FromSlide), GenerateWalkMove (BP_MovementMode_Slide)
//! and OnMovementModeChanged (AC_CH_Extended_Mover). Expedition still sweeps
//! against the same mounted floor, structures and crouch clearance.
use super::*;
use foreplay_physics::expedition::HZ;

const ENTER: u32 = 48;
const EXIT: u32 = 72;

#[derive(Clone, Copy, Debug, Deserialize)]
struct Rule {
    version: u8,
    gate: [f32; 2],
    cost: f32,
    boost: f32,
    turn: f32,
    angle: [f32; 2],
    speed: [f32; 4],
    accel: [f32; 2],
    brake: [f32; 2],
}

impl Rule {
    fn valid(self) -> bool {
        self.version == 1
            && (0.01..=100.).contains(&self.cost)
            && (0.01..=1.).contains(&self.boost)
            && (0.1..=10.).contains(&self.turn)
            && self.gate[0] > self.gate[1]
            && self.angle[0] < self.angle[1]
            && self.angle.iter().all(|v| (1.0..=70.).contains(v))
            && self
                .gate
                .into_iter()
                .chain(self.speed)
                .all(|v| (0.1..=20.).contains(&v))
            && self
                .accel
                .into_iter()
                .chain(self.brake)
                .all(|v| (0.1..=100.).contains(&v))
    }
    fn tuning(&self, ticks: u32, slope: f32, speed: f32) -> MovementTuning {
        let map = |a: f32, b: f32, v: f32| {
            a + (b - a) * ((v - self.angle[0]) / (self.angle[1] - self.angle[0])).clamp(0., 1.)
        };
        let boost = ticks < (self.boost * HZ as f32).round() as u32;
        let walk = if boost {
            self.speed[0]
        } else if slope > -self.angle[0] {
            self.speed[1]
        } else {
            map(self.speed[2], self.speed[3], -slope)
        };
        let acceleration = if speed > walk {
            map(self.brake[0], self.brake[1], slope)
        } else {
            self.accel[usize::from(!boost)]
        };
        MovementTuning {
            walk,
            sprint: walk,
            acceleration,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) enum State {
    Active { ticks: u32, fast: bool },
    Rise { ticks: u32, target: Exit },
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) enum Exit {
    Stand,
    Rest,
    Run,
    Sprint,
    Crouch,
}

#[derive(Debug, Default)]
pub(super) struct Drive {
    rule: Option<Rule>,
    pub(super) signature: u64,
    pub(super) from: u32,
    pub(super) state: Option<State>,
}

impl Drive {
    pub(super) fn load(dir: &Path) -> Result<Self, String> {
        let file = dir.join("motion/sliding.json");
        if !file.try_exists().map_err(|e| e.to_string())? {
            return Ok(Self::default());
        }
        let data = crate::hyper::bounded(&file, 64 << 10)?;
        let rule: Rule = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
        if !rule.valid() {
            return Err("Invalid slide settings".into());
        }
        Ok(Self {
            rule: Some(rule),
            signature: crate::hyper::fingerprint(0xcbf29ce484222325, &data),
            ..Self::default()
        })
    }
    pub(super) fn restore(&mut self, checkpoint: Option<(u64, State)>) -> Result<(), String> {
        if let Some((sig, state)) = checkpoint {
            if self.rule.is_none() || self.signature != sig {
                return Err("Slide profile changed".into());
            }
            self.state = Some(state)
        }
        Ok(())
    }
    pub(super) fn record(&self) -> Option<(u64, State)> {
        self.state.map(|s| (self.signature, s))
    }
    pub(super) fn digest(&self, h: u64) -> u64 {
        let tag = match self.state {
            None => return h,
            Some(State::Active { ticks, fast }) => u64::from(ticks) | (u64::from(fast) << 32),
            Some(State::Rise { ticks, target }) => u64::from(ticks) | ((2 + target as u64) << 32),
        };
        (h ^ self.signature ^ tag).wrapping_mul(0x100000001b3)
    }
}

impl Campaign {
    /// True during grounded propulsion. The recovery animation is separate.
    pub fn sliding(&self) -> bool {
        matches!(self.slide.state, Some(State::Active { .. }))
    }
    /// Animation role and normalized window time. Window selection is native
    /// presentation timing measured from the retained source motion tracks.
    pub fn slide_pose(&self) -> Option<(&'static str, f32)> {
        Some(match self.slide.state? {
            State::Active { ticks, fast } if ticks < ENTER => (
                if fast { "fast" } else { "enter" },
                ticks as f32 / ENTER as f32,
            ),
            State::Active { ticks, .. } => ("loop", (ticks - ENTER) as f32 / HZ as f32),
            State::Rise { ticks, target } => (
                match target {
                    Exit::Crouch => "crouch",
                    Exit::Stand => "stand",
                    Exit::Rest => "rest",
                    Exit::Run => "run",
                    Exit::Sprint => "sprint",
                },
                ticks as f32 / EXIT as f32,
            ),
        })
    }
    pub(super) fn slide_eligible(&self) -> bool {
        self.player.mode == Mode::Grounded
            && !self.player.mounted
            && self.ride.is_none()
            && !self.jet
    }
    pub(super) fn valid_slide(&self) -> bool {
        match self.slide.state {
            None => true,
            Some(s) => {
                self.slide_eligible()
                    && self.slide.rule.is_some()
                    && match s {
                        State::Active { ticks, .. } => {
                            ticks > 0
                                && ticks <= self.tick
                                && self.last_command.buttons & CROUCH != 0
                        }
                        State::Rise { ticks, .. } => ticks < EXIT && ticks < self.tick,
                    }
            }
        }
    }
    pub(super) fn slide_command(
        &self,
        movement: &mut Vec3,
        tuning: &mut MovementTuning,
        low: bool,
    ) -> Option<(State, f32)> {
        let rule = self.slide.rule?;
        if self.tick < self.slide.from || !self.slide_eligible() {
            return None;
        }
        let p = &self.player;
        let flat = p.velocity.with_y(0.);
        let speed = flat.length();
        let crouch = low && self.last_command.buttons & CROUCH != 0;
        let (age, fast, debit) = match self.slide.state {
            Some(State::Active { ticks, fast }) if crouch && speed > rule.gate[1] => {
                (ticks, fast, 0.)
            }
            Some(State::Active { .. }) => {
                let target = if movement.length_squared() < 0.01 {
                    if crouch { Exit::Rest } else { Exit::Stand }
                } else if crouch {
                    Exit::Crouch
                } else if self.last_command.buttons & SPRINT != 0 {
                    Exit::Sprint
                } else {
                    Exit::Run
                };
                return Some((State::Rise { ticks: 0, target }, 0.));
            }
            _ if crouch
                && speed > rule.gate[0]
                && self.play.slide_stamina() >= f64::from(rule.cost) =>
            {
                (0, speed > self.tuning.jog + 0.15, rule.cost)
            }
            Some(State::Rise { ticks, target }) if ticks + 1 < EXIT => {
                return Some((
                    State::Rise {
                        ticks: ticks + 1,
                        target,
                    },
                    0.,
                ));
            }
            _ => return None,
        };
        // Analog intent steers around the current heading. With no input the
        // body coasts. Reversal can't flip the velocity in a single tick.
        let axis = flat / speed;
        let intent = movement.with_y(0.).clamp_length_max(1.);
        let heading = axis.lerp(intent, rule.turn / HZ as f32).normalize_or(axis);
        // Signed directional grade sampled across the same floor triangle
        // field used for integration. Reject discontinuities at drop-offs.
        let floor = |s: f32| {
            let q = p.position + s * heading;
            self.floor.floor(q.x, q.z, p.position.y + 0.43)
        };
        let delta = floor(0.12) - floor(-0.12);
        let slope = if delta.abs() < 0.32 {
            delta.atan2(0.24).to_degrees()
        } else {
            0.
        };
        *movement = heading;
        *tuning = rule.tuning(age, slope, speed);
        Some((
            State::Active {
                ticks: age.saturating_add(1),
                fast,
            },
            debit,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn mount() -> Result<Campaign, String> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let p = Project::mount(&root)?;
        Campaign::open(&root, &p, p.showcase, Some("5434"))
    }
    #[test]
    #[ignore = "requires private Hyper movement rules"]
    fn sliding_gate_cost_and_signed_grade() -> Result<(), String> {
        let mut c = mount()?;
        let rule = c.slide.rule.ok_or("missing slide")?;
        assert!(rule.valid());
        assert_eq!(rule.tuning(23, 0., 4.).walk, 8.);
        assert_eq!(rule.tuning(24, 0., 8.).walk, 1.);
        let flat = rule.tuning(24, 0., 8.);
        let down = rule.tuning(24, -25., 6.);
        let up = rule.tuning(24, 25., 6.);
        assert_eq!(
            [
                flat.acceleration,
                down.walk,
                down.acceleration,
                up.acceleration
            ],
            [5., 6.5, 3., 12.5]
        );
        assert!(
            !Rule {
                gate: [2., 3.],
                ..rule
            }
            .valid()
        );
        let probe = |c: &Campaign| {
            let mut m = Vec3::NEG_Z;
            c.slide_command(&mut m, &mut MovementTuning::default(), true)
        };
        c.last_command.buttons = CROUCH;
        c.player.velocity = Vec3::NEG_Z * 3.8;
        assert!(probe(&c).is_none());
        c.player.velocity = Vec3::NEG_Z * 3.81;
        let (state, cost) = probe(&c).ok_or("entry refused")?;
        assert_eq!(cost, 5.);
        c.slide.state = Some(state);
        assert_eq!(probe(&c).unwrap().1, 0.);
        c.player.velocity = Vec3::NEG_Z * 2.;
        assert!(matches!(probe(&c), Some((State::Rise { .. }, 0.))));
        c.player.velocity = Vec3::NEG_Z * 4.;
        c.slide.state = None;
        c.play.debit_slide(c.play.slide_stamina() as f32 - 4.);
        assert!(probe(&c).is_none());
        c.slide.state = Some(state);
        c.player.mode = Mode::Airborne;
        assert!(!c.valid_slide());
        assert!(probe(&c).is_none());
        c.slide.state = None;
        assert!(
            c.slide
                .restore(Some((c.slide.signature ^ 1, state)))
                .is_err()
        );
        Ok(())
    }
    #[test]
    #[ignore = "requires private Hyper movement rules"]
    fn sliding_migration_and_profile_mismatch() -> Result<(), String> {
        let mut c = mount()?;
        let mut replay = None;
        sliding_tour(&mut c, |c, label| {
            if label == "boost" {
                replay = Some(c.export_replay().unwrap())
            }
        })?;
        let bytes = replay.ok_or("missing slide")?;
        let mut tape: Snapshot = serde_json::from_slice(&bytes).unwrap();
        let replay = c.verify_replay(&bytes)?;
        assert!(replay.sliding());
        tape.sliding_v1 = Some((c.slide.signature ^ 1, 0));
        assert!(
            c.verify_replay(&serde_json::to_vec(&tape).unwrap())
                .is_err()
        );
        let mut legacy = mount()?;
        legacy.slide.from = u32::MAX;
        for (n, cmd) in &tape.runs {
            for _ in 0..*n {
                legacy.step(*cmd)?;
            }
        }
        assert!(!legacy.sliding());
        tape.sliding_v1 = None;
        tape.digest = legacy.digest();
        let upgraded = c.verify_replay(&serde_json::to_vec(&tape).unwrap())?;
        assert_eq!(upgraded.slide.from, legacy.tick);
        assert_eq!(upgraded.digest(), legacy.digest());
        assert!(!upgraded.sliding());
        Ok(())
    }
}
