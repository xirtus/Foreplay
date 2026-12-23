// SPDX-License-Identifier: MPL-2.0
//! Wayfarer-only trail steed. The two mounted-project queries
//! AC_PC_Mounting_Abstract::Can Pawn Be Mounted and
//! AC_PS_Mounting_Listener_Abstract::Is Mounted both default to false.
//! All boarding, steering, shape and gait rules below are original.
use super::*;

const BOARD: u8 = 48;
const R: f32 = 0.48;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Transfer {
    bank: Vec3,
    tick: u8,
    leaving: bool,
}

/// World-space support and cyclic pose inputs for both the animal and rider.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Steed {
    pub feet: Vec3,
    pub yaw: f32,
    pub phase: f32,
    pub speed: f32,
    transition: Option<Transfer>,
    touched: bool,
}
impl Steed {
    fn dir(self) -> Vec3 {
        Vec3::new(self.yaw.sin(), 0., -self.yaw.cos())
    }
    fn side(self) -> Vec3 {
        self.dir().cross(Vec3::Y)
    }
    /// Eased contact fraction. Rider pelvis is placed above the pad once seated.
    pub fn seated(self) -> f32 {
        let Some(t) = self.transition else { return 1. };
        let u = f32::from(t.tick) / f32::from(BOARD);
        let f = u * u * (3. - 2. * u);
        if t.leaving { 1. - f } else { f }
    }
    fn rider(self) -> Vec3 {
        self.transition
            .map_or(self.feet, |t| t.bank.lerp(self.feet, self.seated()))
    }
    pub(super) fn parked(&mut self) {
        self.transition = None;
        self.speed = 0.;
    }
    pub(super) fn overlaps(self, p: Vec3, r: f32) -> bool {
        let d = p - self.feet;
        if !(-1.7..1.8).contains(&d.y) {
            return false;
        }
        let nearest = self.dir() * d.dot(self.dir()).clamp(-0.59, 1.29);
        (d - nearest).with_y(0.).length_squared() < (r + R).powi(2)
    }
    fn clear(self, g: &Campaign) -> bool {
        // Overlapping columns from rump to muzzle. The head and rider both
        // need overhead clearance. Hooves require a nearly level, dry deck.
        for offset in [-0.61, -0.14, 0.33, 0.8, 1.27] {
            let p = self.feet + self.dir() * offset;
            if g.floor.blocked_height(p, R, 2.9) || g.play.building_blocked(p, R) {
                return false;
            }
            for lateral in [-0.23, 0.23] {
                let q = p + self.side() * lateral;
                if (g.floor.floor(q.x, q.z, q.y + 0.36) - q.y).abs() > 0.23
                    || g.water_surface_at(q).is_some_and(|h| h > q.y + 0.05)
                {
                    return false;
                }
            }
        }
        true
    }
    fn crossing(self, g: &Campaign, bank: Vec3) -> bool {
        // Sweep before starting and during the crossing. A dynamic obstruction
        // sends the rider back to supported ground or the saddle.
        if !bank.is_finite() || bank.distance(self.feet) > 2.35 || self.overlaps(bank, RADIUS) {
            return false;
        }
        (0..=24).all(|i| {
            let q = bank.lerp(self.feet, i as f32 / 24.);
            (g.floor.floor(q.x, q.z, q.y + 0.36) - q.y).abs() < 0.16
                && !g.floor.blocked_height(q, RADIUS, 2.75)
                && !g.play.building_blocked(q, RADIUS)
        })
    }
    fn landing(self, g: &Campaign) -> Option<Vec3> {
        for side in [-1., 1.] {
            for along in [0., -0.4, 0.4] {
                let p = self.feet + self.side() * side * 1.24 + self.dir() * along;
                let q = p.with_y(g.floor.floor(p.x, p.z, p.y + 0.2));
                if self.crossing(g, q) {
                    return Some(q);
                }
            }
        }
        None
    }
}

impl Campaign {
    pub(super) fn seed_steed(&self) -> Option<Steed> {
        let a = self.arrivals.iter().find(|a| a.level == 5722)?;
        let spot = self.play.exhibit_doe()?;
        let mut animal = Steed {
            feet: Vec3::ZERO,
            yaw: a.yaw,
            phase: 0.,
            speed: 0.,
            transition: None,
            touched: false,
        };
        if !self.dir.join("motion/doe.fpa").is_file() || (spot - a.position).dot(animal.dir()) < 12.
        {
            return None;
        }
        let p = a.position + 7.5 * animal.dir() + 2.35 * animal.side();
        animal.feet = p.with_y(self.floor.floor(p.x, p.z, p.y + 0.25));
        (animal.feet.y > -50. && animal.clear(self)).then_some(animal)
    }
    pub fn trail_steed(&self) -> Option<Steed> {
        self.steed
    }
    fn can_board(&self, s: Steed) -> bool {
        let feet = self.player.position;
        self.slide_eligible()
            && !self.sliding()
            && !self.rolling()
            && !self.player.first_person
            && self.play.walking()
            && self.play.movement_scale() > 0.
            && self.play.respawn_seconds().is_none()
            && self.last_command.buttons & CROUCH == 0
            && (feet - s.feet).dot(s.side()).abs() > 0.74
            && s.crossing(self, feet)
            && s.clear(self)
    }
    pub fn ride_prompt(&self) -> Option<&'static str> {
        let s = self.steed?;
        if self.player.mounted {
            return Some(if let Some(t) = s.transition {
                if t.leaving {
                    "Wayfarer   •   Dismounting"
                } else {
                    "Wayfarer   •   Climbing aboard"
                }
            } else if s.speed > 0.15 {
                "Trail ride   •   W/S pace   A/D steer   Shift gallop   Release to stop"
            } else if s.landing(self).is_some() {
                "Trail ride   •   Look around   W/S pace   A/D steer   N dismount"
            } else {
                "Trail ride   •   Move to clear ground to dismount"
            });
        }
        if self.player.position.distance_squared(s.feet) > 16. {
            return None;
        }
        Some(if self.can_board(s) {
            "Wayfarer   •   N / semicolon ride the hart"
        } else {
            "Wayfarer   •   Approach the hart's side on foot in third person"
        })
    }
    pub(super) fn steed_control(&self, mut c: Command) -> Command {
        // Resolve a simultaneous panel/jetpack/ability edge before boarding.
        // A remote or ineligible ride request must not eat ordinary controls.
        if self
            .steed
            .is_some_and(|s| self.player.mounted || (c.buttons & MOUNT != 0 && self.can_board(s)))
        {
            c.buttons &= MOUNT | REAR | SPRINT | SHOULDER;
            c.slot = 0;
        }
        c
    }
    pub(super) fn step_steed(&mut self, c: Command) -> bool {
        let Some(mut s) = self.steed else {
            return false;
        };
        let toggle = c.buttons & MOUNT != 0;
        if !self.player.mounted {
            if !toggle || !self.can_board(s) {
                return false;
            }
            s.transition = Some(Transfer {
                bank: self.player.position,
                tick: 0,
                leaving: false,
            });
            s.touched = true;
            self.player.mounted = true;
        } else if toggle
            && s.speed <= 0.15
            && s.transition.is_none()
            && let Some(bank) = s.landing(self)
        {
            s.transition = Some(Transfer {
                bank,
                tick: 0,
                leaving: true,
            });
        }
        if let Some(mut t) = s.transition {
            t.tick += 1;
            if !s.crossing(self, t.bank) {
                t.tick = 0;
            }
            s.transition = Some(t);
            self.player.position = s.rider();
            self.player.velocity = Vec3::ZERO;
            // Preserve the approach view through transfer so that climbing
            // into the seat remains visible from the side.
            self.player.pitch = (self.player.pitch + c.look[1]).clamp(-1.43, 1.43);
            s.speed = 0.;
            if t.tick == 0 || t.tick == BOARD {
                self.player.mounted = s.seated() > 0.5;
                s.transition = None;
            }
        } else {
            let prior = self.player;
            let mut trial = prior;
            // At rest the camera is decoupled. Smoothly recenter only on
            // departure. Steering itself remains collision constrained.
            let orbit = c.movement[0] == 0. && c.movement[2] == 0. && s.speed <= 0.15;
            let turn = if orbit {
                0.
            } else {
                (c.movement[0] * 0.021 + c.look[0]).clamp(-0.032, 0.032)
            };
            let mut next = s;
            next.yaw = (s.yaw + turn).sin().atan2((s.yaw + turn).cos());
            if !next.clear(self) {
                next = s;
            }
            let power = c.movement[2];
            let sprint = power > 0. && c.buttons & SPRINT != 0;
            let scale = if power < 0. {
                0.21
            } else if sprint {
                0.86
            } else {
                0.53
            };
            let dir = next.dir();
            trial.velocity = dir * prior.velocity.dot(dir);
            let angle = next.yaw - trial.yaw;
            let pan = if orbit {
                c.look[0]
            } else {
                angle.sin().atan2(angle.cos()).clamp(-0.035, 0.035)
            };
            let report = trial.step(
                Input {
                    movement: dir * (power * scale),
                    sprint,
                    look: Vec2::new(pan, c.look[1]),
                    ..Default::default()
                },
                |x, z| self.floor.floor(x, z, s.feet.y + 0.36),
                |p, r| {
                    self.floor.blocked_height(p, r, 2.85)
                        || self.play.building_blocked(p, r)
                        || self.gates.as_ref().is_some_and(|g| g.blocked(p, r, 2.85))
                },
            );
            next.feet = trial.position;
            let delta = next.feet - s.feet;
            let travel = delta.dot(dir);
            // Subdivide translation and yaw so no extremity sweeps more than
            // about four centimetres between checks at maximum gallop.
            if report.valid
                && !report.blocked
                && trial.mode == Mode::Grounded
                && delta.length() < 0.12
                && (1..=4).all(|i| {
                    let a = i as f32 * 0.25;
                    let yaw = s.yaw + turn * a;
                    Steed {
                        feet: s.feet + delta * a,
                        yaw,
                        ..s
                    }
                    .clear(self)
                })
            {
                next.speed = trial.velocity.length();
                next.phase = (s.phase + travel / 3.6)
                    .rem_euclid(1.)
                    .min(1. - f32::EPSILON);
                self.player = trial;
                s = next;
            } else {
                self.player.velocity = Vec3::ZERO;
                s.speed = 0.;
            }
        }
        self.yaw = s.yaw;
        self.steed = Some(s);
        true
    }
    pub(super) fn steed_state(&self) -> Option<Steed> {
        self.steed.filter(|s| s.touched)
    }
    pub(super) fn restore_steed(&mut self, saved: Option<Steed>) -> Result<(), String> {
        let previous = self.steed;
        if let Some(s) = saved {
            if self.steed.is_none() || !s.touched {
                return Err("Missing Wayfarer trail rig".into());
            }
            self.steed = Some(s);
        }
        if !self.steed_valid() {
            self.steed = previous;
            return Err("Invalid trail steed".into());
        }
        Ok(())
    }
    pub(super) fn steed_valid(&self) -> bool {
        let Some(s) = self.steed_state() else {
            return !self.player.mounted;
        };
        if !s.feet.is_finite()
            || s.feet.abs().max_element() > 1e5
            || s.feet.y < -50.
            || !(0.0..1.).contains(&s.phase)
            || !(0.0..=11.).contains(&s.speed)
            || !(-3.15..=3.15).contains(&s.yaw)
            || (s.feet.y - self.floor.floor(s.feet.x, s.feet.z, s.feet.y + 0.36)).abs() > 0.02
            || !s.clear(self)
        {
            return false;
        }
        if !self.player.mounted {
            return s.transition.is_none() && s.speed == 0.;
        }
        self.player.mode == Mode::Grounded
            && !self.jet
            && !self.player.first_person
            && self.ride.is_none()
            && self.player.position.distance(s.rider()) < 0.001
            && (self.player.velocity.length() - s.speed).abs() < 0.001
            && s.transition.is_none_or(|t| {
                t.tick > 0 && t.tick < BOARD && s.speed == 0. && s.crossing(self, t.bank)
            })
    }
    pub(super) fn steed_digest(&self, mut h: u64) -> u64 {
        let Some(s) = self.steed_state() else {
            return h;
        };
        let mut value = |n: f32| {
            h = (h ^ u64::from(n.to_bits())).wrapping_mul(0x100000001b3);
        };
        for f in s
            .feet
            .to_array()
            .into_iter()
            .chain([s.speed, s.yaw, s.phase])
        {
            value(f);
        }
        if let Some(t) = s.transition {
            for f in t.bank.to_array() {
                value(f);
            }
            value(f32::from(t.tick) * if t.leaving { -1. } else { 1. });
        }
        h
    }
}
