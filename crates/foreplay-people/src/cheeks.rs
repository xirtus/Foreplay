// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Cheeks that come after the head: they wobble when somebody runs, lands or
//! is hit, hang back when somebody lies down, and hold still when nothing
//! happens. Two soft masses, cheap enough for everybody in a street;
//! [`crate::Jiggle`] moves the whole body, cheeks as well, and needs no help.
//!
//! How fast they swing follows from how thick they are, by the same rule as
//! the rest of the flesh; full cheeks go further and slower than hollow ones,
//! and old skin lets them go further still.

use crate::basis::Basis;
use crate::jiggle::{fat_share, slack_at, FAT};
use crate::person::Person;
use bevy_math::{Quat, Vec3};

const TICK: f32 = 1.0 / 240.0;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);
/// Metres of soft flesh in the middle of an ordinary cheek. GUESS: about what
/// forensic depth tables give between the back teeth and the skin.
const THICK: f32 = 0.018;
/// Damping, as a share of what would stop any swing. GUESS.
const DAMPING: f32 = 0.22;
/// Into the teeth and off them it gives less than along them. GUESS.
const PRESS: f32 = 2.5;
/// No cheek goes further than this share of its thickness. GUESS.
const REACH: f32 = 0.38;
/// How much a full smile tightens it. GUESS.
const TAUT: f32 = 2.0;

/// How much of a cheek each vertex is, 0..1: most beside the corners of the
/// mouth, nothing at the eyes, nose, lips, ears and the edge of the jaw.
pub(crate) fn cheek_share(b: &Basis) -> Vec<f32> {
    let eye = b.joints.iter().position(|j| j.name == "l_eye").map_or([0.032, 1.625, 0.105], |i| b.joint_rest[i]);
    let fade = |x: f32, none: f32, all: f32| {
        let s = ((x - none) / (all - none)).clamp(0.0, 1.0);
        s * s * (3.0 - 2.0 * s)
    };
    b.base
        .iter()
        .map(|p| {
            let (side, down) = (p[0].abs(), eye[1] - p[1]);
            fade(side, 0.024, 0.044) * fade(side, 0.078, 0.062) * fade(down, 0.024, 0.052) * fade(down, 0.112, 0.082) * fade(p[2], 0.035, 0.075)
        })
        .collect()
}

/// Metres of soft flesh in the middle of this person's cheeks.
pub(crate) fn cheek_depth(person: &Person) -> f32 {
    THICK * (1.0 + 1.6 * (fat_share(&person.recipe) - 0.24)).clamp(0.6, 1.5)
}

#[derive(Clone, Debug, Default)]
struct Cheek {
    /// Its middle and which way it faces, from the skull's joint at rest.
    middle: Vec3,
    out: Vec3,
    /// Where it is from its place and how fast it goes, as the skull sees it.
    off: Vec3,
    vel: Vec3,
    last: Vec3,
    speed: Vec3,
}

/// Both cheeks of one person. Keeps their swing between frames.
#[derive(Clone, Debug)]
pub struct Cheeks {
    /// 1 is true to life, 0 is off.
    pub amount: f32,
    share: Vec<(u32, u8, f32)>,
    sides: [Cheek; 2],
    /// Spring rate over mass, 1/s^2.
    stiff: f32,
    reach: f32,
    left: f32,
    started: bool,
}

impl Cheeks {
    /// `None` for a body without a skull.
    #[must_use]
    pub fn new(person: &Person) -> Option<Self> {
        let skull = (0..person.anatomy.bones().len()).find(|i| person.anatomy.bone_name(*i) == Some("skull"))?;
        let [x, y, z, _] = person.anatomy.bones()[skull].head;
        let skull = Vec3::new(x, y, z);
        let rest = &person.body.rest_positions;
        let share: Vec<(u32, u8, f32)> =
            cheek_share(Basis::builtin()).into_iter().enumerate().filter(|s| s.1 > 0.004).map(|(i, s)| (i as u32, u8::from(rest[i][0] < 0.0), s)).collect();
        let sides = [0u8, 1].map(|k| {
            let (sum, w) = share.iter().filter(|s| s.1 == k).fold((Vec3::ZERO, 0.0), |(v, w), s| (v + Vec3::from(rest[s.0 as usize]) * s.2, w + s.2));
            let middle = sum / f32::max(w, 1e-6) - skull;
            Cheek { middle, out: Vec3::new(middle.x, 0.0, middle.z.max(0.0)).normalize_or(Vec3::Z), ..Cheek::default() }
        });
        let slack = slack_at(&person.recipe.life());
        let depth = cheek_depth(person);
        let stiff = (std::f32::consts::FRAC_PI_2 / depth).powi(2) * FAT / (1.0 + 0.5 * slack);
        Some(Self { amount: 1.0, share, sides, stiff, reach: REACH * depth * (1.0 + 0.3 * slack), left: 0.0, started: false })
    }

    /// Swings per second.
    #[must_use]
    pub fn frequency(&self) -> f32 {
        self.stiff.sqrt() / std::f32::consts::TAU
    }

    /// Starts over with settled cheeks, for a cut or a teleport.
    pub fn reset(&mut self) {
        self.started = false;
    }

    /// Moves them on by `dt` seconds with a skull that is now at `at`, turned
    /// by `turn` from rest, both in the world. `taut`: 0 for a loose face, 1
    /// for a full smile.
    pub fn step(&mut self, at: Vec3, turn: Quat, taut: f32, dt: f32) {
        let stiff = self.stiff * (1.0 + TAUT * taut.clamp(0.0, 1.0));
        let damp = 2.0 * DAMPING * stiff.sqrt();
        let back = turn.inverse();
        // The shape already has what gravity does to somebody upright.
        let pull = back * GRAVITY - GRAVITY;
        let still = |c: &Cheek| (pull / stiff - c.out * (c.out.dot(pull) / stiff * (1.0 - 1.0 / PRESS))).clamp_length_max(self.reach);
        let far = self.sides[0].last.distance(at + turn * self.sides[0].middle);
        if !self.started || !(1e-6..=0.25).contains(&dt) || far > 60.0 * dt {
            if !self.started || dt != 0.0 {
                for c in &mut self.sides {
                    (c.off, c.vel, c.speed) = (still(c), Vec3::ZERO, Vec3::ZERO);
                    c.last = at + turn * c.middle;
                }
                (self.left, self.started) = (0.0, true);
            }
            return;
        }
        let ticks = ((self.left + dt + 1e-7) / TICK) as usize;
        for c in &mut self.sides {
            let now = at + turn * c.middle;
            let speed = (now - c.last) / dt;
            // Between frames the speed goes evenly from the last to this.
            let kick = back * (c.speed - speed) * (TICK / dt);
            for _ in 0..ticks {
                let u = c.off;
                // Loose about rest, firm at the end.
                let k = stiff * (1.0 + 2.0 * (u.length() / self.reach).powi(2));
                let force = pull - u * k - c.out * (c.out.dot(u) * (PRESS - 1.0) * k);
                c.vel = (c.vel + kick + force * TICK) / (1.0 + damp * TICK);
                let next = u + c.vel * TICK;
                c.off = next.clamp_length_max(self.reach);
                if c.off != next {
                    c.vel = (c.off - u) / TICK;
                }
            }
            (c.last, c.speed) = (now, speed);
        }
        self.left = (self.left + dt - ticks as f32 * TICK).max(0.0);
    }

    /// Moves the cheeks of a skin whose skull is turned by `turn` from rest.
    pub fn lay(&self, skin: &mut [[f32; 3]], turn: Quat) {
        let off = self.sides.each_ref().map(|c| turn * (c.off + c.vel * self.left).clamp_length_max(self.reach) * self.amount);
        for &(i, k, s) in &self.share {
            let p = &mut skin[i as usize];
            *p = (Vec3::from(*p) + off[usize::from(k)] * s).to_array();
        }
    }

    /// How far each cheek is from its place, left then right, as the skull
    /// sees it, metres.
    #[must_use]
    pub fn offsets(&self) -> [Vec3; 2] {
        self.sides.each_ref().map(|c| c.off * self.amount)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::person::PersonRecipe;

    fn cheeks(kg: f32) -> Cheeks {
        Cheeks::new(&Person::new(&PersonRecipe { variety: 0.0, ..PersonRecipe::man(0, 1.78, kg) }).unwrap()).unwrap()
    }

    /// The furthest they go and how often they turn back, with the skull at height `y(t)`.
    fn film(c: &mut Cheeks, fps: f32, secs: f32, y: impl Fn(f32) -> f32) -> Vec<f32> {
        c.reset();
        (0..(secs * fps) as usize)
            .map(|f| {
                c.step(Vec3::Y * y(f as f32 / fps), Quat::IDENTITY, 0.0, 1.0 / fps);
                c.offsets()[0].y
            })
            .collect()
    }
    fn most(v: &[f32]) -> f32 {
        v.iter().fold(0.0, |a, b| a.max(b.abs()))
    }

    #[test]
    fn a_landing_swings_and_settles() {
        let mut c = cheeks(78.0);
        // Falling at 3 m/s, stopped by the legs in an eighth of a second.
        let y = |t: f32| if t < 0.5 { -3.0 * t } else { let s = (t - 0.5).min(0.125); -1.5 - 3.0 * s + 12.0 * s * s };
        let v = film(&mut c, 60.0, 2.0, y);
        println!("{} Hz, lands {} mm", c.frequency(), 1e3 * most(&v));
        assert!((4.0..14.0).contains(&c.frequency()));
        assert!((0.002..0.007).contains(&most(&v)), "{}", most(&v));
        assert!(most(&v[90..]) < 1e-4, "{}", most(&v[90..]));
    }

    #[test]
    fn running_shows_more_than_walking_and_full_cheeks_more_than_hollow() {
        // The head goes up and down 7 cm running and 3 cm walking.
        let run = |t: f32| 0.035 * (std::f32::consts::TAU * 2.8 * t).sin();
        let walk = |t: f32| 0.015 * (std::f32::consts::TAU * 1.9 * t).sin();
        let far = |kg: f32, y: &dyn Fn(f32) -> f32| most(&film(&mut cheeks(kg), 60.0, 2.0, y)[30..]);
        let (r, w, lean, full) = (far(78.0, &run), far(78.0, &walk), far(58.0, &run), far(120.0, &run));
        println!("run {r} walk {w} lean {lean} full {full}");
        assert!(w < 0.0012 && r > 2.0 * w && lean < r && r < full, "{r} {w} {lean} {full}");
    }

    #[test]
    fn the_frame_rate_and_steady_travel_change_nothing() {
        let run = |t: f32| 0.035 * (std::f32::consts::TAU * 2.8 * t).sin();
        let mut c = cheeks(90.0);
        let base = film(&mut c, 120.0, 2.0, run);
        let slow = film(&mut c, 40.0, 2.0, run);
        let gone = film(&mut c, 120.0, 2.0, |t| run(t) + 8.0 * t);
        let off = slow.iter().enumerate().skip(20).map(|(i, v)| (v - base[3 * i]).abs()).fold(0.0, f32::max);
        let far = gone.iter().zip(&base).skip(120).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        println!("{off} {far}");
        assert!(off < 6e-4 && far < 1e-5, "{off} {far}");
    }

    #[test]
    fn only_cheeks_move() {
        let p = Person::new(&PersonRecipe::woman(3, 1.66, 62.0)).unwrap();
        let mut c = Cheeks::new(&p).unwrap();
        let lying = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        c.step(Vec3::ZERO, lying, 0.0, 0.0);
        let mut skin = p.body.rest_positions.clone();
        c.lay(&mut skin, Quat::IDENTITY);
        let moved = skin.iter().zip(&p.body.rest_positions).filter(|(a, b)| a != b).count();
        // On the back they sink towards the ears.
        assert!(c.offsets().iter().all(|o| o.z < -5e-4), "{:?}", c.offsets());
        println!("{moved} of {} vertices, {:?}", skin.len(), c.offsets());
        assert!(moved > 60 && moved < skin.len() / 8, "{moved}");
    }
}
