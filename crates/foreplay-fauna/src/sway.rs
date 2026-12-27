//! Long hair that comes after the animal: a mane, the ruff of the cheeks, the
//! fringe under a belly.
//!
//! A hair is a thin beam held in the skin. How fast it springs back follows from
//! its length alone: one of 2 cm is stiff, one of 5 cm nods some seven times a second,
//! and a mane hangs and swings like a chain. Air holds it back. Where wool stands
//! under it, only what sticks out of the wool is free.

use crate::flesh::Body;
use crate::gait::Pose;
use bevy_math::Vec3;

const GRAVITY: f32 = 9.81;
/// A quarter of a hair's thickness times the speed of sound in it, m^2/s:
/// 80 um, as measured on people and bears, 4 GPa and 1300 kg/m^3 (Yang 2020,
/// Goldstein 2012, arXiv 1204.0371). GUESS that a cat's long hair is the same.
const BEAM: f32 = 0.25 * 80e-6 * 1754.0;
/// How fast still air takes the speed out of one such hair, 1/s: Lamb's drag on
/// a thin cylinder at 0.2 m/s. GUESS that in a coat the rubbing of hair on hair
/// makes up for the shelter hairs give each other.
const AIR: f32 = 17.0;
/// How much of the wind of its own running gets into the coat. GUESS.
const WIND: f32 = 0.10;
/// Shorter hair bends by less than a quarter of a millimetre.
const SHORT: f32 = 0.025;
/// The end of a hair goes no further than this share of its length. GUESS.
const REACH: f32 = 0.6;
/// How far it can be pressed into the coat under it. GUESS.
const PRESS: f32 = 0.10;
/// How much of the long hair of wild dogs stands in wool that holds it up:
/// the wool on the neck of a blue fox is 28 mm long, its long hair 49 (Korhonen
/// and Harri 1986). GUESS that a wolf's share is the same.
fn wool(name: &str) -> f32 {
    match name {
        "grey wolf" | "male grey wolf" | "coyote" | "red fox" => 0.57,
        _ => 0.0,
    }
}

/// How far along a lock each of its seven vertices is: see `Body::furred`.
const ALONG: [f32; 7] = [0.0, 0.0, 0.34, 0.34, 0.70, 0.70, 1.0];

/// One hair for each place where it is long, or one lock of a furred body.
#[derive(Clone, Debug)]
struct Strand {
    /// The vertex it grows from, or the first of its lock.
    root: u32,
    lock: bool,
    long: f32,
    /// How much of that is free to swing.
    free: f32,
    /// Spring rate over mass, 1/s^2.
    stiff: f32,
    at: Vec3,
    speed: Vec3,
    pace: Vec3,
    off: Vec3,
    vel: Vec3,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Sway {
    strands: Vec<Strand>,
}

/// Square of how fast hair of this length swings, 1/s^2.
fn stiff(long: f32) -> f32 {
    (3.516 * BEAM / (long * long)).powi(2) + 1.5 * GRAVITY / long
}

impl Sway {
    pub(crate) fn new(name: &str, body: &Body) -> Self {
        let bare = 1.0 - wool(name);
        let strand = |root: usize, lock: bool, long: f32| {
            let o = Vec3::ZERO;
            let free = long * bare;
            Strand { root: root as u32, lock, long, free, stiff: stiff(free), at: o, speed: o, pace: o, off: o, vel: o }
        };
        let v = &body.vertices;
        // What streams already has a swing of its own.
        let strands = if body.locks.is_empty() {
            (0..v.len()).filter(|&i| v[i].hair * bare > SHORT && v[i].loose == 0.0).map(|i| strand(i, false, v[i].hair)).collect()
        } else {
            let first = body.locks.iter().flat_map(|l| (l.start as usize..l.end as usize).step_by(7));
            first
                .map(|i| strand(i, true, (0.5 * (v[i].pos + v[i + 1].pos)).distance(v[i + 6].pos)))
                .filter(|s| s.free > SHORT && v[s.root as usize].loose == 0.0)
                .collect()
        };
        Self { strands }
    }

    /// How far the end of the hair on every vertex is from where the skin holds
    /// it, metres.
    pub(crate) fn tips(&self, count: usize) -> Vec<Vec3> {
        let mut all = vec![Vec3::ZERO; count];
        self.strands.iter().filter(|s| !s.lock).for_each(|s| all[s.root as usize] = s.off);
        all
    }

    /// How long the free part of each is and how far its end is away, metres.
    #[cfg(test)]
    pub(crate) fn ends(&self) -> impl Iterator<Item = (f32, Vec3)> + '_ {
        self.strands.iter().map(|s| (s.free, s.off))
    }

    /// On to the next moment, `ticks` shares of the way there. `all` is the skin
    /// as it is by then.
    pub(crate) fn go(&mut self, body: &Body, pose: &Pose, all: &[(Vec3, Vec3, Vec3)], ticks: &[f32], tick: f32, dt: f32, fresh: bool) {
        let share = 1.0 - (-tick / super::EVEN).exp();
        for s in &mut self.strands {
            let i = s.root as usize;
            let (p, n, g) = all[i];
            // Where its end is held, turned with the skin.
            let at = if s.lock { all[i + 6].0 } else { p + g * s.long };
            let turn = pose.joints[usize::from(body.vertices[i].bones[0])].0;
            // Its shape at rest already hangs: only what differs pulls.
            let pull = Vec3::NEG_Y * GRAVITY - turn * (Vec3::NEG_Y * GRAVITY);
            if fresh || s.at.distance(at) > 60.0 * dt {
                (s.speed, s.pace, s.vel) = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
                s.off = pull / s.stiff;
            } else {
                let speed = (at - s.at) / dt;
                let reach = REACH * s.free;
                for t in ticks {
                    let goal = s.speed.lerp(speed, *t);
                    let pace = s.pace + ((goal - s.pace) * share).clamp_length_max(super::HARDEST * tick);
                    let kick = s.pace - pace;
                    s.pace = pace;
                    let k = s.stiff * (1.0 + 2.0 * (s.off.length() / reach).powi(2));
                    let force = pull - pace * (AIR * WIND);
                    s.vel = (s.vel + kick + (force - s.off * k) * tick) / (1.0 + AIR * tick);
                    s.off += s.vel * tick;
                    // It lies on the coat and does not go into it.
                    let deep = s.off.dot(n) + PRESS * s.free;
                    if deep < 0.0 {
                        s.off -= n * deep;
                        s.vel -= n * s.vel.dot(n).min(0.0);
                    }
                }
                s.speed = speed;
            }
            s.off = s.off.clamp_length_max(REACH * s.free);
            s.at = at;
        }
    }

    /// Bends the locks of a furred body.
    pub(crate) fn bend(&self, all: &mut [(Vec3, Vec3, Vec3)], amount: f32) {
        for s in self.strands.iter().filter(|s| s.lock) {
            for (v, along) in all[s.root as usize..].iter_mut().zip(ALONG) {
                v.0 += s.off * (along * along * amount);
            }
        }
    }
}
