use super::{FAT, SKIN, SINEW, bones::Piece, grained, nearest, red};
use crate::coat::{noise, smooth};
use crate::flesh::{each, field};
use crate::gait::Pose;
use crate::muscle::Muscle;
use crate::plan::{Flesh, Plan};
use bevy_math::{IVec3, Quat, Vec2, Vec3, ivec3, vec3};

/// What lies under the skin at any place of a hoofed animal at rest, for teeth that go deep:
/// give it to `foreplay_rive::Meat`.
pub struct Under {
    flesh: Vec<Flesh>,
    bones: Vec<Piece>,
    muscles: Vec<Muscle>,
    size: f32,
    mm: f32,
    seed: u64,
    lies: Option<Lies>,
}

/// Where places of the lying body were at rest: a grid of how far they are from a stiff turn.
struct Lies {
    low: Vec3,
    n: IVec3,
    /// Back to rest by the thigh or whatever bone holds the middle.
    turn: Quat,
    now: Vec3,
    was: Vec3,
    off: Vec<Vec3>,
}

impl Lies {
    const CELL: f32 = 0.025;

    fn rest(&self, p: Vec3) -> Vec3 {
        let v = ((p - self.low) / Self::CELL).clamp(Vec3::ZERO, (self.n - 2).as_vec3() + 0.999);
        let (i, f) = (v.floor().as_ivec3(), v.fract());
        let mut off = Vec3::ZERO;
        for k in 0..8 {
            let c = ivec3(k & 1, k >> 1 & 1, k >> 2 & 1);
            let w = Vec3::select(c.cmpeq(IVec3::ONE), f, 1.0 - f).element_product();
            let j = i + c;
            off += w * self.off[(j.x + self.n.x * (j.y + self.n.y * j.z)) as usize];
        }
        self.was + self.turn * (p - self.now) + off
    }
}

/// The muscle at a place.
#[derive(Clone, Copy, Debug)]
pub struct Fibre {
    pub name: &'static str,
    pub which: usize,
    /// Which way its fibres run.
    pub along: Vec3,
    /// How clear of the next muscle it is: 0 at the seam.
    pub seam: f32,
}

impl Plan {
    /// Flesh, muscles and bones, to be asked place by place.
    pub fn under(&self) -> Under {
        let size = self.skin.size;
        let mut drawn = self.clone();
        drawn.scale(1.0 / size);
        drawn.skin.size = 1.0;
        Under { bones: drawn.hoofed_bones(), muscles: drawn.muscles(), mm: drawn.hip / 1.24 * 1e-3, seed: drawn.seed, flesh: drawn.flesh, size, lies: None }
    }
}

impl Under {
    /// Asks only for places in this box, metres at rest: much quicker.
    pub fn within(mut self, low: Vec3, high: Vec3) -> Self {
        let (low, high) = (low / self.size, high / self.size);
        let (middle, reach) = (0.5 * (low + high), 0.5 * low.distance(high));
        self.flesh.retain(|f| f.distance(middle) < reach + f.soft.abs() + 0.08);
        self.bones.retain(|b| b.at_least(middle) < reach + 0.03);
        self
    }

    /// From now on places are given as the animal lies in this pose, in the world, round `middle`.
    pub fn lying(mut self, plan: &Plan, pose: &Pose, middle: Vec3, reach: f32) -> Self {
        let rest: Vec<Vec3> = plan.bones.iter().map(|b| b.head).collect();
        let to = |p: Vec3| {
            let (bones, weights) = plan.hung_on(p);
            (0..4).map(|k| (bones[k] as usize, weights[k])).map(|(b, w)| (pose.joints[b].1 + pose.joints[b].0 * (p - rest[b])) * w).sum::<Vec3>()
        };
        // The bone that brings the middle back best.
        let back = |b: usize, p: Vec3| rest[b] + pose.joints[b].0.inverse() * (p - pose.joints[b].1);
        let own = (0..rest.len()).min_by(|&a, &b| to(back(a, middle)).distance(middle).total_cmp(&to(back(b, middle)).distance(middle))).unwrap_or(0);
        let n = IVec3::splat((2.0 * reach / Lies::CELL).ceil() as i32 + 1);
        let low = middle - reach;
        let turn = pose.joints[own].0.inverse();
        let off = each((n.x * n.y * n.z) as usize, |i| {
            let i = i as i32;
            let p = low + ivec3(i % n.x, i / n.x % n.y, i / n.x / n.y).as_vec3() * Lies::CELL;
            let first = back(own, p);
            let mut q = first;
            for _ in 0..8 {
                q -= turn * (to(q) - p) * 0.8;
            }
            if (to(q) - p).length() < 0.01 { q - first } else { Vec3::ZERO }
        });
        self.lies = Some(Lies { low, n, turn, now: pose.joints[own].1, was: rest[own], off });
        let (a, b) = (0..8).map(|k| self.rest(middle + reach * vec3((k & 1) as f32 * 2.0 - 1.0, (k >> 1 & 1) as f32 * 2.0 - 1.0, (k >> 2 & 1) as f32 * 2.0 - 1.0))).fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(p), b.max(p)));
        self.within(a, b)
    }

    /// Where a place was at rest.
    pub fn rest(&self, p: Vec3) -> Vec3 {
        self.lies.as_ref().map_or(p, |l| l.rest(p))
    }

    /// Metres from the under side of the skin inwards, below 0 outside.
    pub fn deep(&self, p: Vec3) -> f32 {
        (-field(&self.flesh, self.rest(p) / self.size) - SKIN * self.mm) * self.size
    }

    /// Metres to the nearest bone, below 0 in it.
    pub fn bone(&self, p: Vec3) -> f32 {
        let p = self.rest(p) / self.size;
        self.bones.iter().filter(|b| b.at_least(p) < 0.10).map(|b| b.distance(p)).fold(0.10, f32::min) * self.size
    }

    pub fn fibre(&self, p: Vec3) -> Fibre {
        let p = self.rest(p) / self.size;
        let (_, _, seam, which) = nearest(&self.muscles, p);
        let m = &self.muscles[which];
        // Along it, its own measure grows fastest.
        let e = 0.004;
        let far = |p: Vec3| m.fibre(p).0[0];
        let along = Vec3::from([Vec3::X, Vec3::Y, Vec3::Z].map(|a| far(p + a * e) - far(p - a * e)));
        let along = along.normalize_or(m.way());
        Fibre { name: m.name, which, along: self.lies.as_ref().map_or(along, |l| l.turn.inverse() * along), seam }
    }

    /// The colour of the flesh there, how much a bundle of fibres stands out, and where it is
    /// across them. `outside` is 1 on what lay right under the skin.
    pub fn look(&self, p: Vec3, outside: f32) -> (Vec3, f32, Vec2) {
        let deep = self.deep(p) / self.size / self.mm;
        let (p, s) = (self.rest(p) / self.size, self.seed);
        let (at, _, seam, who) = nearest(&self.muscles, p);
        let (on, grain) = grained(at, who, s);
        let blot = noise(p * 13.0, s + 80) + 0.5 * noise(p * 41.0, s + 81);
        let fat = 2.4 + 2.2 * smooth(-0.3, 0.6, noise(p * 3.0, s + 82)) + 0.35 * blot;
        let is_fat = smooth(fat + 1.6, fat - 0.8, deep).max(0.75 * outside * smooth(0.1, 0.7, blot));
        let sheen = vec3(0.50, 0.30, 0.26).lerp(FAT, smooth(-0.25, 0.45, noise(p * 7.5, s + 88) + 0.4 * blot));
        // The sheet between two muscles is thin, and stays on in streaks where they were torn apart.
        let streak = smooth(0.05, 0.6, noise(vec3(on.x * 90.0, on.y * 90.0, at[0] * 5.0), s + 87));
        let c = red(p, grain, 1.0, s).lerp(SINEW, 0.42 * streak * smooth(0.06, 0.01, seam));
        let c = c.lerp(sheen, 0.88 * is_fat);
        // The thin sheet over a muscle lets the red through.
        (c.lerp(SINEW, 0.22 * outside * (1.0 - is_fat)), grain * (1.0 - is_fat), on)
    }
}
