//! What a body does about a situation it was never shown: many soft pulls choose the
//! response, and the movement for it grows out of the nearest learned ones.
//!
//! A situation is a few numbers: how high the thing lies, how far off, how heavy, how soon it
//! hits. Every [`Response`] (duck, catch, turn away) has [`Bell`]s in that space, soft hills
//! of how much a situation calls for it. [`Reacts`] lets them compete: responses that want
//! the same part of the body push each other out, those that do not go on together, so eyes,
//! arms and feet may each answer something else. What is going on holds its place until
//! something pulls clearly harder; nobody dithers between two that pull alike.
//!
//! How the chosen thing is done comes from a [`Family`]: takes of one kind of movement, each
//! with the situation it was done in. For a new situation it says how much of each take to
//! use, so that a take comes out as it was in its own situation, and what lies between them
//! in between (universal kriging with a Gaussian covariance: Matheron 1969; for movements
//! as "geostatistical motion interpolation": Mukai and Kuriyama 2005,
//! 10.1145/1073204.1073313). It also says how [strange](Mix::strange) the situation is: 0
//! at a take, near 1 far from all of them, where nothing it knows can be trusted.
//!
//! The mix is of shapes only. Hands and feet are then put where they belong ([`crate::ik`],
//! [`crate::comfort`]), and [`crate::flow::Flow`] carries the body into it from whatever it
//! was doing, in balance.
//!
//! ```
//! use foreplay_motion::invent::{Bell, Reacts, Response, part};
//! // A ball comes: how high (m), and in how many seconds.
//! let all = [
//!     Response { parts: part::TRUNK | part::LEGS, bells: vec![Bell::new([1.6, 0.4], [0.25, 0.3], 1.0)] },
//!     Response { parts: part::ARMS, bells: vec![Bell::new([1.2, 0.7], [0.35, 0.4], 0.9)] },
//! ];
//! let mut body = Reacts::new(&all, 7);
//! for _ in 0..60 {
//!     body.step(1.0 / 60.0, &all, &[1.7, 0.4]);
//! }
//! assert_eq!(body.strongest(), Some(0));
//! ```

use bevy_math::{Quat, Vec3};

/// Parts of the body that a response needs.
pub mod part {
    pub const EYES: u8 = 1;
    pub const HEAD: u8 = 2;
    pub const TRUNK: u8 = 4;
    pub const ARM_L: u8 = 8;
    pub const ARM_R: u8 = 16;
    pub const LEGS: u8 = 32;
    pub const ARMS: u8 = ARM_L | ARM_R;
    pub const ALL: u8 = 63;
}

/// A soft hill over situations of `N` numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bell<const N: usize> {
    pub at: [f32; N],
    /// How far off its middle it has fallen to 0.61. Infinite where a number does not matter.
    pub wide: [f32; N],
    /// Its height. Below 0 it keeps from doing it.
    pub pull: f32,
}

impl<const N: usize> Bell<N> {
    #[must_use]
    pub fn new(at: [f32; N], wide: [f32; N], pull: f32) -> Self {
        Self { at, wide, pull }
    }

    #[must_use]
    pub fn height(&self, x: &[f32; N]) -> f32 {
        self.pull * bell(&self.at, x, &self.wide)
    }
}

fn bell<const N: usize>(a: &[f32; N], b: &[f32; N], wide: &[f32; N]) -> f32 {
    (-0.5 * (0..N).map(|k| ((a[k] - b[k]) / wide[k]).powi(2)).sum::<f32>()).exp()
}

/// One thing a body can do.
#[derive(Clone, Debug, PartialEq)]
pub struct Response<const N: usize> {
    /// What it needs, of [`part`].
    pub parts: u8,
    pub bells: Vec<Bell<N>>,
}

impl<const N: usize> Response<N> {
    /// How much a situation calls for it, 0 or more.
    #[must_use]
    pub fn pull(&self, x: &[f32; N]) -> f32 {
        self.bells.iter().map(|b| b.height(x)).sum::<f32>().max(0.0)
    }
}

/// Something new must pull so many times harder than what is going on to take its place.
const HOLDS: f32 = 1.35;
/// How fast a response with a pull of 1 comes up (1/s): from nothing to nine tenths in about a
/// quarter of a second. Our own choice, near the time people need to move on what they see.
const QUICK: f32 = 31.0;
/// A response that is not going on keeps so much, from which it can come up again.
const EMBER: f32 = 0.004;
/// How much people differ in what they rather do.
const TASTE: f32 = 0.12;

/// How strongly somebody does each of their responses right now.
#[derive(Clone, Debug)]
pub struct Reacts {
    strong: Vec<f32>,
    taste: Vec<f32>,
}

impl Reacts {
    /// `person` sets what they rather do, and is the same each time.
    #[must_use]
    pub fn new<const N: usize>(all: &[Response<N>], person: u64) -> Self {
        let taste = (0..all.len() as u64).map(|i| {
            let mut h = (person ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15)).wrapping_add(0x9e37_79b9_7f4a_7c15);
            h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            1.0 + TASTE * (((h ^ (h >> 31)) >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
        });
        Self { strong: vec![EMBER; all.len()], taste: taste.collect() }
    }

    /// `dt` seconds later, in the situation `x`. Gives how strongly each is done, 0 to 1.
    pub fn step<const N: usize>(&mut self, dt: f32, all: &[Response<N>], x: &[f32; N]) -> &[f32] {
        let pulls: Vec<f32> = all.iter().zip(&self.taste).map(|(r, t)| (r.pull(x) * t).min(1.0)).collect();
        // Each grows as it is pulled and is held down by itself and by all that want the same
        // part of the body (generalised Lotka-Volterra, solved exactly for each step).
        let steps = (dt * 240.0).ceil().max(1.0);
        let h = QUICK * dt / steps;
        for _ in 0..steps as usize {
            let was = self.strong.clone();
            for (i, s) in self.strong.iter_mut().enumerate() {
                let held: f32 = (0..was.len()).filter(|&k| k != i && all[k].parts & all[i].parts != 0).map(|k| HOLDS * was[k]).sum();
                let grows = pulls[i] - held;
                // ds/dt = s (grows - s)
                let e = (grows * h).clamp(-20.0, 20.0).exp();
                let by = if grows.abs() < 1e-4 { h } else { (e - 1.0) / grows };
                *s = (*s * e / (1.0 + *s * by)).clamp(EMBER, 1.0);
            }
        }
        &self.strong
    }

    /// How strongly each is done, 0 to 1.
    #[must_use]
    pub fn strong(&self) -> &[f32] {
        &self.strong
    }

    /// What is done most, if anything is.
    #[must_use]
    pub fn strongest(&self) -> Option<usize> {
        (0..self.strong.len()).max_by(|&a, &b| self.strong[a].total_cmp(&self.strong[b])).filter(|&i| self.strong[i] > 0.05)
    }
}

/// A body at one moment: turns of all joints against the one they hang on, and the hips.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub rot: Vec<Quat>,
    pub hips: Vec3,
}

/// One learned movement.
#[derive(Clone, Debug)]
pub struct Take<const N: usize> {
    /// The situation it was done in.
    pub at: [f32; N],
    /// Pictures at an even pace.
    pub shapes: Vec<Shape>,
    pub fps: f32,
    /// When what all takes of the family have in common happens in this one, in seconds:
    /// it begins, the hand touches, it lets go, it ends. At least two, one after another.
    pub keys: Vec<f32>,
}

impl<const N: usize> Take<N> {
    /// The body at `t` seconds, softly between the pictures (Catmull and Rom 1974).
    #[must_use]
    pub fn shape(&self, t: f32) -> Shape {
        let last = self.shapes.len() - 1;
        let at = (t * self.fps).clamp(0.0, last as f32);
        let i = (at as usize).min(last.saturating_sub(1));
        let f = at - i as f32;
        let p = [i.saturating_sub(1), i, (i + 1).min(last), (i + 2).min(last)].map(|k| &self.shapes[k]);
        let (f2, f3) = (f * f, f * f * f);
        let w = [0.5 * (2.0 * f2 - f - f3), 0.5 * (3.0 * f3 - 5.0 * f2) + 1.0, 0.5 * (f + 4.0 * f2 - 3.0 * f3), 0.5 * (f3 - f2)];
        let rot = p[1].rot.iter().enumerate().map(|(j, mid)| {
            let off: Vec3 = [0, 2, 3].iter().map(|&k| turned(mid.inverse() * p[k].rot[j]) * w[k]).sum();
            (*mid * Quat::from_scaled_axis(off)).normalize()
        });
        Shape { rot: rot.collect(), hips: p.iter().zip(w).map(|(s, w)| s.hips * w).sum() }
    }
}

/// How much of each take of a family makes up a new movement.
#[derive(Clone, Debug, PartialEq)]
pub struct Mix {
    /// Together 1. A little below 0 is possible: away from that one.
    pub shares: Vec<f32>,
    /// How far the situation is from all that is known: 0 at a take, 1 far off.
    pub strange: f32,
    /// When what the takes have in common happens in the new one, in seconds.
    pub keys: Vec<f32>,
}

/// Takes of one kind of movement.
#[derive(Clone, Debug)]
pub struct Family<const N: usize> {
    pub(crate) takes: Vec<Take<N>>,
    wide: [f32; N],
    loose: f32,
    /// Numbers of the situation along which the takes differ enough to follow a slope.
    slopes: Vec<usize>,
    /// Smallest and largest of each number among the takes.
    range: [[f32; 2]; N],
    /// The solved system, row by row.
    solved: Vec<Vec<f64>>,
}

/// So much looseness keeps two takes of the same situation solvable.
const LOOSE: f32 = 1e-4;
/// Beyond the takes it goes on by so much of a bell, and no further.
const BEYOND: f32 = 0.5;

impl<const N: usize> Family<N> {
    /// `wide`: how much each number may change before the movement is another one. `loose`: how
    /// unlike two takes in the same situation are, against takes far apart (0.05 to 0.3 for
    /// recorded people, who never do a thing twice alike; 0 for takes that were worked out).
    /// `None` without takes, or if they do not fit together.
    #[must_use]
    pub fn new(takes: Vec<Take<N>>, wide: [f32; N], loose: f32) -> Option<Self> {
        let first = takes.first()?;
        let (keys, joints) = (first.keys.len(), first.shapes.first()?.rot.len());
        let fits = |t: &Take<N>| t.keys.len() == keys && keys >= 2 && t.keys.windows(2).all(|w| w[1] > w[0]) && !t.shapes.is_empty() && t.shapes.iter().all(|s| s.rot.len() == joints);
        if !takes.iter().all(fits) {
            return None;
        }
        let range: [[f32; 2]; N] = std::array::from_fn(|k| takes.iter().fold([f32::MAX, f32::MIN], |[a, b], t| [a.min(t.at[k]), b.max(t.at[k])]));
        // As many slopes as the takes can tell apart.
        let mut own = Self { takes, wide, loose: loose.max(LOOSE), slopes: vec![], range, solved: vec![] };
        own.solved = own.solve()?;
        for k in 0..N {
            if range[k][1] - range[k][0] > 0.2 * wide[k] && own.takes.len() > own.slopes.len() + 2 {
                own.slopes.push(k);
                if let Some(solved) = own.solve() {
                    own.solved = solved;
                } else {
                    own.slopes.pop();
                }
            }
        }
        Some(own)
    }

    #[must_use]
    pub fn takes(&self) -> &[Take<N>] {
        &self.takes
    }

    fn trend(&self, x: &[f32; N]) -> impl Iterator<Item = f64> + '_ {
        let x = *x;
        std::iter::once(1.0).chain(self.slopes.iter().map(move |&k| f64::from((x[k] - self.range[k][0]) / self.wide[k])))
    }

    /// The inverse of the kriging system.
    fn solve(&self) -> Option<Vec<Vec<f64>>> {
        let (n, m) = (self.takes.len(), 1 + self.slopes.len());
        let size = n + m;
        let mut a = vec![vec![0.0f64; 2 * size]; size];
        for i in 0..n {
            for j in 0..n {
                a[i][j] = f64::from(bell(&self.takes[i].at, &self.takes[j].at, &self.wide)) + if i == j { f64::from(self.loose) } else { 0.0 };
            }
            for (k, f) in self.trend(&self.takes[i].at).enumerate() {
                (a[i][n + k], a[n + k][i]) = (f, f);
            }
        }
        for (i, row) in a.iter_mut().enumerate() {
            row[size + i] = 1.0;
        }
        for c in 0..size {
            let best = (c..size).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
            if a[best][c].abs() < 1e-7 {
                return None;
            }
            a.swap(c, best);
            let by = a[c][c];
            a[c].iter_mut().for_each(|v| *v /= by);
            let row = a[c].clone();
            for (i, other) in a.iter_mut().enumerate() {
                let f = other[c];
                if i != c && f != 0.0 {
                    other.iter_mut().zip(&row).for_each(|(v, r)| *v -= f * r);
                }
            }
        }
        Some(a.into_iter().map(|row| row[size..].to_vec()).collect())
    }

    /// What to make a movement for the situation `x` of.
    #[must_use]
    pub fn mix(&self, x: &[f32; N]) -> Mix {
        // How strange it is counts from where it really is; what is done stays near the known.
        let near: [f32; N] = std::array::from_fn(|k| x[k].clamp(self.range[k][0] - BEYOND * self.wide[k], self.range[k][1] + BEYOND * self.wide[k]));
        let n = self.takes.len();
        let right: Vec<f64> = self.takes.iter().map(|t| f64::from(bell(&t.at, &near, &self.wide))).chain(self.trend(&near)).collect();
        let all: Vec<f64> = self.solved.iter().map(|row| row.iter().zip(&right).map(|(a, b)| a * b).sum()).collect();
        let sum: f64 = all[..n].iter().sum();
        let shares: Vec<f32> = all[..n].iter().map(|w| (w / sum) as f32).collect();
        // What is unexplained of a situation by the takes, without the slopes.
        let close = self.takes.iter().map(|t| bell(&t.at, x, &self.wide)).fold(0.0, f32::max);
        let left = 1.0 - all.iter().zip(&right).map(|(a, b)| a * b).sum::<f64>();
        let strange = (left.clamp(0.0, 1.0).sqrt() as f32).max(if near == *x { 0.0 } else { (1.0 - close * close).sqrt() });
        // Time is mixed as how long each piece takes, in proportion, so no piece runs backwards.
        let pieces = self.takes[0].keys.len() - 1;
        let blend = |f: &dyn Fn(&Take<N>) -> f32| shares.iter().zip(&self.takes).map(|(w, t)| w * f(t)).sum::<f32>();
        let mut keys = vec![blend(&|t| t.keys[0])];
        for p in 0..pieces {
            let long = blend(&|t| (t.keys[p + 1] - t.keys[p]).ln()).exp();
            keys.push(keys[p] + long);
        }
        Mix { shares, strange, keys }
    }

    /// The new movement `t` seconds in.
    #[must_use]
    pub fn shape(&self, mix: &Mix, t: f32) -> Shape {
        let shapes: Vec<Shape> = self.takes.iter().map(|take| take.shape(warp(&mix.keys, &take.keys, t))).collect();
        let main = (0..shapes.len()).max_by(|&a, &b| mix.shares[a].total_cmp(&mix.shares[b])).unwrap_or(0);
        let rot = (0..shapes[main].rot.len()).map(|j| {
            // Turns are added up as seen from their own middle.
            let mut mid = shapes[main].rot[j];
            for _ in 0..3 {
                let off: Vec3 = shapes.iter().zip(&mix.shares).map(|(s, w)| turned(mid.inverse() * s.rot[j]) * *w).sum();
                mid = (mid * Quat::from_scaled_axis(off)).normalize();
            }
            mid
        });
        Shape { rot: rot.collect(), hips: shapes.iter().zip(&mix.shares).map(|(s, w)| s.hips * *w).sum() }
    }
}

fn turned(q: Quat) -> Vec3 {
    if q.w < 0.0 { -q } else { q }.to_scaled_axis()
}

/// The moment of a take that belongs to the moment `t` of the new movement: the keys fall on
/// each other, and between them its pace changes softly (Fritsch and Carlson 1980).
fn warp(from: &[f32], to: &[f32], t: f32) -> f32 {
    let last = from.len() - 1;
    let pace: Vec<f32> = (0..last).map(|i| (to[i + 1] - to[i]) / (from[i + 1] - from[i])).collect();
    if t <= from[0] {
        return to[0] + (t - from[0]) * pace[0];
    }
    if t >= from[last] {
        return to[last] + (t - from[last]) * pace[last - 1];
    }
    let i = (0..last).rfind(|&i| t >= from[i]).unwrap_or(0);
    let slope = |k: usize| match k {
        0 => pace[0],
        k if k == last => pace[last - 1],
        k => 2.0 * pace[k - 1] * pace[k] / (pace[k - 1] + pace[k]),
    };
    let long = from[i + 1] - from[i];
    let u = (t - from[i]) / long;
    let (u2, u3) = (u * u, u * u * u);
    to[i] * (2.0 * u3 - 3.0 * u2 + 1.0) + to[i + 1] * (3.0 * u2 - 2.0 * u3) + long * (slope(i) * (u3 - 2.0 * u2 + u) + slope(i + 1) * (u3 - u2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton::Skeleton;

    fn two(a: u8, b: u8) -> [Response<1>; 2] {
        [Response { parts: a, bells: vec![Bell::new([0.0], [1.0], 1.0)] }, Response { parts: b, bells: vec![Bell::new([2.0], [1.0], 1.0)] }]
    }

    #[test]
    fn one_part_of_the_body_does_one_thing_at_a_time_and_does_not_dither() {
        let all = two(part::ARMS, part::ARM_L);
        let mut body = Reacts { strong: vec![EMBER; 2], taste: vec![1.0; 2] };
        let mut run = |x: f32, seconds: f32| {
            for _ in 0..(seconds * 60.0) as usize {
                body.step(1.0 / 60.0, &all, &[x]);
            }
            [body.strong[0], body.strong[1]]
        };
        let a = run(0.0, 0.25);
        assert!(a[0] > 0.85 && a[1] < 0.02, "up in a quarter of a second: {a:?}");
        // Just past the middle the other pulls a bit more, but it goes on with the first.
        let b = run(1.05, 3.0);
        assert!(b[0] > 0.5 && b[1] < 0.02, "it does not waver: {b:?}");
        let c = run(1.6, 1.0);
        assert!(c[1] > 0.8 && c[0] < 0.02, "now it changes: {c:?}");
        let d = run(0.95, 3.0);
        assert!(d[1] > 0.5, "and stays there: {d:?}");
    }

    #[test]
    fn what_does_not_get_in_each_others_way_goes_on_together() {
        let all = two(part::ARMS, part::LEGS | part::EYES);
        let mut body = Reacts::new(&all, 3);
        for _ in 0..60 {
            body.step(1.0 / 60.0, &all, &[1.0]);
        }
        assert!(body.strong().iter().all(|s| *s > 0.45), "{:?}", body.strong());
        // The same at any rate of pictures.
        let mut slow = Reacts::new(&all, 3);
        for _ in 0..20 {
            slow.step(1.0 / 20.0, &all, &[1.0]);
        }
        assert!(slow.strong().iter().zip(body.strong()).all(|(a, b)| (a - b).abs() < 0.01));
    }

    /// Picks a thing up from a height (m) so far to its side (m): bends at hips, knees and
    /// back as that needs, touches and comes up.
    fn picks([high, side]: [f32; 2], sk: &Skeleton) -> Take<2> {
        let (down, up) = (0.55 + 0.5 * (1.0 - high), 0.6 + 0.6 * (1.0 - high));
        let long = down + 0.2 + up;
        let shapes = (0..=(long * 60.0) as usize).map(|i| {
            let t = i as f32 / 60.0;
            let soft = |u: f32| crate::own::smooth(u.clamp(0.0, 1.0));
            let part = soft(t / down) * (1.0 - soft((t - down - 0.2) / up));
            // Lower things take more than their share of the back.
            let bend = part * (1.1 - high).max(0.0).powf(0.8);
            let mut rot = vec![Quat::IDENTITY; sk.len()];
            for (name, x, y) in [("Hips", 0.7, 0.2), ("Spine1", 0.25, 0.25), ("Chest", 0.2, 0.3), ("RightArm", -1.3, 0.4), ("Head", -0.3, 0.3)] {
                rot[sk.find(&[name]).unwrap()] = Quat::from_rotation_y(-part * (y * side * 1.6).atan()) * Quat::from_rotation_x(bend * x);
            }
            Shape { rot, hips: Vec3::new(0.1 * side * part, 0.95 - 0.35 * bend, -0.12 * bend) }
        });
        Take { at: [high, side], shapes: shapes.collect(), fps: 60.0, keys: vec![0.0, down, down + 0.2, long] }
    }

    fn hand(sk: &Skeleton, s: &Shape) -> Vec3 {
        let mut g = crate::skeleton::Globals::default();
        sk.fk(s.hips, &s.rot, &mut g);
        g.pos[sk.find(&["RightHand"]).unwrap()]
    }

    #[test]
    fn a_take_comes_out_as_it_was_and_a_new_one_as_it_would_have_been() {
        let sk = crate::own::skeleton();
        let mut takes = vec![];
        for high in [0.1, 0.4, 0.7, 1.0] {
            for side in [-0.5, 0.0, 0.5] {
                takes.push(picks([high, side], &sk));
            }
        }
        let family = Family::new(takes, [0.5, 0.7], 0.0).unwrap();
        for take in family.takes() {
            let mix = family.mix(&take.at);
            assert!(mix.strange < 0.05, "{mix:?}");
            for t in [0.2, 0.5, 0.9] {
                let off = hand(&sk, &family.shape(&mix, t)).distance(hand(&sk, &take.shape(t)));
                assert!(off < 0.004, "{off} m off at {t}");
            }
        }
        let mut most = 0.0f32;
        for at in [[0.25, 0.25], [0.55, -0.3], [0.85, 0.1], [0.3, -0.45]] {
            let (mix, real) = (family.mix(&at), picks(at, &sk));
            assert!(mix.strange < 0.3, "{mix:?}");
            for (a, b) in mix.keys.iter().zip(&real.keys) {
                assert!((a - b).abs() < 0.02, "{:?} {:?}", mix.keys, real.keys);
            }
            for i in 0..=20 {
                let t = i as f32 / 20.0 * real.keys[3];
                most = most.max(hand(&sk, &family.shape(&mix, t)).distance(hand(&sk, &real.shape(t))));
            }
        }
        println!("a hand is {most} m off at most");
        assert!(most < 0.02, "{most}");
        assert!(family.mix(&[3.0, 0.0]).strange > 0.9);
    }

    #[test]
    fn it_never_goes_wild_beyond_what_it_knows() {
        let sk = crate::own::skeleton();
        let family = Family::new([0.2, 0.5, 0.8].map(|h| picks([h, 0.0], &sk)).to_vec(), [0.4, 0.5], 0.0).unwrap();
        for i in -40..=60 {
            for side in [-2.0, 0.0, 1.0] {
                let mix = family.mix(&[i as f32 * 0.1, side]);
                assert!((mix.shares.iter().sum::<f32>() - 1.0).abs() < 1e-3);
                assert!(mix.shares.iter().all(|s| s.abs() < 3.0), "{:?} at {}", mix.shares, i as f32 * 0.1);
                assert!(mix.keys.windows(2).all(|w| w[1] > w[0]));
            }
        }
        // One take alone is always that take.
        let one = Family::new(vec![picks([0.5, 0.0], &sk)], [0.4, 0.5], 0.0).unwrap();
        assert_eq!(one.mix(&[0.9, 0.3]).shares, vec![1.0]);
        assert!(Family::<2>::new(vec![], [1.0; 2], 0.0).is_none());
    }

    #[test]
    fn time_never_runs_backwards_and_the_keys_meet() {
        let (from, to) = ([0.0, 0.5, 0.7, 2.0], [0.0, 1.4, 1.5, 1.9]);
        let mut was = -1.0;
        for i in 0..=200 {
            let now = warp(&from, &to, i as f32 * 0.01);
            assert!(now >= was);
            was = now;
        }
        for (a, b) in from.iter().zip(to) {
            assert!((warp(&from, &to, *a) - b).abs() < 1e-5);
        }
    }
}
