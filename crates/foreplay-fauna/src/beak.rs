//! The faces of the birds of the sea: a beak of horn plates over bone, the
//! naked skin behind it, and the lids.
//!
//! A beak is not one cone. Two halves meet at the edge of the mouth, the upper
//! one over the lower. Each wears a sheath of horn that grows out from the
//! root and wears off at the tip, and in the old families of the sea that
//! sheath is made of plates with seams between them: one over the ridge, one
//! on either side, and a nail at the end. The nostril lies in a groove between
//! ridge and side. The corner of the mouth runs on as soft skin to under the
//! eye, and the feathers come forward over the root in a point of their own
//! shape in every kind. All of it is measured in the bill's own frame, in
//! millimetres: `z` ahead from where the feathers end on the ridge, `y` up
//! from the edge of the mouth.

use crate::coat::smooth;
use crate::shape::spots;
use crate::toucan::trail;
use crate::wing::level;
use bevy_math::{Vec2, Vec2Swizzles, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// Places in the bill's own frame, `z` and `y`.
pub type Trace = &'static [[f32; 2]];

/// The bill and the face round it.
#[derive(Debug)]
pub struct Bill {
    /// Upper half: its ridge and its edge, root to tip.
    pub ridge: Trace,
    pub mouth: Trace,
    /// Lower half: its edge and its underside.
    pub lip: Trace,
    pub under: Trace,
    /// The slit of the mouth on through the skin, from its corner ahead.
    pub gape: Trace,
    /// Where no feathers grow, all round, as seen from the side.
    pub bare: Trace,
    /// Where on that the horn begins, by the height: skin lies behind.
    pub root: Trace,
    /// Half its width along its length.
    pub wide: Trace,
    /// How far down the skull reaches at its root; what hangs lower is pouch.
    pub jaw: f32,
    /// Height of the eye, and how far ahead it is.
    pub eye: Vec2,
    /// Its colour: a place of it, 0 at the edge of the mouth to 1 on the
    /// ridge or below, and whether it is the upper half.
    pub horn: fn(Vec3, f32, bool) -> Vec3,
    /// How deep it is carved there: seams, nostrils, wear.
    pub cut: fn(Vec3, f32, bool) -> f32,
    /// Naked skin: its colour and how high its folds stand.
    pub skin: fn(Vec3) -> (Vec3, f32),
    /// How much of the light goes through it.
    pub clear: f32,
    /// How ragged its borders and how scratched its horn are: 1 for one that
    /// works in salt and sand, near 0 for a clean one.
    pub wear: f32,
}

/// The rim of the eye.
#[derive(Clone, Copy, Debug)]
pub struct Lid {
    /// Its colour, and that of the beads on it.
    pub ring: Vec3,
    pub bead: Vec3,
    /// How many beads, and how far they stand out, 0..1.
    pub beads: f32,
    pub bold: f32,
    /// Its width, as a share of the opening.
    pub fat: f32,
    /// How pointed the opening is ahead and behind.
    pub corners: [f32; 2],
    /// How much of it the brow cuts off above, most of that ahead.
    pub shade: f32,
    /// How far its front corner lies lower than the one behind, in radians, and
    /// how high it is for its length: 0 and 1 for a round one.
    pub almond: [f32; 2],
}

/// 1 in the middle of a seam, 0 from `wide` on.
#[must_use]
pub fn seam(d: f32, wide: f32) -> f32 {
    smooth(wide, 0.0, d.abs())
}

/// How far a place is from a line.
#[must_use]
pub fn near(line: &[[f32; 2]], q: Vec2) -> f32 {
    line.windows(2)
        .map(|w| {
            let (a, b) = (Vec2::from(w[0]), Vec2::from(w[1]));
            let d = b - a;
            let t = ((q - a).dot(d) / d.length_squared().max(1e-6)).clamp(0.0, 1.0);
            q.distance(a + d * t)
        })
        .fold(f32::MAX, f32::min)
}

/// How far a place lies within an outline; less than 0 outside.
#[must_use]
pub fn within(outline: &[[f32; 2]], q: Vec2) -> f32 {
    let n = outline.len();
    let mut inside = false;
    let mut far = f32::MAX;
    for i in 0..n {
        let (a, b) = (outline[i], outline[(i + 1) % n]);
        far = far.min(near(&[a, b], q));
        if (a[1] > q.y) != (b[1] > q.y) && q.x < (b[0] - a[0]) * (q.y - a[1]) / (b[1] - a[1]) + a[0]
        {
            inside = !inside;
        }
    }
    if inside { far } else { -far }
}

/// A slit for the breath from `a` ahead to `b` behind, so wide at either end:
/// 1 within it.
#[must_use]
pub fn slit(q: Vec3, a: [f32; 2], b: [f32; 2], wide: [f32; 2]) -> f32 {
    let (a, b) = (Vec2::from(a), Vec2::from(b));
    let (p, d) = (vec2(q.z, q.y), b - a);
    let t = ((p - a).dot(d) / d.length_squared()).clamp(0.0, 1.0);
    let wide = wide[0] + (wide[1] - wide[0]) * t;
    smooth(1.15, 0.75, p.distance(a + d * t) / wide)
}

/// Horn is laid down in sheets: fine lines along it, and flakes that lift
/// where it is worn. About -1..1.
#[must_use]
pub fn sheets(q: Vec3) -> f32 {
    spots(vec2(q.z * 0.16, q.y * 1.4 + q.x * 0.6)) + 0.5 * spots(vec2(q.z * 0.6, q.y * 3.2))
}

/// Clouds without an even grain, for stains, flakes and blotches. About -1..1.
#[must_use]
pub fn clouds(p: Vec2) -> f32 {
    let bent = p + vec2(spots(p.yx() * 0.9 + 5.0), spots(p * 0.8 - 9.0)) * 0.7;
    let turned = |a: f32, k: f32| Vec2::from_angle(a).rotate(bent) * k;
    0.62 * spots(turned(0.6, 1.0))
        + 0.42 * spots(turned(1.9, 2.1) + 3.0)
        + 0.24 * spots(turned(2.7, 4.3) + 8.0)
}

/// Skin in small round grains of about `size` millimetres: 0 in the lines
/// between them, 1 on top.
#[must_use]
pub fn pebbles(p: Vec2, size: f32) -> f32 {
    let q = p / size;
    let cell = q.floor();
    let mut two = [9.0f32; 2];
    for i in -1..=1 {
        for j in -1..=1 {
            let c = cell + vec2(i as f32, j as f32);
            let own = |k: f32| {
                let s = (c.x * 127.1 + c.y * 311.7 + k * 74.7).sin() * 43758.547;
                s - s.floor()
            };
            let d = q.distance(c + vec2(0.15 + 0.7 * own(1.0), 0.15 + 0.7 * own(2.0)));
            if d < two[0] {
                two = [d, two[0]];
            } else {
                two[1] = two[1].min(d);
            }
        }
    }
    smooth(0.0, 0.45, two[1] - two[0])
}

/// Stubs of feathers that never open, or pores: 1 on one of them.
#[must_use]
pub fn stubs(p: Vec2, size: f32) -> f32 {
    let q = p / size;
    let cell = q.floor();
    let mut far = 9.0f32;
    for i in -1..=1 {
        for j in -1..=1 {
            let c = cell + vec2(i as f32, j as f32);
            let own = |k: f32| {
                let s = (c.x * 91.7 + c.y * 213.3 + k * 57.1).sin() * 24634.635;
                s - s.floor()
            };
            far = far.min(q.distance(c + vec2(0.2 + 0.6 * own(1.0), 0.2 + 0.6 * own(2.0))));
        }
    }
    smooth(0.30, 0.16, far)
}

impl Bill {
    /// Line `at` that place ahead, for one that runs up to the hook.
    #[must_use]
    pub fn height(line: Trace, z: f32) -> f32 {
        // The hook turns back; only what comes before it counts.
        let n = (1..line.len())
            .take_while(|&k| line[k][0] > line[k - 1][0])
            .last()
            .unwrap_or(1);
        level(&line[..=n], z)
    }

    /// How far within its horn that place is, seen from the side.
    #[must_use]
    pub fn horny(&self, q: Vec3) -> f32 {
        let side = vec2(q.z, q.y);
        let front = self.bare_front();
        let bare = if q.z > front {
            // All horn, up to where the feathers end.
            near(self.bare, side) + self.ragged(side)
        } else {
            self.outline(side)
        };
        // Skin and horn grow into one another in tongues.
        bare.min(q.z - level(self.root, q.y) + 1.5 * self.wear * clouds(side * 0.45))
    }

    /// How far within its naked face; ahead of that all is horn.
    #[must_use]
    pub fn naked(&self, q: Vec3) -> f32 {
        let front = self.bare_front();
        if q.z > front {
            // Not a neck that stands ahead below it.
            let low = Self::height(self.under, q.z) - 0.8 * level(self.wide, 0.0);
            (q.z - front).min(q.y - low)
        } else {
            self.outline(vec2(q.z, q.y))
        }
    }

    /// The outline is open ahead, where the bill comes out of it.
    fn outline(&self, q: Vec2) -> f32 {
        let n = self.bare.len();
        let front = self.bare_front() + 1.0;
        let mut all = [[0.0; 2]; 40];
        all[..n].copy_from_slice(self.bare);
        all[n] = [front, self.bare[n - 1][1]];
        all[n + 1] = [front, self.bare[0][1]];
        let inside = within(&all[..n + 2], q);
        // How near the open end is does not count.
        inside.signum() * near(self.bare, q) + self.ragged(q)
    }

    fn ragged(&self, q: Vec2) -> f32 {
        0.075 * self.wear * level(self.wide, 0.0) * clouds(q * 0.55)
    }

    fn bare_front(&self) -> f32 {
        self.bare.iter().map(|p| p[0]).fold(f32::MIN, f32::max)
    }

    /// From where on it is wrapped in the skin of the head.
    #[must_use]
    pub fn lead(&self) -> f32 {
        self.bare_front().max(4.0) + 4.0
    }

    /// How far down a hook that turns back under the bill, 0..1: that one runs
    /// out in a point.
    fn hooked(&self, v: f32) -> f32 {
        let tip = self.ridge[self.ridge.len() - 1];
        let front = self.ridge.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
        let past = trail(self.ridge, (v + 0.02).min(1.0)).x < trail(self.ridge, v).x;
        if front - tip[0] < 3.0 || !(past || v > 0.97) {
            return 0.0;
        }
        let t = (front - trail(self.ridge, v).x) / (front - tip[0]);
        smooth(0.0, 1.0, t.clamp(0.0, 1.0).powf(1.2))
    }

    /// Its skin before it is carved: `v` from root to tip, `u` from the mouth
    /// on its left over its edge to the mouth on its right.
    fn smooth(&self, upper: bool, u: f32, v: f32) -> Vec3 {
        let (edge, rim) = if upper {
            (self.ridge, self.mouth)
        } else {
            (self.under, self.lip)
        };
        let h = 1.0 - (2.0 * u - 1.0).abs();
        let side = if u < 0.5 { 1.0 } else { -1.0 };
        let (s, c) = (h * PI * 0.5).sin_cos();
        let (up, out) = (s.max(0.0).powf(0.92), c.max(0.0).powf(0.92));
        let mut q = trail(rim, v);
        if !upper {
            // Its edge goes up into the upper one.
            q.y += (0.11 * level(self.wide, q.x)).min(0.6);
        }
        let q = q.lerp(trail(edge, v), up);
        let half = level(self.wide, q.x) * if upper { 1.0 - 0.94 * self.hooked(v) } else { 0.965 };
        vec3(side * half * out, q.y, q.x)
    }

    /// The same with its seams, nostrils and wear, and 0 at the edge of the
    /// mouth to 1 on the ridge. Under the feathers it sinks away.
    #[must_use]
    pub fn sheath(&self, upper: bool, u: f32, v: f32) -> (Vec3, f32) {
        let h = 1.0 - (2.0 * u - 1.0).abs();
        let p = self.smooth(upper, u, v);
        let e = 0.012;
        // The hook is thin, and its frame turns fast.
        let du = self.smooth(upper, (u + e).min(1.0), v) - self.smooth(upper, (u - e).max(0.0), v);
        let dv = self.smooth(upper, u, (v + e).min(1.0)) - self.smooth(upper, u, (v - e).max(0.0));
        let rim = trail(if upper { self.mouth } else { self.lip }, v);
        let mid = vec3(0.0, rim.y, rim.x);
        let mut n = du.cross(dv).normalize_or(Vec3::Y);
        if n.dot(p - mid) < 0.0 {
            n = -n;
        }
        let wide = level(self.wide, 0.0);
        let far = -self.horny(p);
        let hide =
            smooth(-0.6, 1.2, far) * 0.10 * wide + (0.22 * (far - 1.0)).clamp(0.0, 0.5 * wide);
        // Where it is thin nothing is carved through it.
        let most = 0.45 * level(self.wide, p.z);
        (p - n * ((self.cut)(p, h, upper).min(most) + hide), h)
    }
}

/// The beads on the rim: how high they stand at `t` across it, 0..1.
fn beaded(a: f32, t: f32, many: f32, bold: f32) -> f32 {
    // No two are as wide, and none sits quite in line.
    let x = a / TAU * many + 0.20 * (a * 5.0 + 1.0).sin() + 0.14 * (a * 11.0).sin();
    let own = spots(vec2(x.floor() * 3.7, 1.5));
    let along = (x.rem_euclid(1.0) - 0.5) * (2.35 - 0.35 * own);
    let across = (t - 0.56 - 0.07 * own) / (0.62 - 0.24 * bold);
    let d = (along * along + across * across).sqrt();
    smooth(1.02, 0.35, d)
}

impl Lid {
    /// How far the opening reaches at that angle, 0 ahead and a quarter turn
    /// up, for one that is 1 wide.
    #[must_use]
    pub fn rim(&self, a: f32) -> f32 {
        let peak = |at: f32, long: f32| {
            // One far longer than high is an almond: its corners are broad.
            let wide = 0.42 + 0.12 * smooth(0.5, 0.9, long);
            let d = ((a - at + PI).rem_euclid(TAU) - PI) / wide;
            long * (-d * d).exp()
        };
        let [tilt, high] = self.almond;
        let a = a + tilt;
        let flat = a.cos().hypot(a.sin() / high).recip();
        flat + peak(0.0, self.corners[0]) + peak(PI, self.corners[1])
            - self.shade * (a + 1.6 * (self.shade - 0.035)).sin().max(0.0).powi(2)
    }

    /// How far the feathers stay off it there: a round one keeps them out of its
    /// corners only, up to an almond they come close all round.
    #[must_use]
    pub fn clear(&self, a: f32) -> f32 {
        self.rim(a).max(if self.almond[1] < 1.0 { 0.0 } else { 1.0 })
    }

    /// Its skin at angle `a`, `t` from the wet edge on the ball to the
    /// feathers: how far from the middle, how far out from the middle of the
    /// ball, and its colour. All in millimetres for a `ball` of that radius
    /// with so much `open`.
    #[must_use]
    pub fn at(&self, a: f32, t: f32, ball: f32, open: f32) -> (f32, f32, Vec3) {
        let rim = open * self.rim(a);
        let fat = self.fat * open;
        // Where the brow comes down the lid is as much wider.
        let wide = fat
            + if self.shade > 0.05 {
                1.1 * (open - rim).max(0.0) + 0.10 * open
            } else {
                0.0
            };
        let r = rim - 0.05 * open + (wide + 0.05 * open) * t;
        let on = |r: f32| (ball * ball - r * r).max(0.0).sqrt();
        // Where the brow presses it down it lies over the clear front of the eye,
        // which stands out from the ball.
        let over = |r: f32| {
            let (r, front) = (r.min(open), 1.13 * open);
            let up = |r: f32| (front * front - r * r).max(0.0).sqrt();
            (up(r) - up(open)) - (on(r) - on(open))
        };
        let cover = if self.shade > 0.05 { over(r).max(0.0) } else { 0.0 };
        let bead = beaded(a, t, self.beads, self.bold);
        let crown = smooth(0.14, 0.34, t) * smooth(1.0, 0.74, t);
        let swell = (t.powf(0.62) * PI).sin().max(0.0).powf(0.8);
        // Fine folds run round it.
        let fold = 0.04 * ((t * 17.0 + 1.3 * (a * 3.0).sin()).sin()) * smooth(0.1, 0.3, t);
        let high = fat
            * (0.50 * swell * (1.0 - 0.5 * self.bold * crown * (1.0 - bead)) + 0.1 * fold)
            + 0.02 * open;
        // It lies on the ball inside, and dips into the skin outside.
        let down = 0.9 * fat * smooth(0.72, 1.0, t);
        let wet = smooth(0.20, 0.08, t);
        // Round an almond the feathers lie on the ball, and the lid on them.
        let stand = if self.almond[1] < 1.0 { 0.06 * ball * smooth(0.0, 0.35, t) } else { 0.0 };
        let colour = self
            .ring
            .lerp(self.bead, smooth(0.05, 0.45, bead) * self.bold.min(1.0))
            * (1.0 - 0.55 * crown * (1.0 - bead) * self.bold)
            * (0.80 + 0.25 * swell + 0.6 * fold)
            // The part that is the brow is as pale as the feathers round it.
            * (1.0 + (wide - fat) / open * 1.0 * smooth(0.25, 0.6, t));
        (
            r,
            on(r.min(rim * 1.05)) + high - down + 1.10 * cover + stand,
            colour.lerp(self.ring * 0.10, 0.85 * wet),
        )
    }
}
