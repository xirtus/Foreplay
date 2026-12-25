//! Snakes. One way to build them all: a [`Plan`] holds what was measured of a
//! kind. Its skin is a long tube with a head, and on it lie its scales, every
//! one a leaf of its own that covers the root of the next, as on living ones:
//! rows of small ones on back and flanks, broad plates under the belly, and
//! on the head the shields of its family.
//!
//! In millimetres. A place on it is `s`, how far it lies behind the tip of
//! the snout, and `v`, how far round it: 0 on the back, a quarter on its left,
//! half under the belly. Straight, it looks along `z`, with `y` up and `x` to
//! its left.

pub mod body;
pub mod cobra;
pub mod garter;
pub mod head;
pub mod lay;
pub mod leaf;
pub mod python;
pub mod rattler;

pub use head::{Head, Skull};
pub use lay::{Pin, Spine};

use crate::decapod::Look;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::TAU;

/// What a place on it belongs to, for the rule of its colours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// A scale of back or flank.
    Leaf,
    /// A plate of the belly.
    Plate,
    /// The skin between them.
    Skin,
    /// A small scale of the head.
    Crown,
    /// A shield of the head; which one is `nth`, see [`head`].
    Shield,
    /// Inside the mouth.
    Mouth,
    Tooth,
    Tongue,
    Rattle,
}

/// A place on a snake.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub part: Part,
    pub nth: usize,
    /// The middle of the scale it is on: behind the snout, as a share of the
    /// whole length, and round it.
    pub s: f32,
    pub t: f32,
    pub v: f32,
    /// On the scale: across from -1 to 1, and along from its root 0 to its
    /// tip 1. On the head, `y` is how far it is from the seam, 0 to 1.
    pub on: Vec2,
    /// A number of its own for every scale, 0 to 1.
    pub own: f32,
    /// On the straight animal, and the middle of its scale there.
    pub p: Vec3,
    pub mid: Vec3,
}

/// How a kind is built.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub name: &'static str,
    /// Snout to the tip of the tail.
    pub long: f32,
    /// Where the tail begins, as a share of that.
    pub vent: f32,
    /// Along it, as a share: half its width, and its height above and below
    /// its middle.
    pub girth: &'static [[f32; 4]],
    /// Rows of scales round it, and plates under belly and tail.
    pub rows: usize,
    pub plates: [usize; 2],
    /// Length and width of a scale over the room it has, how high its tip
    /// stands off, and its keel.
    pub leaf: [f32; 4],
    /// A hood: where it begins and ends behind the snout, how much wider
    /// than the neck it is on each side, and half how thick at its edge.
    pub hood: [f32; 4],
    pub skull: Skull,
    pub paint: fn(&Place) -> Look,
    pub eye: AnimalEye,
    /// Buttons of its rattle, and how long and half how wide and high they are.
    pub rattle: (usize, [f32; 3]),
}

pub static ALL: &[&Plan] = &[
    &rattler::DIAMONDBACK,
    &python::PYTHON,
    &cobra::COBRA,
    &garter::GARTER,
];

#[must_use]
pub fn called(name: &str) -> Option<&'static Plan> {
    ALL.iter().find(|p| p.name == name).copied()
}

/// The rows of a table at `x`, smooth and never past their neighbours.
#[must_use]
pub fn read<const N: usize>(rows: &[[f32; N]], x: f32) -> [f32; N] {
    let n = rows.len();
    let x = x.clamp(rows[0][0], rows[n - 1][0]);
    let i = rows.partition_point(|r| r[0] <= x).clamp(1, n - 1) - 1;
    let (a, b) = (rows[i], rows[i + 1]);
    let h = (b[0] - a[0]).max(1e-6);
    let f = (x - a[0]) / h;
    let slope = |k: usize, c: usize| {
        if k == 0 || k == n - 1 {
            let j = k.clamp(1, n - 1);
            return (rows[j][c] - rows[j - 1][c]) / (rows[j][0] - rows[j - 1][0]).max(1e-6);
        }
        let (l, r) = (
            (rows[k][c] - rows[k - 1][c]) / (rows[k][0] - rows[k - 1][0]).max(1e-6),
            (rows[k + 1][c] - rows[k][c]) / (rows[k + 1][0] - rows[k][0]).max(1e-6),
        );
        if l * r <= 0.0 {
            0.0
        } else {
            2.0 * l * r / (l + r)
        }
    };
    let (f2, f3) = (f * f, f * f * f);
    let mut out = [x; N];
    for (c, o) in out.iter_mut().enumerate().skip(1) {
        *o = a[c] * (2.0 * f3 - 3.0 * f2 + 1.0)
            + slope(i, c) * h * (f3 - 2.0 * f2 + f)
            + b[c] * (3.0 * f2 - 2.0 * f3)
            + slope(i + 1, c) * h * (f3 - f2);
    }
    out
}

/// The form of a cross cut: a loaf on a flat belly, `v` round it by length.
fn loaf(v: f32) -> Vec2 {
    const N: usize = 256;
    static ROUND: std::sync::OnceLock<Vec<(f32, Vec2)>> = std::sync::OnceLock::new();
    let raw = |a: f32| {
        let (s, c) = (a * TAU).sin_cos();
        let y = if c > 0.0 {
            c.powf(0.96)
        } else {
            -(-c).powf(0.62) * 0.80
        };
        vec2(s.abs().powf(0.90), y)
    };
    let all = ROUND.get_or_init(|| {
        let mut far = 0.0;
        let mut all = vec![(0.0, raw(0.0))];
        for i in 1..=N {
            let p = raw(0.5 * i as f32 / N as f32);
            far += p.distance(all[i - 1].1);
            all.push((far, p));
        }
        for a in &mut all {
            a.0 *= 0.5 / far;
        }
        all
    });
    let w = v.abs().min(0.5);
    let i = all.partition_point(|a| a.0 <= w).clamp(1, N);
    let (a, b) = (all[i - 1], all[i]);
    let p = a.1.lerp(b.1, (w - a.0) / (b.0 - a.0).max(1e-9));
    vec2(p.x * if v < 0.0 { -1.0 } else { 1.0 }, p.y)
}

impl Plan {
    /// Half its width, and its height above and below its middle, at `s`.
    #[must_use]
    pub fn size(&self, s: f32) -> Vec3 {
        let r = read(self.girth, s / self.long);
        vec3(r[1], r[2], r[3])
    }

    /// How far the ribs of the hood stand out at `s`.
    #[must_use]
    pub fn spread(&self, s: f32) -> f32 {
        let [from, to, wide, _] = self.hood;
        if wide == 0.0 || s <= from || s >= to {
            return 0.0;
        }
        let t = (s - from) / (to - from);
        let on = crate::coat::smooth(0.0, 0.34, t).powf(0.8);
        wide * on * (1.0 - crate::coat::smooth(0.36, 1.0, t))
    }

    /// Where the tail ends and the rattle begins.
    #[must_use]
    pub fn end(&self) -> f32 {
        self.long - self.rattle.0 as f32 * self.rattle.1[0]
    }

    /// The bare skin of trunk and tail.
    #[must_use]
    pub fn trunk(&self, s: f32, v: f32) -> Vec3 {
        let z = self.size(s);
        let q = loaf(v);
        let tall = if q.y > 0.0 { z.y } else { z.z / 0.80 };
        let wing = self.spread(s);
        if wing == 0.0 {
            return vec3(q.x * z.x, q.y * tall, -s);
        }
        // Its skin is stretched evenly, front and back. It is thin at its
        // edges, which bend forward a little.
        let on = (wing / (0.5 * z.x)).min(1.0);
        let w = v.abs().min(0.5);
        let flat = 1.0 - (w - 0.25).abs() / 0.25;
        let sign = if w < 0.25 { 1.0 } else { -0.80 };
        let q = q.lerp(
            vec2(
                flat * v.signum(),
                sign * (1.0 - flat.powi(6)).max(0.0).sqrt(),
            ),
            on,
        );
        let x = q.x * (z.x + wing);
        let out = crate::coat::smooth(0.45 * z.x, 1.35 * z.x, x.abs());
        let thin = tall + (self.hood[3] / 0.8 - tall) * out * on;
        let bend = 0.16 * wing * (x / (z.x + wing)).powi(2);
        vec3(x, q.y * thin - bend, -s)
    }

    /// How far it is round it at `s`.
    #[must_use]
    pub fn round(&self, s: f32) -> f32 {
        let z = self.size(s);
        // The loaf is a little longer round than an oval.
        let (a, b) = (z.x, 0.5 * (z.y + z.z));
        3.28 * (a + b)
    }

    /// The skin wherever it is, without its scales.
    #[must_use]
    pub fn skin(&self, s: f32, v: f32) -> Vec3 {
        let k = &self.skull;
        let far = s / k.long;
        if far >= 1.16 {
            return self.trunk(s, v);
        }
        let head = k.form(far, Head::param(v)) * vec3(v.signum(), 1.0, 1.0);
        let on = crate::coat::smooth(0.88, 1.16, far);
        if on == 0.0 {
            return head;
        }
        head.lerp(self.trunk(s, v), on)
    }

    /// That, and which way is out.
    #[must_use]
    pub fn out(&self, s: f32, v: f32) -> (Vec3, Vec3) {
        let (e, f) = (0.004 * self.skull.long, 0.004);
        let ds = self.skin(s + e, v) - self.skin((s - e).max(0.0), v);
        let dv = self.skin(s, (v + f).min(0.5)) - self.skin(s, (v - f).max(-0.5));
        let p = self.skin(s, v);
        let n = dv.cross(ds).normalize_or(Vec3::Y);
        let hint = vec3(p.x, p.y, 0.0);
        (p, if n.dot(hint) < 0.0 { -n } else { n })
    }
}
