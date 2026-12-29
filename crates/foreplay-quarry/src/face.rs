// SPDX-License-Identifier: MPL-2.0
//! The broken face of a rock between a finger's width and a hand's: shells knocked out that
//! meet in sharp ridges, and thin beds whose edges have come away in blocks. Cut into the
//! volume, not painted, so every ridge and lip throws its own shadow.

use bevy_math::Vec3;

use crate::noise::{cell, hash, noise, smooth};
use crate::stone::Lithology;

/// Three random numbers for a cell of space.
fn three(c: [i32; 3], salt: u32) -> Vec3 {
    let h = hash(
        c[0].wrapping_add(salt as i32),
        c[1].wrapping_sub(salt as i32),
        c[2],
    );
    let g = hash(h as i32, c[0], salt as i32);
    Vec3::new(
        (h >> 16) as f32 / 65536.0,
        (g >> 16) as f32 / 65536.0,
        (g & 0xFFFF) as f32 / 65536.0,
    )
}

/// Every cell of space owns a shallow bowl with its own tilt and the deepest one wins, so they
/// meet in raised sharp ridges. In cells, 0 on the deepest floors.
fn scoop(q: Vec3, bowl: f32, tilt: f32, salt: u32) -> f32 {
    let i = q.floor();
    let f = q - i;
    let i = [i.x as i32, i.y as i32, i.z as i32];
    let mut a = f32::INFINITY;
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                let c = [i[0] + x, i[1] + y, i[2] + z];
                let seat = Vec3::splat(0.12) + 0.76 * three(c, salt);
                let d = f - Vec3::new(x as f32, y as f32, z as f32) - seat;
                let base_d = bowl * d.length_squared();
                // Exact lower bound: each component of `g` lies in `[-tilt, +tilt]`.
                if base_d - tilt * (d.x.abs() + d.y.abs() + d.z.abs()) >= a {
                    continue;
                }
                let g = (three(c, salt ^ 0x5bd1) - Vec3::splat(0.5)) * 2.0 * tilt;
                a = a.min(base_d + g.dot(d));
            }
        }
    }
    a
}

/// How a rock breaks at this size. Lengths in metres on a rock of half a metre or more.
struct Habit {
    /// Depth of the shells against the usual.
    flake: f32,
    /// How far one thin bed stands out past the next, and how thick they are.
    out: f32,
    thick: f32,
}

fn habit(l: Lithology) -> Habit {
    let h = |flake, out, thick| Habit { flake, out, thick };
    match l {
        Lithology::Granite => h(0.75, 0.0, 0.03),
        Lithology::Sandstone => h(0.75, 0.011, 0.017),
        Lithology::Limestone => h(0.85, 0.009, 0.026),
        Lithology::Basalt => h(1.15, 0.0, 0.03),
        Lithology::Slate => h(0.40, 0.009, 0.009),
        Lithology::Gneiss => h(0.80, 0.004, 0.015),
    }
}

/// The face pattern of one rock.
pub(crate) struct Broken {
    habit: Habit,
    /// Everything shrinks with a small rock, and nothing is finer than the grid can hold.
    size: f32,
    thick: f32,
    amount: f32,
    bed_up: Vec3,
    off: Vec3,
    salt: u32,
}

impl Broken {
    pub(crate) fn new(
        l: Lithology,
        longest: f32,
        h: f32,
        amount: f32,
        bed_up: Vec3,
        off: Vec3,
        salt: u32,
    ) -> Self {
        let habit = habit(l);
        let size = (longest / 0.5).min(1.0);
        Self {
            thick: (habit.thick * size).max(4.0 * h),
            habit,
            size,
            // a pebble is all skin: ledges on it cost triangles nobody sees
            amount: amount * smooth(0.04, 0.14, longest),
            bed_up,
            off,
            salt,
        }
    }

    /// How much comes off at a point of the skin whose normal is `n`, metres.
    pub(crate) fn cut(&self, p: Vec3, n: Vec3) -> f32 {
        let p = p + self.off * 0.01;
        let s = self.size;
        let q = p / s;
        let bend = Vec3::new(
            noise(q * 27.0),
            noise(q * 27.0 + Vec3::splat(40.0)),
            noise(q * 27.0 + Vec3::splat(80.0)),
        );
        // part of a face broke clean, part of it is all chips
        let torn = 0.25 + 0.95 * smooth(-0.35, 0.35, noise(q * 6.0 + Vec3::splat(13.0)));
        let (w1, w2) = (0.052, 0.021);
        let big = scoop(q / w1 + bend * 0.20, 0.26, 0.24, self.salt) * w1;
        let small = scoop(q / w2 + bend * 0.25, 0.28, 0.30, self.salt ^ 0x3c6e) * w2;
        let little = smooth(-0.20, 0.35, noise(q * 13.0 + Vec3::splat(71.0)));
        let mut cut = -self.habit.flake * torn * (big + small * little);

        // thin beds show where the face cuts across them
        let across = smooth(0.30, 0.75, 1.0 - n.dot(self.bed_up).powi(2));
        if self.habit.out > 0.0 && across > 0.0 {
            let t = self.bed_up.dot(p) / self.thick
                + 0.35 * noise(q * 3.1 + Vec3::splat(31.0))
                + 0.10 * bend.x;
            let i = t.floor();
            let f = t - i;
            let i = i as i32;
            let border = |i: i32| 0.6 * (cell(i, self.salt) - 0.5);
            let j = if f < border(i) {
                i - 1
            } else if f >= 1.0 + border(i + 1) {
                i + 1
            } else {
                i
            };
            // each bed has come away in blocks along its length, each back to its own joint
            let flat = p - self.bed_up * self.bed_up.dot(p);
            let long = 0.045 * s;
            let b = flat / long
                + bend * 0.12
                + self.bed_up * (j as f32 * 3.0 + 0.5)
                + Vec3::new(cell(j, 5), 0.0, cell(j, 9)) * 7.0;
            let k = [b.x.floor() as i32, j, b.z.floor() as i32];
            let mut near = f32::INFINITY;
            let mut back = 0.0;
            for z in -1..=1 {
                for x in -1..=1 {
                    let c = [k[0] + x, j, k[2] + z];
                    let r = three(c, self.salt ^ 0x77);
                    let d = Vec3::new(b.x - c[0] as f32 - r.x, 0.0, b.z - c[2] as f32 - r.y)
                        .length_squared();
                    if d < near {
                        near = d;
                        back = r.z;
                    }
                }
            }
            let open = smooth(-0.45, 0.20, noise(q * 4.4 + Vec3::splat(57.0)));
            let own = cell(j, self.salt ^ 0x1234);
            cut += self.habit.out * s * across * open * (0.65 * own + 0.55 * back);
        }
        cut * self.amount
    }
}
