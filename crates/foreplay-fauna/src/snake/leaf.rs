//! The scales of trunk and tail, and the rattle.

use super::{Part, Place, Plan};
use crate::coat::smooth;
use crate::decapod::Look;
use crate::garibaldi::hash;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// One scale: where its middle lies on the skin, and how much room it has
/// along and across.
#[derive(Clone, Copy, Debug)]
pub struct Leaf {
    pub part: Part,
    pub nth: usize,
    pub s: f32,
    pub v: f32,
    /// How long it is, and half how wide as a share of the way round.
    pub long: f32,
    pub half: f32,
    /// How high its tip stands off the skin, and its keel.
    pub lift: f32,
    pub keel: f32,
    pub own: f32,
}

/// Share of the way round that the plates of the belly cover, on each side.
pub const BELLY: f32 = 0.135;

impl Leaf {
    /// A place on it, `x` across from -1 to 1 and `y` from root to tip, on
    /// the straight animal, with its look.
    #[must_use]
    pub fn at(&self, plan: &Plan, x: f32, y: f32) -> (Vec3, Look) {
        let plate = self.part == Part::Plate;
        // Its outline: soon at its full width, then a round point.
        let wide = if plate {
            1.0
        } else {
            let a = smooth(-0.35, 0.40, y);
            let b = ((y - 0.42) / 0.58).max(0.0);
            a * (1.0 - b.powf(2.1)).max(0.0).powf(0.72)
        };
        let s = if plate {
            // Its hind edge is a shallow bow.
            self.s + (y - 0.55) * self.long - 0.16 * self.long * x.powi(4) * y
        } else {
            self.s + (y - 0.55) * self.long
        };
        let v = self.v + x * wide * self.half;
        let v = if v > 0.5 {
            v - 1.0
        } else if v < -0.5 {
            v + 1.0
        } else {
            v
        };
        let (p, n) = plan.out(s.clamp(0.0, plan.end()), v);
        let mut look = (plan.paint)(&Place {
            part: self.part,
            nth: self.nth,
            s: self.s,
            t: self.s / plan.long,
            v: self.v,
            on: vec2(x, y),
            own: self.own,
            p,
            mid: p,
        });
        // It leans on the root of the one behind it, and is a little domed.
        let mut high = self.lift * (0.12 + 0.88 * y.powf(1.2));
        if !plate {
            high += self.lift * 0.75 * (1.0 - x * x) * (y * PI).sin().max(0.0);
            let ridge = (-(x * wide / 0.11).powi(2)).exp();
            high += self.keel * ridge * smooth(0.10, 0.45, y) * smooth(1.0, 0.86, y);
            // Its rim turns down.
            high -= self.lift * 0.60 * x.abs().powi(4) * smooth(0.0, 0.4, y);
        } else {
            high -= self.lift * 0.9 * smooth(0.90, 1.0, x.abs());
        }
        look.lift += high;
        (p + n * look.lift, look)
    }
}

impl Plan {
    /// Every scale behind the head, from `s` on.
    #[must_use]
    pub fn leaves(&self, from: f32) -> Vec<Leaf> {
        let mut all = Vec::new();
        let vent = self.vent * self.long;
        let neck = self.skull.long;
        let end = self.end();
        let [long, wide, lift, keel] = self.leaf;
        // Where scale `k` begins: evenly from the neck to the vent, and on.
        let (body, tail) = (
            (vent - neck) / self.plates[0] as f32,
            (end - vent) / self.plates[1] as f32,
        );
        let mut stops = Vec::new();
        let mut s = from;
        while s < end - 0.3 * tail {
            // Those of the neck are shorter.
            let small = 0.55 + 0.45 * smooth(neck, neck + 0.18 * self.long, s);
            let ease = smooth(vent - 3.0 * body, vent + 3.0 * body, s);
            let step = body * small * (1.0 - ease) + tail * ease;
            stops.push((s, step));
            s += step;
        }
        for (k, &(s, step)) in stops.iter().enumerate() {
            let tail = s > vent;
            // Fewer rows go round a thin neck and a tail.
            let room = self.round(s);
            let rows = self.rows;
            let wall = if tail { 0.10 } else { BELLY };
            let span = 1.0 - 2.0 * wall;
            for j in 0..rows {
                let shift = if j % 2 == 0 { 0.0 } else { 0.5 };
                let v = (j as f32 - 0.5 * (rows - 1) as f32) / rows as f32 * span;
                let own = hash(vec2(k as f32 * 1.7, j as f32 * 3.1 + 0.5));
                let off = hash(vec2(j as f32 * 5.3, k as f32 * 2.9)) - 0.5;
                // Scales grow towards the belly.
                let low = smooth(0.24, 0.37, v.abs());
                let half = 0.5 * span / rows as f32 * wide * (1.0 + 0.10 * low);
                // On a spread hood the skin shows between them.
                let z = self.size(s).x;
                let bare = self.spread(s) / (z + self.spread(s));
                let half = half * (1.0 - 0.62 * bare);
                let step2 = room * span / rows as f32;
                all.push(Leaf {
                    part: Part::Leaf,
                    nth: j,
                    s: s + (shift + 0.10 * off) * step,
                    v: v + 0.03 * off * span / rows as f32,
                    long: step * long * (1.0 - 0.66 * bare),
                    half,
                    lift: lift * step2.min(step) * (0.9 + 0.2 * own),
                    keel: keel * step2 * (1.0 - 0.75 * low),
                    own,
                });
            }
            let own = hash(vec2(k as f32 * 0.37, 91.0));
            all.push(Leaf {
                part: Part::Plate,
                nth: k,
                s: s + 0.25 * step,
                v: 0.5,
                long: step * 1.30,
                half: wall * 1.06,
                lift: 0.10 * step,
                keel: 0.0,
                own,
            });
        }
        all
    }

    /// The skin under the scales: a tube a little thinner than the animal.
    #[must_use]
    pub fn hide(&self, s: f32, v: f32) -> (Vec3, Look) {
        let (p, n) = self.out(s, v);
        let look = (self.paint)(&Place {
            part: Part::Skin,
            nth: 0,
            s,
            t: s / self.long,
            v,
            on: Vec2::ZERO,
            own: 0.5,
            p,
            mid: p,
        });
        let sunk = 0.02 * self.size(s).x;
        (p - n * sunk, look)
    }

    /// The rattle: `u` round it, `t` along all of it.
    #[must_use]
    pub fn buttons(&self, u: f32, t: f32) -> (Vec3, Look) {
        let (many, [long, wide, high]) = self.rattle;
        let n = many as f32;
        let x = (t * n).min(n - 1e-4);
        let (i, f) = (x.floor(), x.fract());
        // Each button is a ring with a fat lip in front and a neck behind it;
        // the oldest ones are smaller.
        let ring =
            (0.74 + 0.26 * (f * PI).sin().max(0.0).powf(0.6)) * (1.0 - 0.10 * smooth(0.55, 1.0, f));
        let old = 1.0 - 0.46 * smooth(0.30 * n, n, x) - 0.02 * hash(vec2(i, 3.0));
        let last = if i + 1.0 >= n {
            (1.0 - f.powi(4)).max(0.0).sqrt()
        } else {
            1.0
        };
        let (s, c) = (u * TAU).sin_cos();
        // A furrow runs along each side.
        let side = 1.0 - 0.26 * (-(c / 0.24).powi(2)).exp();
        let r = ring * old * last * side;
        // They sit a little askew on each other.
        let tilt = 0.05 * (hash(vec2(i, 8.0)) - 0.5);
        let p = vec3(
            s * wide * r + tilt * wide,
            c * high * r,
            -(self.end() + x * long + 0.10 * long * c * tilt * 8.0),
        );
        let look = (self.paint)(&Place {
            part: Part::Rattle,
            nth: i as usize,
            s: -p.z,
            t: -p.z / self.long,
            v: u,
            on: vec2(side, f),
            own: hash(vec2(i, 5.0)),
            p,
            mid: p,
        });
        (p, look)
    }
}
