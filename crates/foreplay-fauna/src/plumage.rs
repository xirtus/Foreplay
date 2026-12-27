//! Plumage: every feather with its barbs, laid over a bird so that none cuts
//! through another.
//!
//! A bird is a [`Loft`]: a smooth skin along a spine. A feather is not placed
//! in space and then pushed out of its neighbours. It grows along the skin
//! itself, and rises evenly from root to tip. A feather rooted further forward
//! has therefore always risen further wherever two of them meet, and lies on
//! top, on any body, bent any way.
//!
//! Barbs are not drawn either. [`Feather3::look`] answers for one point of a
//! feather, however near: shaft, barbs, their barbules, the splits between
//! them and the ragged edge.

use crate::coat::{noise, smooth};
use crate::plan::dice;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// One slice of a body, square to the spine.
#[derive(Clone, Copy, Debug)]
pub struct Slice {
    /// Where the spine is, in millimetres.
    pub at: Vec3,
    /// From the spine to the back, to the belly, and to either side.
    pub up: f32,
    pub down: f32,
    pub wide: f32,
}

/// A skin along a spine. Places on it are millimetres along the spine, and
/// radians round it: 0 on the back, half a turn on the belly.
#[derive(Clone, Debug)]
pub struct Loft {
    slices: Vec<Slice>,
    along: Vec<Vec3>,
    back: Vec<Vec3>,
    /// How square a slice is: 1 is an ellipse.
    pub square: f32,
    /// Bulges and hollows: where, which way and how far, and how wide.
    pub swell: Vec<(Vec3, Vec3, f32)>,
    /// How far ahead of 0 it begins.
    pub start: f32,
    /// A throat filled up: from chin to breast the skin of the front comes out
    /// to the straight way between these two, so far, 0..1.
    pub throat: Option<(Vec3, Vec3, f32)>,
}

impl Loft {
    /// Through `line`, evenly every millimetre. `back` is where the back of
    /// the first slice looks.
    #[must_use]
    pub fn new(line: &[Slice], back: Vec3) -> Self {
        let get = |i: isize| line[i.clamp(0, line.len() as isize - 1) as usize];
        let curve = |i: usize, t: f32| {
            let p = [-1, 0, 1, 2].map(|k| get(i as isize + k));
            let w = [
                -0.5 * t + t * t - 0.5 * t * t * t,
                1.0 - 2.5 * t * t + 1.5 * t * t * t,
                0.5 * t + 2.0 * t * t - 1.5 * t * t * t,
                -0.5 * t * t + 0.5 * t * t * t,
            ];
            let mix = |f: fn(&Slice) -> f32| (0..4).map(|k| f(&p[k]) * w[k]).sum::<f32>();
            Slice {
                at: (0..4).map(|k| p[k].at * w[k]).sum(),
                up: mix(|s| s.up).max(0.1),
                down: mix(|s| s.down).max(0.1),
                wide: mix(|s| s.wide).max(0.1),
            }
        };
        let mut slices = vec![line[0]];
        let mut gone = 0.0;
        let mut was = line[0].at;
        for i in 0..line.len() - 1 {
            for k in 1..=200 {
                let s = curve(i, k as f32 / 200.0);
                gone += s.at.distance(was);
                was = s.at;
                if gone >= slices.len() as f32 {
                    slices.push(s);
                }
            }
        }
        let n = slices.len();
        let along: Vec<Vec3> = (0..n)
            .map(|i| (slices[(i + 1).min(n - 1)].at - slices[i.saturating_sub(1)].at).normalize())
            .collect();
        let mut up = back;
        let back = along
            .iter()
            .map(|t| {
                up = (up - *t * up.dot(*t)).normalize();
                up
            })
            .collect();
        Self {
            slices,
            along,
            back,
            square: 1.0,
            swell: Vec::new(),
            start: 0.0,
            throat: None,
        }
    }

    /// Draws it in where its spine bends so hard that slices would cross on
    /// the inner side.
    #[must_use]
    pub fn unfolded(mut self) -> Self {
        let n = self.slices.len();
        let most: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let (a, b) = (i.saturating_sub(2), (i + 2).min(n - 1));
                let turn = (self.along[b] - self.along[a]) / (b - a).max(1) as f32;
                let k = turn.dot(self.back[i]);
                [k, -k].map(|k| if k > 1e-4 { 0.86 / k } else { f32::MAX })
            })
            .collect();
        let tight = |i: usize, side: usize, had: f32| {
            // What is next to a hard bend goes in with it, a little less.
            let (a, b) = (i.saturating_sub(12), (i + 12).min(n - 1));
            (a..=b)
                .map(|k| most[k][side] + 0.02 * (k as f32 - i as f32).powi(2))
                .fold(had, f32::min)
        };
        for i in 0..n {
            self.slices[i].up = tight(i, 0, self.slices[i].up);
            self.slices[i].down = tight(i, 1, self.slices[i].down);
        }
        self
    }

    /// The same with so much more all round it, by the place along it.
    #[must_use]
    pub fn thicker(mut self, more: impl Fn(f32) -> f32) -> Self {
        for (i, s) in self.slices.iter_mut().enumerate() {
            let more = more(i as f32 - self.start);
            (s.up, s.down, s.wide) = (s.up + more, s.down + more, s.wide + more);
        }
        self
    }

    /// The same where it was made from `all` rows, up and ahead first, with the
    /// reach up, down and to the sides that `bare` has at the same places.
    #[must_use]
    pub fn shrunk(mut self, all: &[[f32; 5]], bare: &[[f32; 5]]) -> Self {
        // Where on the spine each row lies.
        let mut from = 0;
        let at: Vec<usize> = all
            .iter()
            .map(|l| {
                let far = |i: &usize| {
                    let p = self.slices[*i].at;
                    vec2(p.y - l[0], p.z - l[1]).length_squared()
                };
                from = (from..self.slices.len())
                    .min_by(|a, b| far(a).total_cmp(&far(b)))
                    .unwrap_or(from);
                from
            })
            .collect();
        for (k, w) in at.windows(2).enumerate() {
            for i in w[0]..=w[1] {
                let t = (i - w[0]) as f32 / (w[1] - w[0]).max(1) as f32;
                let t = t * t * (3.0 - 2.0 * t);
                let mix = |c: usize| bare[k][c] + (bare[k + 1][c] - bare[k][c]) * t;
                let s = &mut self.slices[i];
                (s.up, s.down, s.wide) = (mix(2), mix(3), mix(4));
            }
        }
        self
    }

    /// The slice at `a` along the spine.
    #[must_use]
    pub fn slice(&self, a: f32) -> Slice {
        self.slices[((a + self.start).max(0.0) as usize).min(self.slices.len() - 1)]
    }

    #[must_use]
    pub fn long(&self) -> f32 {
        self.slices.len() as f32 - 1.0 - self.start
    }

    /// The skin at `a` along and `r` round.
    #[must_use]
    pub fn at(&self, a: f32, r: f32) -> Vec3 {
        let a = a + self.start;
        let q = a.clamp(0.0, self.slices.len() as f32 - 1.001);
        let (i, f) = (q as usize, q.fract());
        let one = |i: usize| {
            let (s, t, b) = (self.slices[i], self.along[i], self.back[i]);
            let side = b.cross(t);
            let c = r.cos();
            let bend = |x: f32| x.signum() * x.abs().powf(self.square);
            s.at + side * s.wide * bend(r.sin()) + b * bend(c) * if c > 0.0 { s.up } else { s.down }
        };
        let p = one(i).lerp(one(i + 1), f);
        // Past either end it goes straight on.
        let p = p + self.along[i] * (a - q);
        let mut push = Vec3::ZERO;
        for (at, far, wide) in &self.swell {
            let d = p.distance_squared(*at) / (wide * wide);
            if d < 7.0 {
                push += *far * (-d).exp();
            }
        }
        let p = p + push;
        let Some((chin, breast, share)) = self.throat else {
            return p;
        };
        let way = breast - chin;
        let t = (p - chin).dot(way) / way.length_squared();
        if !(0.0..=1.0).contains(&t) {
            return p;
        }
        let ahead = way.cross(Vec3::X).normalize();
        let short = (chin - p).dot(ahead).max(0.0);
        let front = smooth(0.25, -0.60, r.cos()) * smooth(0.0, 0.20, t) * smooth(1.0, 0.45, t);
        p + ahead * (short * front * share)
    }

    /// Straight out of the skin.
    #[must_use]
    pub fn out(&self, a: f32, r: f32) -> Vec3 {
        let da = self.at(a + 1.5, r) - self.at(a - 1.5, r);
        let dr = self.at(a, r + 0.03) - self.at(a, r - 0.03);
        let n = da.cross(dr).normalize_or(Vec3::Y);
        let i = (a + self.start).clamp(0.0, self.slices.len() as f32 - 1.0) as usize;
        if n.dot(self.at(a, r) - self.slices[i].at) < 0.0 {
            -n
        } else {
            n
        }
    }

    /// Millimetres of skin for one along the spine, and for one radian.
    #[must_use]
    pub fn stretch(&self, a: f32, r: f32) -> Vec2 {
        vec2(
            self.at(a + 1.0, r).distance(self.at(a - 1.0, r)) * 0.5,
            self.at(a, r + 0.02).distance(self.at(a, r - 0.02)) / 0.04,
        )
        .max(vec2(0.05, 0.5))
    }
}

/// The make of a feather.
#[derive(Clone, Copy, Debug)]
pub struct Vane {
    pub long: f32,
    /// Half its width at the widest, for the vane on either side of the shaft.
    pub half: [f32; 2],
    /// Share of its length that rounds off at the tip.
    pub tip: f32,
    /// Between two barbs.
    pub pitch: f32,
    /// How far barbs run towards the tip for each millimetre outwards.
    pub slant: f32,
    /// How loosely the barbs hang together, 0..1.
    pub loose: f32,
    /// Half the width of the shaft at the root.
    pub shaft: f32,
    /// Share of its length that is loose down.
    pub down: f32,
    /// How far it runs out in a point, 0..1.
    pub point: f32,
}

/// A feather that lies on a [`Loft`].
#[derive(Clone, Debug)]
pub struct Feather3 {
    pub vane: Vane,
    /// Its root: along and round.
    pub root: Vec2,
    /// Radians it points away from straight back.
    pub aim: f32,
    /// Off the skin at the root, and how much more at the tip.
    pub rise: [f32; 2],
    /// Its root goes down to the skin, however high the rest lies.
    pub sunk: bool,
    /// How domed it is across, in half widths.
    pub dome: f32,
    /// What it is, for the paint.
    pub kind: u8,
    pub seed: u64,
}

/// A point of a feather, near enough to see its barbs.
#[derive(Clone, Copy, Debug)]
pub struct Barb {
    /// 0..1 along the feather and -1..1 across.
    pub u: f32,
    pub v: f32,
    /// On the shaft, 0..1.
    pub shaft: f32,
    /// Light or dark for its place in the barb.
    pub shade: f32,
    /// How the surface leans, across and along.
    pub lean: Vec2,
}

impl Vane {
    /// Half its width at `v` of its length.
    #[must_use]
    pub fn width(&self, v: f32, side: usize) -> f32 {
        let open = smooth(-0.08, 0.30, v).max(0.12);
        let t = ((v - 1.0 + self.tip) / self.tip).clamp(0.0, 1.0);
        let round = (1.0 - t * t).max(0.0).sqrt();
        // A lance: widest near its root, and hollow towards the tip.
        let lance = (1.0 - v.clamp(0.0, 1.0)).powf(0.75) * 1.15;
        self.half[side] * open * (round + (lance.min(1.0) - round) * self.point)
    }
}

impl Feather3 {
    /// The place `x` across and `s` along it, following the skin.
    pub fn grid(&self, body: &Loft, across: usize, rows: usize, mut put: impl FnMut(Vec3, Vec2)) {
        let mut p = self.root;
        let step = self.vane.long / rows as f32;
        let turn = vec2(self.aim.cos(), self.aim.sin());
        for j in 0..=rows {
            let s = j as f32 * step;
            let v = j as f32 / rows as f32;
            let k = body.stretch(p.x, p.y);
            let h = self.rise[0] * if self.sunk { smooth(0.0, 0.30, v) } else { 1.0 }
                + self.rise[1] * v;
            for i in 0..=across {
                let u = i as f32 / across as f32 * 2.0 - 1.0;
                let half =
                    self.vane.half[usize::from(u > 0.0)] * (0.35 + 0.65 * smooth(-0.1, 0.4, v));
                let x = u * half;
                let q = p + vec2(-turn.y, turn.x) * x / k;
                let dome = self.dome * half * (1.0 - u * u);
                put(
                    body.at(q.x, q.y) + body.out(q.x, q.y) * (h + dome),
                    vec2(x, s),
                );
            }
            p += turn * step / k;
        }
    }

    /// What is `x` across and `s` along, or nothing. `fine` is the width of
    /// what is looked at.
    #[must_use]
    pub fn look(&self, x: f32, s: f32, fine: f32) -> Option<Barb> {
        let f = &self.vane;
        let side = usize::from(x > 0.0);
        let ax = x.abs();
        let v = s / f.long;
        let shaft = f.shaft * (1.0 - 0.85 * v);
        if ax < shaft {
            let e = ax / shaft;
            return (v < 0.985).then_some(Barb {
                u: v,
                v: 0.0,
                shaft: 1.0,
                shade: 1.0 - 0.45 * e * e,
                lean: vec2(x.signum() * e * 0.7, 0.0),
            });
        }
        let d = |k: u64, i: i64| dice(self.seed ^ k << 8 ^ (side as u64) << 50, i as u64);
        // Which barb: they leave the shaft slanting and bend towards the tip.
        let half = f.half[side];
        let e = ax / half;
        let wave = noise(vec3(s * 0.12, ax * 0.10, side as f32 * 7.0), self.seed)
            * 0.5
            * f.loose
            * half
            * 0.10;
        let from = s - ax * f.slant * (0.72 + 0.42 * e) + wave;
        let b = from / f.pitch;
        let i = b.floor() as i64;
        let across = b - b.floor();
        // Where it ends.
        let end = f
            .width((from + half * f.slant * 0.8 * e) / f.long, side)
            .min(f.width(v, side) + 0.02);
        // Barbs end in little brushes, some longer and some shorter.
        let brush = d(9, i.div_euclid(6));
        // Those that run almost along the shaft cling into strands.
        let strand = smooth(1.8, 4.0, f.slant);
        let bunch = i.div_euclid(7);
        let ragged = 1.0 - 0.30 * strand * d(12, bunch) - (0.02 + 0.10 * f.loose) * d(1, i) - 0.12 * f.loose * brush;
        if ax > end * ragged || v > 1.0 || from < -0.12 * f.long {
            return None;
        }
        let rim = ax / end.max(1e-3);
        // Here and there the vane has come apart between two barbs.
        let cell = (0.13 * f.long).max(4.0 * f.pitch);
        let c = (from / cell).floor() as i64;
        if d(2, c) < 0.16 + 0.30 * f.loose {
            let at = (c as f32 + 0.25 + 0.5 * d(3, c)) * cell;
            let wide = (0.03 + 0.05 * d(4, c)) * cell * smooth(0.25 + 0.4 * d(5, c), 1.0, rim);
            if (from - at).abs() < wide {
                return None;
            }
        }
        // Loose at the rim and all along the downy root.
        let down = smooth(f.down, 0.5 * f.down, v);
        let apart = (f.loose * smooth(0.62, 1.0, rim)).max(down);
        if across > 1.0 - 0.62 * apart * (0.7 + 0.6 * d(6, i)) {
            return None;
        }
        let near = smooth(f.pitch * 0.9, f.pitch * 0.35, fine);
        let close = smooth(0.030, 0.012, fine);
        let ridge = (across * TAU).cos();
        // Barbules, a comb on both sides of every barb.
        let comb = ((ax * 1.25 + (across - 0.5).abs() * f.pitch * 1.6) / 0.034 * TAU).sin();
        let shade = (0.90 + 0.20 * d(7, i))
            * (1.0 + 0.55 * strand * (d(10, bunch) - 0.5))
            * (1.0 + near * (0.11 * ridge - 0.04))
            * (1.0 + close * 0.35 * comb)
            * (1.0 - 0.25 * down);
        let tilt = near * -0.30 * (across * TAU).sin() + (d(8, i) - 0.5) * 0.10
            + strand * (d(11, bunch) - 0.5) * 0.40;
        // Across the barbs, which run out and up.
        let way = vec2(-x.signum() * f.slant, 1.0).normalize();
        Some(Barb {
            u: v,
            v: rim * x.signum(),
            shaft: 0.0,
            shade,
            lean: way * tilt + vec2(x.signum() * 0.10 * e, 0.0),
        })
    }
}

/// Lay a coat: rows from front to back, every other one shifted, like tiles.
/// `make` says what grows at a place, or that nothing does.
pub fn coat(
    body: &Loft,
    seed: u64,
    range: [f32; 2],
    make: impl FnMut(f32, f32, u64) -> Option<Feather3>,
) -> Vec<Feather3> {
    coat_by(body, seed, range, 0.8, make)
}

/// The same with rows that may lie as close as `least` along the spine, for a
/// body that is blunt in front.
pub fn coat_by(
    body: &Loft,
    seed: u64,
    [from, to]: [f32; 2],
    least: f32,
    mut make: impl FnMut(f32, f32, u64) -> Option<Feather3>,
) -> Vec<Feather3> {
    let mut all: Vec<Feather3> = Vec::new();
    let mut a = from;
    let mut row = 0u64;
    while a < to {
        // The row steps by the shortest feather in it.
        let mut step = f32::MAX;
        let mut r = -PI;
        let mut k = 0u64;
        while r < PI {
            let own = row * 4_001 + k;
            let j = |i: u64| dice(seed ^ i << 20, own) - 0.5;
            let mut gap = 0.03;
            if let Some(size) = make(a, r, own) {
                let wide = size.vane.half[0] + size.vane.half[1];
                let run = body.stretch(a, r);
                gap = 0.50 * wide / run.y;
                let next = 0.26 * size.vane.long / run.x;
                step = step.min(next);
                let at =
                    r + if row.is_multiple_of(2) {
                        0.0
                    } else {
                        0.5 * gap
                    } + j(1) * 0.35 * gap;
                if let Some(mut one) = make(a + j(2) * 0.4 * next, at, own) {
                    one.aim += j(3) * 0.14;
                    let grow = 1.0 + 0.14 * j(4);
                    one.vane.long *= grow;
                    one.rise[0] += 0.25 * j(5);
                    one.seed = seed ^ own.wrapping_mul(0x9E37_79B9);
                    all.push(one);
                }
            }
            r += gap;
            k += 1;
        }
        a += if step == f32::MAX {
            1.0
        } else {
            step.max(least)
        };
        row += 1;
    }
    all
}
