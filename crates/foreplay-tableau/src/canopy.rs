// SPDX-License-Identifier: MPL-2.0
//! What stands over the arch of a picture. A series of windows keeps one family of canopies but no
//! two neighbours alike: straight, curved and threefold gables, a gallery, an open tower, a rose,
//! arches through one another, living branches.

use crate::frame::{GOLD, Opening, PALE, dye, finial, leaf, lift, tower};
use crate::props::{ball, tube, with};
use crate::stage::Thing;
use crate::stations::rack;
use crate::tracery::{Fill, ring, wheel};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};

const SIDES: [f32; 2] = [1.0, -1.0];

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Straight,
    Curved,
    Threefold,
    Gallery,
    Tower,
    Rose,
    Crossing,
    Branches,
}

/// A canopy: its bars and leaves, where its own ground shows, and the glass of the grounds.
pub(crate) struct Canopy {
    pub lines: Thing,
    /// Whether a place over the arch lies within the canopy.
    pub within: Box<dyn Fn(Vec2) -> bool>,
    /// Glass within, beside, and behind the writing at the foot.
    pub glass: [u16; 3],
    /// Cusps in the arch below.
    pub cusps: usize,
}

/// Points along a curve from `p[0]` to `p[3]`.
fn curve(p: [Vec2; 4], n: usize) -> Vec<Vec2> {
    (0..=n)
        .map(|i| {
            let t = i as f32 / n as f32;
            let s = 1.0 - t;
            p[0] * s * s * s + p[1] * 3.0 * s * s * t + p[2] * 3.0 * s * t * t + p[3] * t * t * t
        })
        .collect()
}

fn mirror(p: &[Vec2], s: f32) -> Vec<Vec2> {
    p.iter().map(|q| vec2(q.x * s, q.y)).collect()
}

/// Height of a line that runs from the side to the middle, over the place `x`.
fn over(line: &[Vec2], x: f32) -> f32 {
    let x = x.abs();
    line.windows(2).find(|w| (w[0].x - x) * (w[1].x - x) <= 0.0).map_or(f32::MIN, |w| {
        let d = w[1].x - w[0].x;
        if d.abs() < 1e-6 { w[0].y.max(w[1].y) } else { w[0].y + (w[1].y - w[0].y) * (x - w[0].x) / d }
    })
}

struct Bars(Thing);

impl Bars {
    fn add(&mut self, t: Thing) {
        self.0 = with(std::mem::take(&mut self.0), t);
    }
    fn bar(&mut self, p: &[Vec2], r: f32, z: f32, hue: Vec3) {
        if p.len() > 1 {
            self.add(dye(tube(&lift(p, z), |_| r, 10), hue));
        }
    }
    /// A moulding with a thin gold line under it and `n` leaves climbing along its back.
    fn climb(&mut self, line: &[Vec2], r: f32, n: usize, size: f32) {
        if line.len() < 2 {
            return;
        }
        self.bar(line, r, 0.016, PALE);
        let last = line.len() - 1;
        let way = |i: usize| (line[(i + 1).min(last)] - line[i.saturating_sub(1)]).normalize_or(Vec2::Y);
        let out = |i: usize| {
            let d = way(i);
            let q = vec2(-d.y, d.x);
            if q.x * line[i].x < 0.0 || (q.x * line[i].x).abs() < 1e-4 && q.y < 0.0 { -q } else { q }
        };
        let under: Vec<Vec2> = (0..=last).map(|i| line[i] - out(i) * r * 1.75).collect();
        self.bar(&under, r * 0.42, 0.008, GOLD);
        // even steps along the line, not along its numbers
        let long: Vec<f32> = std::iter::once(0.0)
            .chain(line.windows(2).scan(0.0, |s, w| {
                *s += w[0].distance(w[1]);
                Some(*s)
            }))
            .collect();
        for k in 1..n {
            let want = long[last] * k as f32 / n as f32;
            let i = long.iter().position(|l| *l >= want).unwrap_or(last);
            self.add(leaf(line[i] + out(i) * r * 0.9, (out(i) + way(i) * 0.35).normalize(), size, 0.018));
        }
    }
    fn wheel(&mut self, c: Vec2, r: f32, fill: Fill) {
        self.bar(&ring(c, r), (r * 0.10).max(0.0065), 0.008, PALE);
        self.add(wheel(c, r * 0.95, fill));
    }
}

/// The canopy for picture `number` over an arch that is `half` wide each way, springs at `foot`
/// and ends at `top`.
pub(crate) fn canopy(o: &Opening, number: usize, half: f32, foot: f32, top: f32) -> Canopy {
    use Fill::{Flames, Foils, Petals, Star, Woven};
    use Kind::{Branches, Crossing, Curved, Gallery, Rose, Straight, Threefold, Tower};
    use rack::{AMBER, BLUE, GREEN, RUBY, TEAL, VIOLET};
    let (kind, fill, small, glass, cusps) = [
        (Straight, Foils(6), Foils(4), [RUBY, BLUE, VIOLET], 5),
        (Gallery, Flames(3), Foils(3), [GREEN, RUBY, BLUE], 7),
        (Curved, Petals(8), Flames(3), [VIOLET, BLUE, RUBY], 5),
        (Branches, Foils(5), Foils(5), [BLUE, RUBY, GREEN], 3),
        (Tower, Star(8, 3), Petals(4), [BLUE, GREEN, RUBY], 5),
        (Crossing, Woven(6), Foils(3), [RUBY, BLUE, TEAL], 3),
        (Threefold, Flames(5), Foils(4), [BLUE, VIOLET, RUBY], 7),
        (Rose, Fill::Wheel(8), Foils(3), [RUBY, BLUE, VIOLET], 5),
        (Curved, Foils(3), Petals(6), [RUBY, GREEN, BLUE], 7),
        (Rose, Flames(6), Petals(4), [VIOLET, BLUE, RUBY], 3),
        (Crossing, Petals(6), Flames(3), [BLUE, RUBY, VIOLET], 5),
        (Tower, Foils(4), Foils(4), [RUBY, BLUE, GREEN], 7),
        (Branches, Petals(5), Foils(3), [VIOLET, BLUE, RUBY], 5),
        (Threefold, Foils(3), Foils(5), [GREEN, BLUE, VIOLET], 3),
        (Straight, Star(7, 3), Petals(5), [BLUE, VIOLET, AMBER], 7),
        (Gallery, Petals(6), Foils(4), [RUBY, BLUE, TEAL], 5),
        (Branches, Star(8, 3), Foils(5), [GREEN, BLUE, RUBY], 5),
    ][number.min(16)];
    let mut b = Bars(Thing { both: true, ..Thing::default() });
    let peak = (o.high - 0.20).max(top + 0.1);
    let side = vec2(half + 0.05, foot + half * 0.42);
    // how far out a thing may stand at a height, and how high at a place
    let room = |y: f32| (0..80).map(|i| i as f32 * 0.01).take_while(|x| o.inside(vec2(*x, y)) > 0.062).last().unwrap_or(0.0).min(half + 0.045);
    let hub = vec2(0.0, top + (peak - top) * 0.40);
    let mut towers = 1.0;
    let beside = |b: &mut Bars, y: f32, r: f32| {
        for s in SIDES {
            let p = vec2(s * half * 0.66, y);
            b.wheel(p, (o.inside(p) - 0.055).clamp(0.03, r), small);
        }
    };
    let within: Box<dyn Fn(Vec2) -> bool> = match kind {
        Straight | Curved => {
            let line =
                if kind == Straight { curve([side, side.lerp(vec2(0.0, peak), 0.33), side.lerp(vec2(0.0, peak), 0.67), vec2(0.0, peak)], 24) } else { curve([side, vec2(side.x * 0.93, top + 0.20), vec2(0.10, top + 0.02), vec2(0.0, peak)], 48) };
            for s in SIDES {
                b.climb(&mirror(&line, s), 0.015, if kind == Straight { 9 } else { 11 }, if kind == Straight { 0.040 } else { 0.046 });
            }
            b.add(finial(vec2(0.0, peak - 0.01), 0.055, 0.016));
            if kind == Straight {
                b.wheel(hub - vec2(0.0, 0.02), 0.088, fill);
            } else {
                b.wheel(vec2(0.0, top + 0.175), 0.064, fill);
            }
            beside(&mut b, foot + half * if kind == Straight { 1.72 } else { 1.78 }, 0.085);
            Box::new(move |p| p.y < over(&line, p.x))
        }
        Threefold => {
            let y0 = top + 0.012;
            let x = room(y0);
            b.bar(&[vec2(-x, y0), vec2(x, y0)], 0.012, 0.012, PALE);
            b.bar(&[vec2(-x, y0 - 0.022), vec2(x, y0 - 0.022)], 0.006, 0.006, GOLD);
            let mut gables = vec![(0.0, 0.215f32, peak - 0.02)];
            for s in SIDES {
                gables.push((s * 0.375, 0.150, (y0 + 0.36).min(peak)));
            }
            for (c, w, tip) in &gables {
                for s in SIDES {
                    // each climbs on its own, so the outer side is told by its own middle
                    let (a, d) = (vec2(c + w * s, y0 + 0.01), vec2(*c, *tip));
                    b.bar(&[a, d], 0.0115, 0.016, PALE);
                    let way = (d - a).normalize();
                    let out = vec2(way.y * s, -way.x * s);
                    b.bar(&[a - out * 0.019, d - out * 0.022], 0.005, 0.008, GOLD);
                    let n = if *c == 0.0 { 8 } else { 5 };
                    for i in 1..n {
                        b.add(leaf(a.lerp(d, i as f32 / n as f32) + out * 0.011, (out + way * 0.35).normalize(), 0.033, 0.018));
                    }
                }
                b.add(finial(vec2(*c, tip - 0.01), if *c == 0.0 { 0.050 } else { 0.034 }, 0.016));
                let r = w * 0.40;
                b.wheel(vec2(*c, y0 + (tip - y0) * if *c == 0.0 { 0.42 } else { 0.31 }), r * if *c == 0.0 { 0.92 } else { 0.90 }, if *c == 0.0 { fill } else { small });
            }
            for s in SIDES {
                b.wheel(vec2(s * half * 0.83, top - 0.105), 0.052, Foils(3));
            }
            towers = 0.55;
            Box::new(move |p| gables.iter().any(|(c, w, tip)| p.y > y0 && p.y < y0 + (tip - y0) * (1.0 - (p.x - c).abs() / w)))
        }
        Gallery => {
            let (y0, y1) = (top + 0.105, top + 0.345);
            for (y, r, hue) in [(y0, 0.012, PALE), (y0 - 0.020, 0.006, GOLD), (y1, 0.013, PALE), (y1 + 0.024, 0.007, GOLD)] {
                let x = room(y);
                b.bar(&[vec2(-x, y), vec2(x, y)], r, 0.012, hue);
            }
            let x = room(y1);
            let n = 9;
            let w = 2.0 * x / n as f32;
            for i in 0..n {
                let c = -x + w * (i as f32 + 0.5);
                // a light with a pointed head and a foil in it
                let r = w * 0.5;
                let spring = y1 - 0.105;
                let head: Vec<Vec2> = (0..=20)
                    .map(|k| {
                        let t = k as f32 / 10.0 - 1.0;
                        vec2(c + r * t, spring + 0.090 * (1.0 - t.abs().powf(1.7)).max(0.0).sqrt())
                    })
                    .collect();
                b.bar(&head, 0.0062, 0.010, GOLD);
                b.bar(&[vec2(c - r, y0), vec2(c - r, y1)], 0.0085, 0.012, PALE);
                b.add(dye(ball(vec3(c - r, spring, 0.012), vec3(0.014, 0.007, 0.012)), GOLD));
                b.add(leaf(vec2(c, spring + 0.030), Vec2::Y, 0.026, 0.006));
            }
            b.bar(&[vec2(x, y0), vec2(x, y1)], 0.0085, 0.012, PALE);
            // battlements, every other one with a leaf
            for i in 0..=2 * n {
                let c = -x + w * 0.5 * i as f32;
                if i % 2 == 0 {
                    b.add(dye(crate::props::beam(vec3(c, y1 + 0.052, 0.0), vec3(w * 0.50, 0.050, 0.03), Quat::IDENTITY, 0), PALE));
                    b.add(leaf(vec2(c, y1 + 0.078), Vec2::Y, 0.034, 0.010));
                }
            }
            let (c, r) = (vec2(0.0, (y1 + 0.185).min(o.high - 0.16)), 0.086);
            b.wheel(c, r, fill);
            for i in 0..5 {
                let d = Vec2::from_angle(0.35 + i as f32 * 0.61);
                b.add(leaf(c + d * r * 1.12, d, 0.040, 0.016));
            }
            for s in SIDES {
                b.wheel(vec2(s * half * 0.80, top - 0.075), 0.062, small);
                b.add(leaf(vec2(s * half * 0.50, top + 0.045), vec2(-s * 0.9, 0.1), 0.050, 0.008));
            }
            towers = 0.45;
            Box::new(move |p| (p.y > y0 && p.y < y1 && p.x.abs() < x) || p.distance(c) < r)
        }
        Tower => {
            let y0 = top + 0.150;
            let high = (o.high - 0.21 - y0).min(0.60);
            b.add(tower(0.0, y0, 0.165, high, 0.022));
            b.wheel(vec2(0.0, y0 + high * 0.255), 0.052, fill);
            for s in SIDES {
                let x = s * 0.235;
                b.add(tower(x, y0 - 0.045, 0.078, high * 0.80, 0.014));
                // flying buttresses, one over the other
                for (a, c) in [(0.0, 0.0), (0.12, 0.10)] {
                    let line = curve([vec2(side.x * 0.98, side.y + 0.16 + a), vec2(side.x * 0.90, side.y + 0.40 + a), vec2(0.36, y0 + 0.13 + c), vec2(0.27, y0 + 0.145 + c)], 24);
                    let line: Vec<Vec2> = line.into_iter().filter(|p| o.inside(*p) > 0.055).collect();
                    if a > 0.0 {
                        b.climb(&mirror(&line, s), 0.011, 6, 0.036);
                    } else {
                        b.bar(&mirror(&line, s), 0.011, 0.008, PALE);
                    }
                }
                b.bar(&[vec2(x * 0.82, y0 + 0.13), vec2(s * 0.09, y0 + 0.20)], 0.010, 0.010, PALE);
                b.wheel(vec2(s * half * 0.79, top - 0.085), 0.056, small);
            }
            towers = 0.75;
            let roof = curve([side, vec2(side.x * 0.90, side.y + 0.40), vec2(0.36, y0 + 0.13), vec2(0.0, y0 + 0.23)], 24);
            Box::new(move |p| p.y < over(&roof, p.x))
        }
        Rose => {
            let r = 0.205;
            let c = vec2(0.0, (top + 0.112 + r).min(o.high - r - 0.10));
            b.bar(&ring(c, r), 0.015, 0.016, PALE);
            b.bar(&ring(c, r * 0.90), 0.0065, 0.010, GOLD);
            b.add(wheel(c, r * 0.86, fill));
            for i in 0..11 {
                let d = Vec2::from_angle(std::f32::consts::TAU * (i as f32 / 16.0 - 0.0625));
                if o.inside(c + d * (r + 0.05)) > 0.04 {
                    b.add(leaf(c + d * (r + 0.012), d, 0.042, 0.018));
                }
            }
            for s in SIDES {
                // arms rise from the columns and carry it
                let line = curve([side, vec2(side.x * 0.92, top - 0.02), vec2(0.40, top + 0.06), vec2(r * 0.80, c.y - r * 0.66)], 30);
                b.climb(&mirror(&line, s), 0.014, 7, 0.042);
                let p = vec2(s * 0.385, top + 0.285);
                b.wheel(p, (o.inside(p) - 0.055).clamp(0.03, 0.078), small);
            }
            towers = 0.85;
            Box::new(move |p| p.distance(c) < r)
        }
        Crossing => {
            let mut arcs = Vec::new();
            for (r, w, hue) in [(2.0 * half, 0.0145, PALE), (1.52 * half, 0.0115, GOLD)] {
                for s in SIDES {
                    let c = vec2(-s * (r - half), foot);
                    let line: Vec<Vec2> = (0..=60)
                        .map(|i| {
                            let a = 1.33 * i as f32 / 60.0;
                            c + r * vec2(a.cos() * s, a.sin())
                        })
                        .filter(|p| o.inside(*p) > 0.060)
                        .collect();
                    b.bar(&line, w, if s > 0.0 { 0.018 } else { 0.006 }, hue);
                    if hue == PALE {
                        for i in 1..12 {
                            let a = 0.45 + 0.86 * i as f32 / 12.0;
                            let d = vec2(a.cos() * s, a.sin());
                            if o.inside(c + d * (r + 0.05)) > 0.05 {
                                b.add(leaf(c + d * (r + 0.010), (d + vec2(-d.y * s, d.x * s) * 0.3).normalize(), 0.036, 0.018));
                            }
                        }
                    }
                    // the end uncurls into a leaf
                    if let Some(p) = line.last() {
                        for k in [-0.7f32, 0.0, 0.7] {
                            b.add(leaf(*p, Vec2::from_angle(k).rotate(vec2(-s, 0.25)), 0.044, 0.022));
                        }
                    }
                    arcs.push((c, r));
                }
            }
            b.wheel(vec2(0.0, top + 0.205), 0.082, fill);
            b.add(finial(vec2(0.0, foot + half * 1.72), 0.050, 0.02));
            for s in SIDES {
                b.wheel(vec2(s * half * 0.62, top + 0.225), 0.060, small);
            }
            towers = 0.70;
            // under the high arch, but not under the low one
            Box::new(move |p| {
                let under = |k: usize| arcs[k..k + 2].iter().all(|(c, r)| p.distance(*c) < *r);
                under(0) != under(2)
            })
        }
        Branches => {
            let n = |k: f32| crate::props::noise(vec3(k * 3.7 + number as f32, 1.5, 0.5));
            for s in SIDES {
                // a bough grows out of the column, over the arch, across the other, and curls up
                let mut line = curve([side - vec2(0.0, 0.10), vec2(side.x * 0.98, top - 0.02), vec2(0.36, top + 0.10), vec2(0.0, top + 0.135)], 40);
                let hub = vec2(-0.185, top + 0.325);
                let from = *line.last().unwrap_or(&hub);
                let (a0, r0) = ((from - hub).y.atan2((from - hub).x), from.distance(hub));
                line.extend((1..=70).map(|i| {
                    let t = i as f32 / 70.0;
                    hub + r0 * (1.0 - t).powf(0.75).mul_add(0.86, 0.14) * Vec2::from_angle(a0 - t * 8.0)
                }));
                let line: Vec<Vec2> = line.into_iter().filter(|p| o.inside(*p) > 0.05).enumerate().map(|(i, p)| p + 0.006 * vec2(n(i as f32 * 0.21) - 0.5, n(i as f32 * 0.17 + 9.0) - 0.5)).collect();
                let line = mirror(&line, s);
                let mut t = tube(&lift(&line, if s > 0.0 { 0.026 } else { 0.004 }), |t| 0.021 * (1.0 - 0.62 * t) * (0.86 + 0.30 * n(t * 26.0)), 12);
                t.tint = t.at.iter().map(|p| PALE.lerp(GOLD, 0.35) * (0.62 + 0.55 * crate::props::noise(*p * vec3(70.0, 22.0, 70.0)))).collect();
                b.add(t);
                // knots where twigs were cut, leaves and buds
                let m = line.len();
                for k in 1..15 {
                    let i = k * (m - 1) / 15;
                    let d = (line[(i + 1).min(m - 1)] - line[i - 1]).normalize_or(Vec2::Y);
                    let q = d.perp() * if k % 2 == 0 { 1.0 } else { -1.0 };
                    let z = if s > 0.0 { 0.040 } else { 0.018 };
                    match k % 3 {
                        0 => b.add(dye(ball((line[i] + q * 0.016).extend(z), vec3(0.013, 0.013, 0.013)), PALE)),
                        _ => {
                            let to = line[i] + (q + d * 0.6).normalize() * 0.038;
                            let clear = to.distance(vec2(0.0, top + 0.47)) > 0.115 && SIDES.iter().all(|s| to.distance(vec2(0.185 * s, top + 0.325)) > 0.085);
                            if clear && o.inside(to) > 0.055 && over(&crate::frame::arch(half, foot, half * 0.98, 30), to.x) < to.y {
                                b.bar(&[line[i], to], 0.0065, z, GOLD);
                                b.add(leaf(to, (q + d * 0.5).normalize(), 0.052, z));
                            }
                        }
                    }
                }
                b.wheel(vec2(-s * 0.185, top + 0.325), 0.046, small);
            }
            b.wheel(vec2(0.0, top + 0.47), 0.074, fill);
            b.add(finial(vec2(0.0, top + 0.545), 0.040, 0.016));
            towers = 0.0;
            let c = SIDES.map(|s| vec2(0.185 * s, top + 0.325));
            let roof = curve([side - vec2(0.0, 0.10), vec2(side.x * 0.98, top - 0.02), vec2(0.36, top + 0.10), vec2(0.0, top + 0.135)], 40);
            Box::new(move |p| p.y < over(&roof, p.x) || c.iter().any(|c| p.distance(*c) < 0.172) || p.distance(vec2(0.0, top + 0.47)) < 0.074)
        }
    };
    // little towers over the columns, as far as the opening leaves room
    let x = half + 0.032;
    let mut free = 0.0;
    while o.inside(vec2(x + 0.03, foot + 0.02 + free)) > 0.035 {
        free += 0.01;
    }
    for s in SIDES {
        if towers > 0.0 {
            b.add(tower(x * s, foot + 0.012, 0.052, (free * towers).max(0.2), 0.03));
        } else {
            b.add(finial(vec2(x * s, foot + 0.02), 0.050, 0.03));
        }
    }
    Canopy { lines: b.0, within, glass, cusps }
}
