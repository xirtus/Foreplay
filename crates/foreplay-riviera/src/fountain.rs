// SPDX-License-Identifier: MPL-2.0
//! The fountains of the harbour and of the hill town: our own design.
//!
//! Steps of worn stone, a basin whose wall is carved with rolling waves, a floor of small
//! glazed tiles laid in a star of waves, and in the middle either four dolphins that carry a shell on their
//! tails, or a leafy column with masks. The water is not part of the model: [`Fountain`] says
//! where it stands and along which lines it falls.

use crate::sculpt::*;
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, soft_box, sweep, tube};
use foreplay_polyamour::fair_palace_ornament::lion_mask;
use foreplay_polyamour::handmade_kit::Rng;
use std::f64::consts::{FRAC_PI_4, PI, TAU};

/// What stands in the basin and carries the bowls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carrier {
    /// Four dolphins on rocks, tails up.
    Dolphins,
    /// A fluted column in leaves, with lion masks that spout.
    Column,
}

/// Sizes in metres.
#[derive(Clone, Debug, PartialEq)]
pub struct FountainSpec {
    /// Outer edge of the rim, at its widest.
    pub radius: f64,
    /// Top of the rim above the paving.
    pub rim: f64,
    /// 0 is a round basin; 4 has four lobes with a corner between each two.
    pub lobes: u32,
    pub steps: u32,
    pub carrier: Carrier,
    /// Bowls over one another.
    pub bowls: u32,
    /// Lip of the highest bowl.
    pub height: f64,
    pub relief: Relief,
    pub stone: Stuff,
    /// 0 is new, 1 is a few hundred years old: how far the whole has settled.
    pub age: f64,
    pub seed: u64,
}

impl FountainSpec {
    /// The harbour's: four lobes and four dolphins.
    #[must_use]
    pub const fn harbour() -> Self {
        Self {
            radius: 2.55,
            rim: 0.78,
            lobes: 4,
            steps: 2,
            carrier: Carrier::Dolphins,
            bowls: 2,
            height: 2.75,
            relief: Relief::Waves { pitch: 0.38 },
            stone: Stuff::Limestone,
            age: 0.6,
            seed: 11,
        }
    }
    /// The hill town's: round, with a leafy column. Its rim is where skaters expect it.
    #[must_use]
    pub const fn hill_town() -> Self {
        Self {
            radius: 3.70,
            rim: 0.84,
            lobes: 0,
            steps: 1,
            carrier: Carrier::Column,
            bowls: 3,
            height: 3.90,
            relief: Relief::Shells { pitch: 0.50 },
            stone: Stuff::Limestone,
            age: 0.8,
            seed: 12,
        }
    }
}

/// Falling water: a line through the air and how thick the strand is where it starts.
#[derive(Clone, Debug, PartialEq)]
pub struct Stream {
    pub line: Vec<DVec3>,
    pub radius: f64,
}

/// Still water: its outline seen from above, anticlockwise, and its level.
#[derive(Clone, Debug, PartialEq)]
pub struct Pool {
    pub outline: Vec<DVec2>,
    pub level: f64,
    /// Radius in the middle where something stands in it.
    pub hole: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fountain {
    pub model: BuildingModel,
    pub pools: Vec<Pool>,
    pub streams: Vec<Stream>,
    /// Middle line of the rim's top.
    pub rim: Vec<DVec3>,
    /// Outer edge of the lowest step.
    pub reach: f64,
}

/// The way water falls from `at` with the speed `v` down to the level `to`.
fn fall(at: DVec3, v: DVec3, to: f64) -> Vec<DVec3> {
    const G: f64 = 9.81;
    let drop = at.y - to;
    let t = (v.y + (v.y * v.y + 2.0 * G * drop.max(0.0)).sqrt()) / G;
    let n = 14;
    (0..=n)
        .map(|i| {
            let t = t * f64::from(i) / f64::from(n);
            at + v * t - DVec3::Y * (0.5 * G * t * t)
        })
        .collect()
}

/// Outline of the basin, anticlockwise from above, closed (the last point is the first).
fn plan(s: &FountainSpec) -> Vec<DVec3> {
    let n = 240usize;
    let at = |a: f64| -> f64 {
        if s.lobes < 3 {
            return s.radius;
        }
        let half = PI / f64::from(s.lobes);
        // a round lobe about its own middle, and between two lobes the corner of a square
        let b = (a + half).rem_euclid(2.0 * half) - half;
        let r = s.radius * half.sin() * 0.78;
        let c = s.radius - r;
        let lobe = {
            let k = c * b.sin();
            if k.abs() < r { c * b.cos() + (r * r - k * k).sqrt() } else { 0.0 }
        };
        let e = half - b.abs();
        // the corner sticks out between them
        let corner = s.radius * 0.885 * (FRAC_PI_4).cos() / (FRAC_PI_4 - e).cos().max(0.2);
        lobe.max(corner.min(s.radius * 0.885))
    };
    // the corners themselves have to be among the points
    let mut angles: Vec<f64> = (0..n).map(|i| TAU * i as f64 / n as f64).collect();
    if s.lobes >= 3 {
        let half = PI / f64::from(s.lobes);
        let mut corners = Vec::new();
        for k in 0..s.lobes {
            // where lobe and corner meet
            let mid = 2.0 * half * f64::from(k);
            for side in [-1.0, 1.0] {
                let (mut lo, mut hi) = (0.0, half);
                let only_lobe = |b: f64| {
                    let r = s.radius * half.sin() * 0.78;
                    let c = s.radius - r;
                    let q = c * b.sin();
                    if q.abs() < r { c * b.cos() + (r * r - q * q).sqrt() } else { 0.0 }
                };
                for _ in 0..40 {
                    let m = 0.5 * (lo + hi);
                    if at(m) > only_lobe(m) + 1e-9 { hi = m } else { lo = m }
                }
                corners.push((mid + side * lo).rem_euclid(TAU));
            }
            corners.push((mid + half).rem_euclid(TAU));
        }
        // between lobe and corner the line is straight; points there would only fold when it is
        // moved inwards
        let lobe = {
            let (first, mid) = (corners[1], half);
            mid - first
        };
        angles.retain(|a| ((a + half).rem_euclid(2.0 * half) - half).abs() < half - lobe - 0.02);
        angles.extend(corners);
        angles.sort_by(f64::total_cmp);
    }
    let mut p: Vec<DVec3> = angles.iter().map(|&a| v3(a.cos() * at(a), 0.0, -a.sin() * at(a))).collect();
    p.push(p[0]);
    p
}

/// The outline moved inwards by `d`.
fn inset(p: &[DVec3], d: f64) -> Vec<DVec3> {
    let n = p.len() - 1;
    let mut q: Vec<DVec3> = (0..n)
        .map(|i| {
            let (a, b) = ((p[i] - p[(i + n - 1) % n]).normalize_or_zero(), (p[(i + 1) % n] - p[i]).normalize_or_zero());
            let (na, nb) = (a.cross(DVec3::Y), b.cross(DVec3::Y));
            p[i] - (na + nb) / (1.0 + na.dot(nb)).max(0.5) * d
        })
        .collect();
    q.push(q[0]);
    q
}

/// Cuts a closed line into `n` stones of about the same length, with `gap` between them.
fn stones(line: &[DVec3], n: usize, gap: f64, shift: f64) -> Vec<(Vec<DVec3>, f64)> {
    let mut run = vec![0.0];
    for w in line.windows(2) {
        run.push(run[run.len() - 1] + w[0].distance(w[1]));
    }
    let all = run[run.len() - 1];
    let at = |s: f64| -> DVec3 {
        let s = s.rem_euclid(all);
        let i = run.partition_point(|r| *r <= s).clamp(1, line.len() - 1);
        line[i - 1].lerp(line[i], (s - run[i - 1]) / (run[i] - run[i - 1]).max(1e-9))
    };
    // a corner is one stone with what stands close to it: no joint falls in these stretches
    let mut whole: Vec<[f64; 2]> = Vec::new();
    for i in 0..line.len() - 1 {
        let before = if i == 0 { line.len() - 2 } else { i - 1 };
        let (d, e) = ((line[i] - line[before]).normalize_or_zero(), (line[i + 1] - line[i]).normalize_or_zero());
        if d.dot(e) < 0.96 && d != DVec3::ZERO && e != DVec3::ZERO {
            match whole.last_mut() {
                Some(w) if run[i] - w[1] < 0.5 => w[1] = run[i] + 0.12,
                _ => whole.push([run[i] - 0.12, run[i] + 0.12]),
            }
        }
    }
    let joint = |k: usize| {
        let s = (k as f64 + shift) * all / n as f64;
        let turn = (s / all).floor() * all;
        whole.iter().find(|w| s - turn > w[0] && s - turn < w[1]).map_or(s, |w| turn + if s - turn - w[0] < w[1] - s + turn { w[0] } else { w[1] })
    };
    (0..n)
        .filter(|&k| joint(k + 1) - joint(k) > 0.03)
        .map(|k| {
            let (a, b) = (joint(k) + gap * 0.5, joint(k + 1) - gap * 0.5);
            let mut p = vec![at(a)];
            for round in 0..2 {
                p.extend((1..line.len()).filter(|&i| {
                    let s = run[i] + all * f64::from(round);
                    s > a + 0.012 && s < b - 0.012
                }).map(|i| line[i]));
            }
            p.push(at(b));
            (p, a)
        })
        .collect()
}

fn length(line: &[DVec3]) -> f64 {
    line.windows(2).map(|w| w[0].distance(w[1])).sum()
}

/// A bead from the foot of `p` to its top, bulging out by `r`.
fn roll(p: DVec2, r: f64, n: usize) -> impl Iterator<Item = DVec2> {
    (0..=n).map(move |i| {
        let a = -PI * 0.5 + PI * i as f64 / n as f64;
        p + v2(a.cos() * r, (a.sin() + 1.0) * r)
    })
}

/// Builds one.
#[must_use]
pub fn fountain(s: &FountainSpec) -> Fountain {
    let mut m = BuildingModel { bears: true, ..Default::default() };
    let mut rng = Rng::new(s.seed);
    let edge = plan(s);
    let st = s.stone;
    let thick = 0.36;

    // steps: rings of wedge stones, their edges rounded by shoes
    let (tread, rise) = (0.38, 0.13);
    let mut reach = s.radius;
    for k in 0..s.steps {
        let out = s.radius + 0.10 + tread * f64::from(s.steps - k);
        reach = reach.max(out);
        let y = [rise * f64::from(k), rise * f64::from(k + 1)];
        let n = (TAU * out / 0.80).round() as usize;
        let inner = s.radius * if s.lobes < 3 { 0.90 } else { 0.70 };
        let turn = rng.next();
        for i in 0..n {
            let cut = |i: f64| TAU * (i + turn) / n as f64;
            let gap = 0.004 / out;
            let (a, b) = (cut(i as f64) + gap, cut(i as f64 + 1.0) - gap);
            let line: Vec<DVec3> = (0..=6).map(|j| a + (b - a) * f64::from(j) / 6.0).map(|a| v3(a.cos(), 0.0, -a.sin()) * out).collect();
            let (h, sink) = (y[1] - y[0], rng.next() * 0.006);
            let deep = out - inner - tread * f64::from(k);
            let profile = [
                v2(-deep, 0.0), v2(-0.03, 0.0), v2(-0.03, h * 0.45), v2(-0.008, h * 0.55), v2(0.0, h * 0.72),
                v2(-0.006, h * 0.90), v2(-0.022, h * 0.985), v2(-0.05, h - sink), v2(-deep, h - sink),
            ];
            m.once(sweep(&profile, &line.iter().map(|p| *p + DVec3::Y * y[0]).collect::<Vec<_>>(), DVec3::Y, false), st);
        }
    }
    let floor = rise * f64::from(s.steps);
    // the basin: foot, carved wall, rim
    let (foot, cap) = (0.12, 0.15);
    let wall = [floor + foot, s.rim - cap];
    let die = inset(&edge, 0.10);
    let count = |l: f64| ((length(&edge) / l / 4.0).round() as usize * 4).max(4);
    let lift = |p: &[DVec3], y: f64| p.iter().map(|q| *q + DVec3::Y * y).collect::<Vec<_>>();
    for (p, _) in stones(&die, count(0.95), 0.004, 0.13) {
        let mut q = vec![v2(-thick, 0.0), v2(0.075, 0.0), v2(0.075, 0.035)];
        q.extend(roll(v2(0.045, 0.035), 0.024, 6));
        q.extend([v2(0.040, 0.088), v2(0.018, 0.100), v2(0.006, foot), v2(-thick, foot)]);
        m.once(sweep(&q, &lift(&p, floor), DVec3::Y, false), st);
    }
    let fine = 0.011;
    // whole patterns round the basin
    let round = length(&die);
    let fit = |pitch: f64| round / (round / pitch / 4.0).round().max(1.0) / 4.0;
    let relief = match s.relief {
        Relief::Plain => Relief::Plain,
        Relief::Waves { pitch } => Relief::Waves { pitch: fit(pitch) },
        Relief::Shells { pitch } => Relief::Shells { pitch: fit(pitch) },
        Relief::Flutes { pitch } => Relief::Flutes { pitch: fit(pitch) },
        Relief::Lobes { pitch } => Relief::Lobes { pitch: fit(pitch) },
        Relief::Braid { pitch } => Relief::Braid { pitch: fit(pitch) },
    };
    for (p, s0) in stones(&die, count(0.80), 0.003, 0.5) {
        m.once(carved_stone(&stations(&p, fine), wall, thick, relief, 0.030, s0, fine), st);
    }
    for (p, _) in stones(&die, count(1.15), 0.004, 0.31) {
        // hollow under the rim, then a round edge that people sit on
        let wear = 0.004 + 0.005 * rng.next();
        let mut q = vec![v2(-thick - 0.05, 0.0), v2(0.006, 0.0), v2(0.012, 0.012), v2(0.022, 0.028), v2(0.040, 0.038), v2(0.040, 0.050)];
        q.extend(roll(v2(0.058, 0.050), (cap - 0.058) * 0.5, 8));
        q.extend([v2(0.030, cap - wear * 0.4), v2(-thick * 0.5, cap - wear), v2(-thick + 0.01, cap - wear * 0.6), v2(-thick - 0.035, cap - 0.014), v2(-thick - 0.05, cap - 0.045)]);
        m.once(sweep(&q, &lift(&p, s.rim - cap), DVec3::Y, false), st);
    }
    let rim: Vec<DVec3> = lift(&inset(&edge, 0.10 + thick * 0.5), s.rim);

    // inside: glazed tiles, rows up the wall and rings of small ones on the floor
    let bed = floor + 0.06;
    let level = s.rim - 0.17;
    let inner = inset(&edge, 0.10 + thick);
    let rows = (((s.rim - cap - bed) / 0.105).floor() as usize).max(1);
    let tall = (s.rim - cap - bed) / rows as f64;
    let n = (length(&inner) / 0.115).round() as usize;
    for r in 0..rows {
        for (i, (p, _)) in stones(&inner, n, 0.004, 0.0).into_iter().enumerate() {
            let (a, b) = (p[0], p[p.len() - 1]);
            // the rows under the rim make a border
            m.tint = if r + 1 == rows { 0.92 } else if r + 2 == rows { if i % 2 == 0 { 0.15 } else { 0.92 } } else { 0.30 + 0.35 * rng.next() } as f32;
            let y = bed + tall * r as f64;
            let q = [v2(0.0, 0.0), v2(0.0, tall - 0.004), v2(-0.009, tall - 0.004), v2(-0.012, tall - 0.008), v2(-0.012, 0.004), v2(-0.009, 0.0)];
            let q: Vec<DVec2> = q.iter().rev().copied().collect();
            m.once(sweep(&q, &[a + DVec3::Y * y, b + DVec3::Y * y], DVec3::Y, false), Stuff::GlazedTile);
        }
    }
    m.tint = 0.0;
    // bed of the basin
    let slab: Vec<DVec2> = inner[..inner.len() - 1].iter().map(|p| v2(p.x, -p.z)).collect();
    let mut plate = foreplay_polyamour::building_trim::plate(&slab, floor - 0.02, bed, 0.004);
    for v in &mut plate.vertices {
        (v.pos, v.normal) = ([v.pos[0], v.pos[2], -v.pos[1]], [v.normal[0], v.normal[2], -v.normal[1]]);
    }
    m.once(plate, Stuff::Mortar);
    let within = |p: DVec2, d: f64| {
        let k = slab.len();
        (0..k).all(|i| {
            let (a, b) = (slab[i], slab[(i + 1) % k]);
            // near enough for a star-shaped outline: only the edge the point looks at counts
            let (ca, cb) = (a.perp_dot(p), p.perp_dot(b));
            ca < 0.0 || cb < 0.0 || p.length_squared() < 1e-9 || (b - a).normalize().perp_dot(p - a) > d
        })
    };
    let size = 0.075;
    let tile = {
        // a flat top with worn edges down into the mortar; nobody sees more of so many
        let mut t = PieceMesh::default();
        let at = |r: f64, h: f64| [v3(-r, h, r), v3(r, h, r), v3(r, h, -r), v3(-r, h, -r)].map(|p| p * size * 0.5);
        let (top, foot) = (at(0.87, 0.10), at(0.95, 0.0));
        crate::house::face_marked(&mut t, &top, 0.3);
        for i in 0..4 {
            let j = (i + 1) % 4;
            crate::house::face_marked(&mut t, &[foot[i], foot[j], top[j], top[i]], 0.3);
        }
        m.shape(t, Stuff::GlazedTile)
    };
    let hole = match s.carrier {
        Carrier::Dolphins => 0.42,
        Carrier::Column => 0.55,
    };
    // rings of small tiles; their colours make a star of waves
    let mut r = hole;
    while r < s.radius {
        let n = (TAU * r / size).floor() as usize;
        let shift = rng.next();
        for i in 0..n {
            let a = TAU * (i as f64 + shift) / n as f64;
            let p = v2(a.cos(), a.sin()) * r;
            if !within(p, size * 0.55) {
                continue;
            }
            let k = f64::from(s.lobes.max(8));
            let wave = r / s.radius * 7.0 + 0.9 * (a * k).cos() * (r / s.radius);
            let band = (wave.rem_euclid(1.0) * 4.0).floor();
            m.tint = ([0.12, 0.38, 0.62, 0.90][band as usize & 3] + rng.pm(0.05)) as f32;
            m.place(tile, v3(p.x, bed, -p.y), DMat3::from_rotation_y(a + rng.pm(0.02)) * DMat3::from_rotation_x(rng.pm(0.02)), v3(1.0, 1.0, (TAU * r / n as f64) / size));
        }
        r += size;
    }
    m.tint = 0.0;

    let mut streams = Vec::new();
    let mut pools = vec![Pool { outline: slab.clone(), level, hole: 0.0 }];
    // the middle
    let bowls = s.bowls.max(1);
    let first = floor + if s.carrier == Carrier::Dolphins { 1.40 } else { 1.72 };
    let big = s.radius * if s.carrier == Carrier::Dolphins { 0.47 } else { 0.40 };
    let stem = 0.115 + 0.025 * s.radius;
    match s.carrier {
        Carrier::Dolphins => {
            // rocks the dolphins lie on
            for i in 0..9 {
                let a = TAU * f64::from(i) / 8.0 + rng.pm(0.2);
                let (d, w) = if i == 8 { (0.0, 1.10) } else { (0.52 + rng.pm(0.07), 0.56 + 0.16 * rng.next()) };
                let y = v3(w, if i == 8 { 0.66 } else { 0.42 + 0.14 * rng.next() }, w * (0.85 + 0.2 * rng.next()));
                let b = boulder(y, s.seed + i as u64, 0.030);
                let id = m.shape(b, Stuff::Travertine);
                m.stand(id, v3(a.cos() * d, bed, a.sin() * d), rng.next() * TAU);
            }
            let id = m.shape(dolphin(0.0095), st);
            for i in 0..4 {
                let a = TAU * (f64::from(i) + 0.5) / 4.0;
                let out = v3(a.sin(), 0.0, a.cos());
                let grow = 0.98 + 0.04 * rng.next();
                let at = out * 0.56 + DVec3::Y * (floor + 0.30);
                let turn = DMat3::from_rotation_y(a + rng.pm(0.05));
                m.place(id, at, turn, DVec3::splat(grow));
                let mouth = at + turn * v3(0.0, 0.165, 0.36);
                let v = out * (1.35 + 0.35 * (s.radius - 1.8).max(0.0)) + DVec3::Y * 0.55;
                streams.push(Stream { line: fall(mouth, v, level), radius: 0.021 });
            }
            // the shaft behind the tails
            let y = [floor + 0.45, first];
            let h = y[1] - y[0];
            let p = [v2(0.20, 0.0), v2(0.165, 0.10 * h), v2(0.14, 0.45 * h), v2(0.15, 0.75 * h), v2(0.21, 0.93 * h), v2(0.24, h)];
            let id = m.shape(turned(&p, 72, 12, &|t| 0.016 * smooth(0.05, 0.2, t) * smooth(h - 0.03, h - 0.15, t)), st);
            m.stand(id, DVec3::Y * y[0], 0.0);
        }
        Carrier::Column => {
            // an eight-sided pedestal with sunk panels and masks
            let half = |r: f64| (0..=8).map(|i| TAU * (f64::from(i) + 0.5) / 8.0).map(|a| v3(a.cos(), 0.0, -a.sin()) * r).collect::<Vec<_>>();
            let y0 = bed;
            for (i, (p, _)) in stones(&half(0.60), 8, 0.0, 0.0).into_iter().enumerate() {
                let y = y0;
                let mut q = vec![v2(-0.34, 0.0), v2(0.06, 0.0), v2(0.06, 0.10)];
                q.extend(roll(v2(0.02, 0.10), 0.030, 6));
                q.extend([v2(0.0, 0.18), v2(-0.02, 0.20), v2(-0.34, 0.20)]);
                m.once(sweep(&q, &lift(&p, y), DVec3::Y, false), st);
                let face = stations(&p, 0.012).into_iter().map(|(a, o)| (a - o * 0.045, o)).collect::<Vec<_>>();
                let l = length(&p);
                let up = [y + 0.20, y + 0.84];
                m.once(carved_stone(&face, up, 0.28, if i % 2 == 0 { Relief::Shells { pitch: l } } else { Relief::Flutes { pitch: l / 5.0 } }, 0.034, 0.0, 0.012), st);
                let mut q = vec![v2(-0.34, 0.0), v2(-0.035, 0.0), v2(-0.01, 0.02)];
                q.extend(roll(v2(0.02, 0.02), 0.026, 6));
                q.extend([v2(0.055, 0.075), v2(0.055, 0.105), v2(-0.02, 0.125), v2(-0.34, 0.14)]);
                m.once(sweep(&q, &lift(&p, y + 0.84), DVec3::Y, false), st);
            }
            let core = m.shape(turned(&[v2(0.36, 0.0), v2(0.36, 0.95)], 24, 0, &|_| 0.0), Stuff::Mortar);
            m.stand(core, DVec3::Y * y0, 0.0);
            let mask = m.shape(lion_mask(2), Stuff::Bronze);
            for i in 0..4 {
                let a = TAU * f64::from(i) / 4.0;
                let out = v3(a.sin(), 0.0, a.cos());
                let at = out * 0.555 + DVec3::Y * (y0 + 0.62);
                m.place(mask, at, DMat3::from_rotation_y(a), DVec3::splat(0.25));
                let mouth = at + out * 0.115 - DVec3::Y * 0.045;
                let spout = tube(&[mouth - out * 0.10, mouth + out * 0.03], 0.017, 12);
                m.once(spout, Stuff::Bronze);
                streams.push(Stream { line: fall(mouth + out * 0.03, out * 1.7, level), radius: 0.017 });
            }
            // the shaft: fluted, with a skirt of leaves
            let y = [y0 + 0.98, first];
            let h = y[1] - y[0];
            let out = move |t: f64| {
                let t = (t / h).clamp(0.0, 1.0);
                0.235 - 0.075 * smooth(0.0, 0.35, t) + 0.10 * smooth(0.72, 1.0, t)
            };
            let p: Vec<DVec2> = [v2(0.30, -0.02), v2(0.30, 0.02)].into_iter().chain((1..=20).map(|i| h * f64::from(i) / 20.0).map(|t| v2(out(t), t))).collect();
            let id = m.shape(turned(&p, 96, 16, &|t| 0.018 * smooth(0.12, 0.25, t) * smooth(h - 0.02, h - 0.14, t)), st);
            m.stand(id, DVec3::Y * y[0], 0.0);
            let id = m.shape(leaf(0.155, 0.27 * h + 0.10, 0.02, &out, 2), st);
            for i in 0..8 {
                m.stand(id, DVec3::Y * y[0], TAU * f64::from(i) / 8.0);
            }
        }
    }
    // bowls over one another, each fed by the one above
    let mut under = level;
    let mut lips: Vec<(ShellBowl, f64)> = Vec::new();
    for b in 0..bowls {
        let t = f64::from(b) / f64::from(bowls.max(2) - 1);
        let r = big * (1.0 - 0.56 * t);
        let bowl = ShellBowl { radius: r, height: 0.26 * r + 0.09, foot: stem * (1.7 - 0.7 * t), ribs: 20 - 4 * b.min(2) };
        let y = first + (s.height - first - bowl.height) * if bowls > 1 { t } else { 0.0 };
        let id = m.shape(bowl.mesh(), st);
        m.stand(id, DVec3::Y * y, 0.0);
        let water = y + bowl.water();
        let n = 96;
        pools.push(Pool {
            outline: (0..n).map(|i| TAU * f64::from(i) / f64::from(n)).map(|a| v2(a.cos(), a.sin()) * r * 0.955).collect(),
            level: water,
            hole: 0.05,
        });
        for i in 0..bowl.ribs {
            let a = TAU * f64::from(i) / f64::from(bowl.ribs);
            let lip = bowl.lip(a) + DVec3::Y * (y + 0.004);
            let out = v3(a.cos(), 0.0, -a.sin());
            // no two strands carry the same water
            let k = 0.55 + 0.75 * rng.next();
            streams.push(Stream { line: fall(lip + out * 0.004, out * (0.16 + 0.16 * k), under + 0.0), radius: 0.0095 * k.sqrt() });
        }
        under = water;
        lips.push((bowl, y));
    }
    // stems between the bowls, with leaves, and the pine cone on top
    for w in lips.windows(2) {
        let y = [w[0].1 + 0.05, w[1].1 + 0.02];
        let h = y[1] - y[0];
        let k = w[1].0.foot;
        let out = move |t: f64| {
            let t = (t / h).clamp(0.0, 1.0);
            k * (1.25 - 0.55 * smooth(0.10, 0.30, t) + 0.28 * (PI * smooth(0.28, 0.72, t)).sin() + 0.25 * smooth(0.82, 1.0, t))
        };
        let p: Vec<DVec2> = (0..=28).map(|i| h * f64::from(i) / 28.0).map(|t| v2(out(t), t)).collect();
        let id = m.shape(turned(&p, 72, 12, &|t| 0.07 * k * smooth(0.36 * h, 0.5 * h, t) * smooth(0.9 * h, 0.74 * h, t)), st);
        m.stand(id, DVec3::Y * y[0], 0.0);
        let id = m.shape(leaf(k * 1.0, h * 0.40, h * 0.24, &out, 1), st);
        for i in 0..7 {
            m.stand(id, DVec3::Y * y[0], TAU * f64::from(i) / 7.0);
        }
    }
    let (last, y) = lips[lips.len() - 1];
    let (r, h) = (0.105 + 0.010 * s.radius, 0.30 + 0.02 * s.radius);
    let y = y + last.height * 0.35;
    let id = m.shape(turned(&[v2(r * 0.55, 0.0), v2(r * 0.45, 0.05), v2(r * 0.95, 0.11), v2(r * 1.0, 0.125), v2(r * 0.55, 0.15)], 48, 0, &|_| 0.0), st);
    m.stand(id, DVec3::Y * y, 0.0);
    let core = m.shape(turned(&(0..=12).map(|i| f64::from(i) / 12.0).map(|t| v2(r * 0.74 * (PI * (0.16 + 0.84 * t)).sin().max(0.0).powf(0.62), h * 0.95 * t)).collect::<Vec<_>>(), 24, 0, &|_| 0.0), st);
    let y = y + 0.14;
    m.stand(core, DVec3::Y * y, 0.0);
    let id = m.shape(cone_scale(1), st);
    for (at, turn, size) in cone_places(r, h, 74) {
        m.place(id, at + DVec3::Y * y, turn, DVec3::splat(size));
    }
    // five thin jets over the cone
    let top = y + h * 0.97;
    for i in 0..7 {
        let a = TAU * f64::from(i) / 7.0 + 0.3;
        let out = v3(a.cos(), 0.0, a.sin());
        streams.push(Stream { line: fall(DVec3::Y * top + out * 0.012, out * (0.34 + 0.05 * rng.next()) + DVec3::Y * (1.75 + 0.2 * rng.next()), under), radius: 0.0070 });
    }
    // cramps of lead over some joints of the rim, as old rims have them
    let lead = m.shape({
        let mut c = soft_box(v3(-0.055, -0.004, -0.009), v3(0.055, 0.002, 0.009), 0.002);
        join(&mut c, &soft_box(v3(-0.060, -0.004, -0.020), v3(-0.042, 0.002, 0.020), 0.002));
        join(&mut c, &soft_box(v3(0.042, -0.004, -0.020), v3(0.060, 0.002, 0.020), 0.002));
        c
    }, Stuff::Lead);
    let joints = stones(&rim, count(1.15), 0.004, 0.31);
    for (p, _) in &joints {
        let d = p[1] - p[0];
        m.stand(lead, p[0] - DVec3::Y * 0.004, (-d.z).atan2(d.x));
    }
    if s.age > 0.0 {
        m.rumple(s.seed, 0.25 + 0.75 * s.age);
    }
    Fountain { model: m, pools, streams, rim, reach }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_fountains_stand_on_the_paving_and_hold_their_water() {
        for s in [FountainSpec::harbour(), FountainSpec::hill_town()] {
            let f = fountain(&s);
            let (lo, hi) = f.model.bounds().unwrap();
            assert!(lo.y.abs() < 0.03 && (hi.y - s.height).abs() < 0.6, "{lo} {hi}");
            assert!(hi.x.max(-lo.x) < f.reach + 0.05);
            assert!(f.rim.iter().all(|p| (p.y - s.rim).abs() < 0.001));
            for w in f.pools.windows(2) {
                assert!(w[1].level > w[0].level);
            }
            // every strand goes down and ends on a pool
            for t in &f.streams {
                let end = t.line[t.line.len() - 1].y;
                assert!(f.pools.iter().any(|p| (p.level - end).abs() < 0.02), "{end}");
            }
            assert_eq!(f, fountain(&s));
        }
    }
}
