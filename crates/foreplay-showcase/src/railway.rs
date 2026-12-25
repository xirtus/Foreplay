//! The railway round Trail Island (`foreplay-rail`): where the line runs, the stone viaduct that
//! carries it along the coast, the track, and two stations on the beaches.
//!
//! The line keeps to the seaward side of the coast road, so no road crosses it. Rails lie between
//! three and eleven metres above the sea and are level only at the platforms.

use crate::layout::{CELL, Layout, RX, RZ, coast_s};
use crate::mesh::{Content, Mesh, Paint, mat, wall_paint};
use crate::noise::{lerp, smoothstep};
use bevy_math::{Affine3A, Mat4, Quat, Vec2, Vec3};
use foreplay_rail::alignment::Alignment;
use foreplay_rail::ride::Stop;
use foreplay_rail::track::{Detail, TrackSpec, bays};
use foreplay_rail::train::{Stock, Train};
use foreplay_rail::{carriage, model, thin, works};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

/// Speed the curves lean for, m/s.
const SPEED: f32 = 17.0;
/// Out to sea from the shore line, metres.
const OUT: f32 = 34.0;
/// Rails above the ground they are laid on.
pub const ABOVE: f32 = 0.60;
/// Edge and back of a platform from the middle of the track, its height above the rails.
pub const EDGE: f32 = 1.60;
pub const BACK: f32 = 7.2;
pub const PLATFORM: f32 = 0.93;
/// Ramp at each end of a platform, metres.
const RAMP: f32 = 9.0;
/// Higher than this over the land the line stands on arches.
const ARCHES: f32 = 1.6;

/// A halt beside a beach. The platform is on the right of a train, towards the land.
#[derive(Clone, Debug)]
pub struct Station {
    pub name: &'static str,
    /// Platform from and to, metres along the line, without its ramps.
    pub from: f32,
    pub to: f32,
}

impl Station {
    #[must_use]
    pub fn middle(&self) -> f32 {
        (self.from + self.to) * 0.5
    }
}

#[derive(Clone, Debug)]
pub struct Railway {
    pub line: Alignment,
    pub track: TrackSpec,
    pub stations: Vec<Station>,
    /// Stretches on arches, metres along the line.
    pub arches: Vec<[f32; 2]>,
    pub train: Train,
}

/// The two beaches: angle round the island, how far inland the line runs there, rail height.
const HALTS: [(&str, f32, f32); 2] = [("SURF BEACH", 2.30, 35.0), ("EAST BEACH", 0.2215, 38.0)];

fn shore(a: f32) -> f32 {
    let d = Vec2::new(a.cos() * RX, a.sin() * RZ);
    let mut r = 1.6;
    while r > 0.5 && coast_s(d.x * r, d.y * r) < 0.0 {
        r -= 0.001;
    }
    r
}

/// A place in the frame of the line: `x` to the left, `y` from the rail tops, `s` along.
#[must_use]
pub fn place(line: &Alignment, x: f32, y: f32, s: f32) -> Vec3 {
    let p = line.point(s);
    let d = line.point(s + 0.5) - line.point(s - 0.5);
    p + Vec3::Y.cross(d).normalize_or(Vec3::X) * x + Vec3::Y * y
}

impl Railway {
    /// Finds the way round the island.
    #[must_use]
    pub fn survey(lay: &Layout) -> Self {
        const N: usize = 240;
        let angle = |i: usize| i as f32 / N as f32 * TAU;
        let ray = |a: f32| Vec2::new(a.cos() * RX, a.sin() * RZ);
        let mut r: Vec<f32> = (0..N).map(|i| shore(angle(i))).collect();
        // straight across the mouth of the harbour bay
        let (a0, a1) = (0.80 - 0.42, 0.80 + 0.40);
        let (r0, r1) = (shore(a0), shore(a1));
        for (i, r) in r.iter_mut().enumerate() {
            let t = (angle(i) - a0) / (a1 - a0);
            if (0.0..1.0).contains(&t) {
                *r = r.max(lerp(r0, r1, t) + 0.05 * (PI * t).sin());
            }
        }
        for (i, r) in r.iter_mut().enumerate() {
            let a = angle(i);
            let near = HALTS.iter().map(|h| { let d = (a - h.1 + PI).rem_euclid(TAU) - PI; (d.abs(), h.2) }).fold((9.0, 0.0), |m, d| if d.0 < m.0 { d } else { m });
            let inland = 1.0 - smoothstep(0.20, 0.56, near.0);
            *r += lerp(OUT, -near.1, inland) / ray(a).length();
        }
        for _ in 0..3 {
            // the sea stacks stay outside
            for (i, r) in r.iter_mut().enumerate() {
                let d = ray(angle(i));
                for s in &lay.sea_stacks {
                    let c = Vec2::new(s.0.x, s.0.z);
                    while c.distance(d * *r) < s.2 + 11.0 && *r > 0.9 {
                        *r -= 0.004;
                    }
                }
            }
            let old = r.clone();
            for (i, r) in r.iter_mut().enumerate() {
                *r = (0..13).map(|k| old[(i + N + k - 6) % N]).sum::<f32>() / 13.0;
            }
        }
        let at = |k: f32| { let i = k.floor().rem_euclid(N as f32) as usize; ray(k / N as f32 * TAU) * lerp(r[i], r[(i + 1) % N], k - k.floor()) };
        // straight through the stations
        let halts: Vec<(Vec2, Vec2)> = HALTS.iter().map(|h| { let k = h.1 / TAU * N as f32; (at(k), (at(k + 4.0) - at(k - 4.0)).normalize()) }).collect();
        let start = HALTS[0].1 / TAU * N as f32;
        let mut keys: Vec<(Vec2, bool)> = vec![];
        let mut k = 0.0;
        let mut done = [false; HALTS.len()];
        while k < N as f32 {
            let p = at(start + k);
            match halts.iter().position(|h| h.0.distance(p) < 138.0) {
                Some(i) if !done[i] => {
                    done[i] = true;
                    // the first starts in the middle of its platform
                    let marks: &[f32] = if i == 0 { &[0.0, 40.0, 80.0] } else { &[-80.0, -40.0, 0.0, 40.0, 80.0] };
                    keys.extend(marks.iter().map(|m| (halts[i].0 + halts[i].1 * m, true)));
                }
                Some(_) => {}
                None => keys.push((p, false)),
            }
            k += 4.0;
        }
        keys.extend([-80.0, -40.0].map(|m| (halts[0].0 + halts[0].1 * m, true)));
        // heights: level at the platforms, then up to the viaduct
        let flat = Alignment::around(&keys.iter().map(|p| Vec3::new(p.0.x, 0.0, p.0.y)).collect::<Vec<_>>(), SPEED);
        let long = flat.len();
        let nearest = |p: Vec2| (0..long as usize).map(|s| s as f32).min_by(|a, b| { let d = |s: f32| { let q = flat.point(s); Vec2::new(q.x, q.z).distance_squared(p) }; d(*a).total_cmp(&d(*b)) }).unwrap_or(0.0);
        let homes: Vec<(f32, f32)> = halts.iter().map(|h| (nearest(h.0), (-3..=3).map(|k| { let q = h.0 + h.1 * (k as f32 * 20.0); lay.h(q.x, q.y) }).sum::<f32>() / 7.0 + ABOVE + 0.25)).collect();
        let height = |s: f32| {
            // never flat: long gentle waves along the viaduct
            let high = 8.2 + 1.0 * (s / long * 5.0 * TAU).sin() + 0.45 * (s / long * 9.0 * TAU + 1.0).sin();
            high + homes.iter().map(|h| {
                let d = (s - h.0 + long * 0.5).rem_euclid(long) - long * 0.5;
                let t = ((d.abs() - 85.0) / 560.0).clamp(0.0, 1.0);
                (h.1 - high) * (1.0 - t * t * (3.0 - 2.0 * t))
            }).sum::<f32>()
        };
        let n = (long / 15.0).round() as usize;
        let line = Alignment::around(&(0..n).map(|i| { let s = long * i as f32 / n as f32; flat.point(s).with_y(height(s)) }).collect::<Vec<_>>(), SPEED);
        let track = TrackSpec::express();
        let train = Train::grand_express();
        let long = line.len();
        // where it stands clear of the land; the line starts at a platform, so nothing wraps
        let mut arches: Vec<[f32; 2]> = vec![];
        let mut open: Option<f32> = None;
        for i in 0..=(long / 4.0) as usize {
            let s = i as f32 * 4.0;
            let p = line.point(s);
            let clear = p.y - ABOVE - lay.h(p.x, p.z) > ARCHES && i < (long / 4.0) as usize;
            match (clear, open) {
                (true, None) => open = Some(s),
                (false, Some(a)) => {
                    match arches.last_mut() {
                        Some(l) if a - l[1] < 60.0 => l[1] = s,
                        _ => arches.push([a, s]),
                    }
                    open = None;
                }
                _ => {}
            }
        }
        arches.retain(|a| a[1] - a[0] > 20.0);
        let half = train.stock.iter().filter(|s| !matches!(s, Stock::Engine | Stock::Tender)).count() as f32 * (carriage::HALF + 0.6) - 4.0;
        let stations = HALTS.iter().zip(&homes).map(|(h, home)| { let m = if home.0 < half || home.0 > long - 1.0 { 0.0 } else { home.0 * long / flat.len() }; Station { name: h.0, from: m - half, to: m + half } }).collect();
        Self { line, track, stations, arches, train }
    }

    /// Where the engine stands so that the carriages are along the platforms.
    #[must_use]
    pub fn stops(&self) -> Vec<Stop> {
        let u: Vec<f32> = self.train.spacing().into_iter().zip(&self.train.stock).filter(|(_, s)| !matches!(s, Stock::Engine | Stock::Tender)).map(|(u, _)| u).collect();
        let mid = (u[0] + u[u.len() - 1]) * 0.5;
        self.stations.iter().map(|s| Stop { at: s.middle() + mid, dwell: 45.0, sides: [false, true] }).collect()
    }

    fn at_station(&self, s: f32, more: f32) -> bool {
        let l = self.line.len();
        self.stations.iter().any(|t| ((s - t.middle() + l * 0.5).rem_euclid(l) - l * 0.5).abs() < (t.to - t.from) * 0.5 + more)
    }

    /// Whether the line stands on arches at `s`.
    #[must_use]
    pub fn on_arches(&self, s: f32) -> bool {
        self.arches.iter().any(|a| (a[0]..a[1]).contains(&s))
    }

    /// Cuts and fills the land where the line lies on it.
    pub fn form(&self, lay: &mut Layout) {
        let mut near: HashMap<(i32, i32), (f32, f32, f32)> = HashMap::new();
        let reach = 18.0f32;
        for s in 0..self.line.len() as usize {
            let s = s as f32;
            let p = self.line.point(s);
            // arches begin where the land has already fallen away
            if self.arches.iter().any(|a| (a[0] + 8.0..a[1] - 8.0).contains(&s)) {
                continue;
            }
            let (i, j) = ((p.x / CELL).round() as i32, (p.z / CELL).round() as i32);
            let m = (reach / CELL).ceil() as i32;
            for (a, b) in (-m..=m).flat_map(|a| (-m..=m).map(move |b| (i + a, j + b))) {
                let q = Vec3::new(a as f32 * CELL, p.y, b as f32 * CELL);
                let d = q.distance(p);
                let e = near.entry((a, b)).or_insert((f32::MAX, 0.0, 0.0));
                if d < e.0 {
                    let left = place(&self.line, 1.0, 0.0, s) - p;
                    *e = (d, (q - p).dot(left), s);
                }
            }
        }
        let road: Vec<bool> = lay.masks.data.iter().map(|m| m[0] > 0.2).collect();
        let nx = lay.masks.nx;
        let (lo, _) = (lay.height.world(0, 0), ());
        let mut cells: Vec<_> = near.into_iter().collect();
        cells.sort_unstable_by_key(|c| c.0);
        for ((a, b), (d, x, s)) in cells {
            let (i, j) = (((a as f32 * CELL - lo.x) / CELL).round() as usize, ((b as f32 * CELL - lo.y) / CELL).round() as usize);
            let k = j * nx + i;
            if i >= nx || j >= lay.masks.nz || road[k] {
                continue;
            }
            // the land side is made up as far as the back of the platform
            let flat = if x < 0.0 && self.at_station(s, RAMP + 4.0) { BACK + 2.5 } else { 3.4 };
            let share = 1.0 - smoothstep(flat, flat + 7.0, d);
            let bed = self.line.point(s).y - ABOVE - 0.03;
            lay.height.data[k] = lerp(lay.height.data[k], bed, share);
            let own = 1.0 - smoothstep(flat, flat + 2.0, d);
            lay.clear.data[k] = lay.clear.data[k].max(own);
            lay.masks.data[k][2] = lay.masks.data[k][2].max(own * 0.8);
        }
    }

    /// The nearest place on the line within `reach` metres, and how far to its left `p` is.
    #[must_use]
    pub fn beside(&self, p: Vec2, reach: f32) -> Option<(f32, f32)> {
        let l = self.line.len();
        let far = |s: f32| { let q = self.line.point(s); Vec2::new(q.x, q.z).distance(p) };
        let s = (0..(l / 8.0) as usize).map(|i| i as f32 * 8.0).min_by(|a, b| far(*a).total_cmp(&far(*b)))?;
        let s = (-20..=20).map(|k| s + k as f32 * 0.25).min_by(|a, b| far(*a).total_cmp(&far(*b)))?;
        let left = place(&self.line, 1.0, 0.0, s) - self.line.point(s);
        let q = self.line.point(s);
        (far(s) < reach).then(|| (s, (p - Vec2::new(q.x, q.z)).dot(Vec2::new(left.x, left.z))))
    }
}

/// A piece of the crate's stonework in the island's materials, coordinates in metres.
fn stone(out: &mut Mesh, m: &foreplay_crumple::shape::Mesh, at: Affine3A, name: &str, s: f32, lay: &Layout) {
    let q = thin::thinned(m, 0.006);
    let normals = model::corner_normals(&q, 40.0);
    let o = Vec3::from(at.translation);
    let ground = lay.h(o.x, o.z).max(-0.5);
    let base = match name {
        "viaduct wall" | "viaduct vault" | "viaduct parapet" | "pier" => Paint::new(mat::STONE_BLOCK, [0.80, 0.72, 0.60]),
        "viaduct deck" => Paint::new(mat::CONCRETE, [0.30, 0.27, 0.24]),
        _ => Paint::new(mat::DRESSED_STONE, [0.74, 0.69, 0.60]),
    };
    let paint = if name == "viaduct deck" { base } else { wall_paint(base, ground, o.y + 0.5) };
    // vaults and undersides are in the shade of the arch
    let dark = if name == "viaduct vault" { 0.55 } else { 1.0 };
    for (t, n) in q.tris.iter().zip(&normals) {
        let i = [0, 1, 2].map(|c| {
            let p = q.points[t[c] as usize];
            let a = n[c].abs();
            // along the wall and up; across the vault the arch's own curve
            let uv = if a.x >= a.z && a.x > a.y { Vec2::new(p.z + s, p.y) } else if a.z > a.y { Vec2::new(p.x, p.y) } else { Vec2::new(p.x, p.z + s) };
            out.vertex(at.transform_point3(p), at.transform_vector3(n[c]), uv, &paint.ao(dark))
        });
        out.tri(i[0], i[1], i[2]);
    }
}

/// A closed section swept along the line; `sec` runs anticlockwise seen along the line, `(x, y)`.
fn along(m: &mut Mesh, line: &Alignment, sec: &[Vec2], from: f32, to: f32, step: f32, paint: &Paint, closed: bool) {
    let n = ((to - from) / step).ceil().max(1.0) as usize;
    let edges = if closed { sec.len() } else { sec.len() - 1 };
    for e in 0..edges {
        let (a, b) = (sec[e], sec[(e + 1) % sec.len()]);
        let (u0, out) = (sec[..=e].windows(2).map(|w| w[0].distance(w[1])).sum::<f32>(), Vec2::new(b.y - a.y, a.x - b.x).normalize_or(Vec2::Y));
        let mut last = None;
        for i in 0..=n {
            let s = from + (to - from) * i as f32 / n as f32;
            let (p, q) = (place(line, a.x, a.y, s), place(line, b.x, b.y, s));
            let normal = place(line, a.x + out.x, a.y + out.y, s) - p;
            let i = (m.vertex(p, normal, Vec2::new(s, u0), paint), m.vertex(q, normal, Vec2::new(s, u0 + a.distance(b)), paint));
            if let Some((j, k)) = last {
                let (pj, pk) = (Vec3::from(m.vertices[j as usize].pos), Vec3::from(m.vertices[k as usize].pos));
                if (pk - pj).cross(p - pj).dot(normal) > 0.0 { m.quad_idx(j, k, i.1, i.0) } else { m.quad_idx(i.0, i.1, k, j) }
            }
            last = Some(i);
        }
    }
}

/// Everything of the line that stands still.
#[must_use]
pub fn build(lay: &Layout) -> Content {
    let Some(r) = &lay.railway else { return Content::default() };
    let t = std::time::Instant::now();
    let mut c = Content::default();
    let ground = |x: f32, z: f32| lay.h(x, z);
    let line = &r.line;
    // arches in lengths of a few spans, on all cores
    let jobs: Vec<[f32; 2]> = r.arches.iter().flat_map(|a| {
        let n = ((a[1] - a[0]) / 46.0).round().max(1.0);
        (0..n as usize).map(move |i| [0.0, 1.0].map(|k| a[0] + (a[1] - a[0]) * (i as f32 + k) / n))
    }).collect();
    let parts: Vec<Mesh> = jobs.par_iter().map(|j| {
        let v = works::viaduct(line, &r.track, j[0], j[1], &ground);
        let mut m = Mesh::new();
        for p in &v.placed {
            let s = &v.shapes[p.shape as usize];
            stone(&mut m, &s.mesh, p.at, &s.name, j[0], lay);
        }
        m
    }).collect();
    for p in &parts {
        c.opaque.append(p, Mat4::IDENTITY);
    }
    let (stones, wood, steel) = (Paint::new(mat::CONCRETE, [0.36, 0.33, 0.30]), Paint::new(mat::WOOD_PLANK, [0.25, 0.19, 0.14]), Paint::new(mat::METAL, [0.55, 0.53, 0.50]));
    let l = line.len();
    // bed, sleepers and rails as they look from a little way off; the near ones are drawn by the game
    let bed: Vec<Vec2> = (0..=12).map(|i| { let x = r.track.half_width() * (1.0 - i as f32 / 6.0); Vec2::new(x, r.track.stone_top(x) - 0.03) }).collect();
    along(&mut c.opaque, line, &bed, 0.0, l, 3.0, &stones, false);
    let [wide, high, long] = r.track.sleeper;
    for (k, (_, at)) in bays(&r.track, line, 0.0, l, 1).into_iter().enumerate() {
        let tone = 0.8 + 0.4 * model::chance(k as u32, 5);
        let p = Paint { color: [wood.color[0] * tone, wood.color[1] * tone, wood.color[2] * tone, 1.0], ..wood };
        let first = c.opaque.vertices.len();
        c.opaque.cuboid(Mat4::from(at) * Mat4::from_translation(Vec3::new(0.0, r.track.sleeper_top() - high * 0.5 - 0.004, 0.0)), Vec3::new(wide, high, long) * 0.5, &p);
        // the grain runs across the track
        for v in &mut c.opaque.vertices[first..] {
            v.uv = [v.uv[1] * 0.6 + k as f32 * 0.37, v.uv[0]];
        }
    }
    for side in [-1.0f32, 1.0] {
        let x = side * r.track.rail_x();
        let sec = [(-0.067, -0.142), (0.067, -0.142), (0.067, -0.130), (0.010, -0.115), (0.010, -0.036), (0.033, -0.028), (0.033, -0.003), (-0.033, -0.003), (-0.033, -0.028), (-0.010, -0.036), (-0.010, -0.115), (-0.067, -0.130)].map(|(a, b)| Vec2::new(x + a, b));
        along(&mut c.opaque, line, &sec, 0.0, l, 3.0, &steel, true);
    }
    for s in &r.stations {
        halt(&mut c, lay, r, s);
    }
    crate::load_log::note(&format!("[railway] {:.0} m, {} viaducts, {} triangles in {:?}", l, r.arches.len(), c.opaque.triangle_count(), t.elapsed()));
    c
}

/// Platform, canopy, lamps, benches and names of a station.
fn halt(c: &mut Content, lay: &Layout, r: &Railway, st: &Station) {
    let line = &r.line;
    let m = &mut c.opaque;
    let gy = line.point(st.middle()).y - ABOVE - 0.5;
    let ashlar = wall_paint(Paint::new(mat::ASHLAR, [0.84, 0.78, 0.68]), gy + 0.5, gy + 3.0);
    let coping = wall_paint(Paint::new(mat::DRESSED_STONE, [0.66, 0.61, 0.53]), gy, gy + 9.0);
    let iron = Paint::new(mat::IRON, [0.055, 0.115, 0.085]);
    let cream = Paint::new(mat::WOOD_PAINT, [0.86, 0.80, 0.64]);
    let green = Paint::new(mat::WOOD_PAINT, [0.07, 0.20, 0.14]);
    let oak = Paint::new(mat::WOOD_PLANK, [0.46, 0.31, 0.18]);
    let up = PLATFORM;
    // body with ramped ends: walls, paving, rounded coping
    let (a, b) = (st.from - RAMP, st.to + RAMP);
    let top = |s: f32| up - ((st.from - s).max(s - st.to).max(0.0) / RAMP) * (up + ABOVE - 0.08);
    let n = 72;
    for i in 0..n {
        let (s0, s1) = (lerp(a, b, i as f32 / n as f32), lerp(a, b, (i + 1) as f32 / n as f32));
        let q = |x: f32, y: f32, s: f32| place(line, x, y, s);
        let low = -ABOVE - 0.5;
        // towards the track
        m.quad([q(-EDGE - 0.06, low, s0), q(-EDGE - 0.06, low, s1), q(-EDGE - 0.06, top(s1) - 0.02, s1), q(-EDGE - 0.06, top(s0) - 0.02, s0)], [Vec2::new(s0, low), Vec2::new(s1, low), Vec2::new(s1, up), Vec2::new(s0, up)], &ashlar);
        // towards the land
        m.quad([q(-BACK, low, s1), q(-BACK, low, s0), q(-BACK, top(s0) - 0.12, s0), q(-BACK, top(s1) - 0.12, s1)], [Vec2::new(s1, low), Vec2::new(s0, low), Vec2::new(s0, up), Vec2::new(s1, up)], &ashlar);
        // paving falls a little to the back, so that rain runs away from the train
        let paint = Paint::new(mat::FLAG_WASHED, [0.66, 0.60, 0.52]).aux(0.15);
        m.quad([q(-EDGE - 0.60, top(s0) + 0.004, s0), q(-EDGE - 0.60, top(s1) + 0.004, s1), q(-BACK + 0.25, top(s1) - 0.06, s1), q(-BACK + 0.25, top(s0) - 0.06, s0)], [Vec2::new(0.0, s0), Vec2::new(0.0, s1), Vec2::new(BACK, s1), Vec2::new(BACK, s0)], &paint);
        // bedding under the coping, seen in its joints
        for (x0, x1, dy) in [(-EDGE - 0.61, -EDGE - 0.03, 0.0f32), (-BACK - 0.02, -BACK + 0.26, -0.045)] {
            m.quad([q(x1, top(s0) + dy - 0.012, s0), q(x1, top(s1) + dy - 0.012, s1), q(x0, top(s1) + dy - 0.012, s1), q(x0, top(s0) + dy - 0.012, s0)], [Vec2::new(s0, 0.0), Vec2::new(s1, 0.0), Vec2::new(s1, 0.6), Vec2::new(s0, 0.6)], &ashlar);
        }
        // a coping stone for each length, with worn noses and open joints
        for (x0, x1, dy) in [(-EDGE - 0.61, -EDGE, 0.0f32), (-BACK - 0.05, -BACK + 0.26, -0.045)] {
            for k in 0..2 {
                let (g0, g1) = (lerp(s0, s1, k as f32 * 0.5) + 0.004, lerp(s0, s1, k as f32 * 0.5 + 0.5) - 0.004);
                let wear = 0.006 * model::chance(i as u32 * 2 + k as u32, 9);
                let y = |s: f32| top(s) + dy + 0.012 - wear;
                let sec = |s: f32| [(x0, -0.16), (x1 - 0.02, -0.16), (x1, -0.13), (x1, -0.045), (x1 - 0.012, -0.015), (x1 - 0.045, 0.0), (x0, 0.0)].map(|(x, v)| place(line, x, y(s) + v, s));
                let (p, r) = (sec(g0), sec(g1));
                for e in 0..7 {
                    let f = (e + 1) % 7;
                    let quad = [p[e], p[f], r[f], r[e]];
                    let mid = (p[0] + p[3]) * 0.5;
                    let normal = (quad[1] - quad[0]).cross(quad[2] - quad[0]);
                    let quad = if normal.dot((p[e] + p[f]) * 0.5 - mid) > 0.0 { quad } else { [p[e], r[e], r[f], p[f]] };
                    m.quad_metric(quad, &coping);
                }
            }
        }
    }
    // flight of steps down to the beach road in the middle of the back
    let steps = 9;
    let drop = (up + ABOVE) / steps as f32;
    let frame = line.at(st.middle() + 6.0);
    let frame = Mat4::from(model::facing(Vec3::from(frame.translation), Vec3::from(frame.matrix3.z_axis) * Vec3::new(1.0, 0.0, 1.0), Vec3::Y));
    let at = |x: f32, y: f32, z: f32| frame * Mat4::from_translation(Vec3::new(x, y, z));
    for k in 0..steps {
        let h = up - 0.06 - k as f32 * drop;
        m.cuboid(at(-BACK - 0.17 - k as f32 * 0.32, (h - ABOVE - 0.6) * 0.5, 0.0), Vec3::new(0.18, (h + ABOVE + 0.6) * 0.5, 2.0), &coping);
    }
    for z in [-2.18f32, 2.18] {
        for k in 0..6 {
            let h = up + 0.05 - k as f32 * 0.27;
            m.cuboid(at(-BACK - 0.30 - k as f32 * 0.55, (h - ABOVE - 0.6) * 0.5, z), Vec3::new(0.29, (h + ABOVE + 0.6) * 0.5, 0.18), &coping);
        }
    }
    // the canopy: iron columns with brackets, a boarded roof in two slopes, a cut valance
    let posts = 9;
    let (first, last) = (st.middle() - 26.0, st.middle() + 26.0);
    let (col, eave, ridge) = (-4.6f32, up + 3.35, up + 4.15);
    for k in 0..posts {
        let s = lerp(first + 2.0, last - 2.0, k as f32 / (posts - 1) as f32);
        let f = Mat4::from(model::facing(place(line, col, up, s), place(line, col, up, s + 1.0) - place(line, col, up, s), Vec3::Y));
        let put = |x: f32, y: f32, z: f32| f * Mat4::from_translation(Vec3::new(x, y, z));
        m.cuboid(put(0.0, 0.10, 0.0), Vec3::new(0.17, 0.12, 0.17), &coping);
        m.cylinder(put(0.0, 0.2, 0.0), 0.105, 0.085, 0.75, 14, false, &iron);
        for (y, w, h) in [(0.92, 0.125, 0.05), (0.99, 0.10, 0.03), (2.42, 0.10, 0.03), (2.47, 0.13, 0.06), (2.55, 0.105, 0.04)] {
            m.cylinder(put(0.0, y, 0.0), w, w * 0.96, h, 14, true, &iron);
        }
        m.cylinder(put(0.0, 1.0, 0.0), 0.070, 0.058, 2.5, 14, false, &iron);
        // brackets: a ring between two bends on four sides
        for turn in 0..4 {
            let g = f * Mat4::from_rotation_y(turn as f32 * PI * 0.5);
            let mut before: Option<Vec3> = None;
            for i in 0..=9 {
                let w = i as f32 / 9.0 * PI * 0.5;
                let p = Vec3::new(1.02 - 0.97 * w.cos(), 2.50 + 0.80 * w.sin(), 0.0);
                if let Some(b) = before {
                    let d = p - b;
                    m.cuboid(g * Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::X, d.normalize()), (p + b) * 0.5), Vec3::new(d.length() * 0.52, 0.022, 0.018), &iron);
                }
                before = Some(p);
            }
            for i in 0..12 {
                let w = i as f32 / 12.0 * TAU;
                m.cuboid(g * Mat4::from_translation(Vec3::new(0.235 + 0.135 * w.cos(), 3.06 + 0.135 * w.sin(), 0.0)) * Mat4::from_rotation_z(w), Vec3::new(0.011, 0.038, 0.012), &iron);
            }
            m.cuboid(g * Mat4::from_translation(Vec3::new(0.55, 3.31, 0.0)), Vec3::new(0.52, 0.03, 0.028), &iron);
        }
        // tie beam and rafters
        for (x0, y0, x1, y1) in [(-2.55, eave - up - 0.05, 2.75, eave - up - 0.05), (-2.6, eave - up, 0.0, ridge - up - 0.06), (2.8, eave - up, 0.0, ridge - up - 0.06)] {
            let (p, q) = (Vec3::new(x0, y0, 0.0), Vec3::new(x1, y1, 0.0));
            m.cuboid(f * Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::X, (q - p).normalize()), (p + q) * 0.5), Vec3::new(p.distance(q) * 0.5, 0.055, 0.045), &green);
        }
        // a lantern under every second bay
        if k % 2 == 0 {
            let g = put(1.45, 2.62, 0.0);
            m.cylinder(g * Mat4::from_translation(Vec3::new(0.0, 0.36, 0.0)), 0.012, 0.012, 0.36, 8, false, &iron);
            m.cylinder(g * Mat4::from_translation(Vec3::new(0.0, 0.28, 0.0)), 0.15, 0.03, 0.09, 12, true, &iron);
            m.cylinder(g * Mat4::from_translation(Vec3::new(0.0, 0.02, 0.0)), 0.07, 0.115, 0.26, 12, true, &Paint::new(mat::EMISSIVE, [2.6, 1.9, 1.05]));
            m.cylinder(g * Mat4::from_translation(Vec3::new(0.0, -0.02, 0.0)), 0.03, 0.075, 0.04, 12, true, &iron);
        }
    }
    let bays = 26;
    for k in 0..bays {
        let (s0, s1) = (lerp(first, last, k as f32 / bays as f32), lerp(first, last, (k + 1) as f32 / bays as f32));
        for (x, sign) in [(col + 2.85, 1.0f32), (col - 2.65, -1.0)] {
            // roof slope from the eave to the ridge, boards below and slate-grey zinc above
            let q = |x: f32, y: f32, s: f32| place(line, x, y, s);
            let e = [q(x, eave, s0), q(x, eave, s1), q(col, ridge, s1), q(col, ridge, s0)];
            let lift = Vec3::Y * 0.05;
            let zinc = Paint::new(mat::METAL, [0.42, 0.45, 0.47]);
            let (upper, lower) = (e.map(|p| p + lift), e);
            if sign > 0.0 {
                m.quad_metric([upper[0], upper[1], upper[2], upper[3]], &zinc);
                m.quad_metric([lower[1], lower[0], lower[3], lower[2]], &cream);
            } else {
                m.quad_metric([upper[1], upper[0], upper[3], upper[2]], &zinc);
                m.quad_metric([lower[0], lower[1], lower[2], lower[3]], &cream);
            }
            // standing seam
            let (p, r) = (e[0] + lift, e[3] + lift);
            m.cuboid(Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::X, (r - p).normalize()), (p + r) * 0.5), Vec3::new(p.distance(r) * 0.5, 0.022, 0.014), &zinc);
            // valance boards with pointed ends
            for i in 0..13 {
                let (g0, g1) = (lerp(s0, s1, i as f32 / 13.0) + 0.006, lerp(s0, s1, (i + 1) as f32 / 13.0) - 0.006);
                let (y0, y1) = (eave + 0.06, eave - 0.30);
                let gm = (g0 + g1) * 0.5;
                let t = 0.016 * sign;
                for (o, flip) in [(t, false), (-t, true)] {
                    let p = [q(x + o, y1, g0), q(x + o, y1 - 0.075, gm), q(x + o, y1, g1), q(x + o, y0, g1), q(x + o, y0, g0)];
                    let normal = (q(x + 1.0, 0.0, gm) - q(x, 0.0, gm)) * sign * if flip { -1.0 } else { 1.0 };
                    let i: Vec<u32> = p.iter().map(|p| m.vertex(*p, normal, Vec2::new(gm + p.y, p.y), if i % 2 == 0 { &cream } else { &green })).collect();
                    let round = (p[1] - p[0]).cross(p[2] - p[0]).dot(normal) > 0.0;
                    for k in 1..4 {
                        if round { m.tri(i[0], i[k], i[k + 1]) } else { m.tri(i[0], i[k + 1], i[k]) }
                    }
                }
            }
        }
    }
    // gutters, ridge, purlins
    for (x, y, w, h, p) in [(col + 2.87, eave + 0.07, 0.05, 0.045, &iron), (col - 2.67, eave + 0.07, 0.05, 0.045, &iron), (col, ridge + 0.05, 0.10, 0.05, &iron), (col + 1.4, (eave + ridge) * 0.5 - 0.06, 0.035, 0.05, &green), (col - 1.35, (eave + ridge) * 0.5 - 0.06, 0.035, 0.05, &green)] {
        let sec = [(-w, -h), (w, -h), (w, h), (-w, h)].map(|(a, b)| Vec2::new(x + a, y + b));
        along(m, line, &sec, first - 0.1, last + 0.1, 4.0, p, true);
    }
    // benches back to back between the columns, trunks and barrows
    for k in 0..4 {
        let s = lerp(first + 5.0, last - 5.0, k as f32 / 3.0) + 1.5;
        let f = Mat4::from(model::facing(place(line, col, up - 0.02, s), place(line, col, up, s + 1.0) - place(line, col, up, s), Vec3::Y));
        for side in [-1.0f32, 1.0] {
            for i in 0..4 {
                m.cuboid(f * Mat4::from_translation(Vec3::new(side * (0.16 + i as f32 * 0.105), 0.44 - 0.012 * (3 - i) as f32, 0.0)), Vec3::new(0.045, 0.016, 0.95), &oak);
            }
            for i in 0..4 {
                m.cuboid(f * Mat4::from_translation(Vec3::new(side * (0.10 - i as f32 * 0.018), 0.56 + i as f32 * 0.115, 0.0)) * Mat4::from_rotation_z(side * 0.16), Vec3::new(0.014, 0.047, 0.95), &oak);
            }
            for z in [-0.85f32, 0.0, 0.85] {
                m.cuboid(f * Mat4::from_translation(Vec3::new(side * 0.48, 0.22, z)), Vec3::new(0.018, 0.22, 0.022), &iron);
                m.cuboid(f * Mat4::from_translation(Vec3::new(side * 0.27, 0.41, z)), Vec3::new(0.23, 0.014, 0.022), &iron);
                m.cuboid(f * Mat4::from_translation(Vec3::new(side * 0.10, 0.5, z)) * Mat4::from_rotation_z(side * 0.12), Vec3::new(0.016, 0.46, 0.022), &iron);
            }
        }
    }
    let _ = lay;
}

/// Takes away what others have put where the trains run and where people wait.
pub fn clear(lay: &Layout, sets: &mut [crate::mesh::InstancedSet]) {
    let Some(r) = &lay.railway else { return };
    let mut near: HashMap<(i32, i32), Vec<f32>> = HashMap::new();
    let cell = |x: f32, z: f32| ((x / 12.0).floor() as i32, (z / 12.0).floor() as i32);
    for k in 0..(r.line.len() / 2.0) as usize {
        let s = k as f32 * 2.0;
        let p = r.line.point(s);
        near.entry(cell(p.x, p.z)).or_default().push(s);
    }
    for set in sets {
        let tall = set.mesh.bounds().1.y;
        set.instances.retain(|i| {
            let (a, b) = cell(i.pos.x, i.pos.z);
            let close = (-1..=1).flat_map(|k| (-1..=1).map(move |l| (a + k, b + l))).filter_map(|k| near.get(&k)).flatten().map(|s| (Vec2::new(r.line.point(*s).x - i.pos.x, r.line.point(*s).z - i.pos.z).length(), *s)).min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((_, s)) = close else { return true };
            let p = r.line.point(s);
            // what stays under the arches or in the water may stay
            if i.pos.y + tall * i.scale.y < p.y - ABOVE - 0.3 && r.on_arches(s) {
                return true;
            }
            let left = place(&r.line, 1.0, 0.0, s) - p;
            let x = (i.pos - p).with_y(0.0).dot(left);
            let land = if r.at_station(s, RAMP + 1.0) { BACK + 3.6 } else { 4.6 };
            !(-land..4.4).contains(&x)
        });
    }
}

/// Half the length and half the width of the canopy's columns zone, for colliders.
#[must_use]
pub fn columns(r: &Railway, st: &Station) -> Vec<Vec3> {
    (0..9).map(|k| place(&r.line, -4.6, PLATFORM, lerp(st.middle() - 24.0, st.middle() + 24.0, k as f32 / 8.0))).collect()
}

/// Height of the platform's top above the rails at `s`, on it or its ramps.
#[must_use]
pub fn platform(st: &Station, s: f32) -> f32 {
    PLATFORM - ((st.from - s).max(s - st.to).max(0.0) / RAMP) * (PLATFORM + ABOVE - 0.08)
}

pub const RAMPS: f32 = RAMP;

/// Plain bay of track, kept for the game to draw close by.
#[must_use]
pub fn near_bay(t: &TrackSpec, variant: u32) -> model::Model {
    foreplay_rail::track::bay(t, variant, Detail::Middle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_goes_round_clear_of_roads_and_rocks() {
        let lay = crate::launch::level_layout("trail-island");
        let r = lay.railway.as_ref().expect("a railway");
        let l = r.line.len();
        assert!((3000.0..4600.0).contains(&l), "{l}");
        assert_eq!(r.stations.len(), 2);
        let mut tight = f32::MAX;
        eprintln!("{l:.0} m, arches {:?}, stations {:?}, heights every 100 m {:?}", r.arches, r.stations, (0..(l / 100.0) as usize).map(|k| (r.line.point(k as f32 * 100.0).y * 10.0).round() / 10.0).collect::<Vec<_>>());
        for s in 0..l as usize {
            let s = s as f32;
            let (p, q) = (r.line.point(s), r.line.point(s + 10.0));
            assert!(((q.y - p.y) / 10.0).abs() < 0.03, "grade at {s}: {}", q.y - p.y);
            let (a, b, c) = (r.line.point(s - 12.0), p, r.line.point(s + 12.0));
            let turn = ((b - a).cross(c - b).y / 12.0f32.powi(3)).abs();
            tight = tight.min(1.0 / turn.max(1e-6));
            assert!(lay.masks(p.x, p.z).road < 0.2, "on a road at {s}");
            assert!(p.y > 2.4, "{} above the sea at {s}", p.y);
            for k in &lay.sea_stacks {
                assert!(Vec2::new(k.0.x - p.x, k.0.z - p.z).length() > k.2 + 3.0, "stack at {s}");
            }
            // either it stands on arches or it lies on the land
            if !r.on_arches(s) {
                let h = lay.h(p.x, p.z);
                assert!((p.y - ABOVE - h).abs() < 0.35, "{} over the land at {s}, arches {:?}", p.y - ABOVE - h, r.arches);
            }
        }
        assert!(tight > 75.0, "a curve of {tight} m");
        // level along the platforms
        for st in &r.stations {
            let y: Vec<f32> = (0..=10).map(|k| r.line.point(lerp(st.from, st.to, k as f32 / 10.0)).y).collect();
            assert!(y.iter().all(|h| (h - y[0]).abs() < 0.12), "{y:?}");
        }
    }
}
