// SPDX-License-Identifier: MPL-2.0
//! The rooms of the train: panelled walls, painted ceilings, and the dining, sleeping and saloon
//! cars with everything in them.

use crate::carriage::{FACE, FLOOR, HEAD, LOBBY, Pane, SILL, Shell, Window, wall};
use crate::furniture::*;
use crate::look::{Finish, Kind, finish, of};
use crate::model::*;
use crate::thin::thinned;
use bevy_math::{Affine3A, Quat, Vec2, Vec3};
use foreplay_crumple::shape::Mesh;
use matsynth::carve::{Band, Field, Ornament};
use std::f32::consts::{FRAC_PI_2, PI};

/// What a room is dressed in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decor {
    pub wood: Finish,
    /// Fields of the panels above and below the rail.
    pub upper: Finish,
    pub lower: Finish,
    pub drapes: Finish,
    pub carpet: Finish,
    /// Ground of the painted ceiling.
    pub sky: Finish,
    /// Whether the lower panels carry carving.
    pub carved: bool,
}

/// Undyed wool.
const WARP: Finish = finish(Kind::Cord, 0.56, 0.47, 0.33);
/// Pale walnut of the carvings.
const CARVED: Finish = finish(Kind::Wood, 0.600, 0.330, 0.130);

pub const DINING: Decor = Decor { wood: of::MAHOGANY, upper: of::MARQUETRY, lower: of::BURR, drapes: finish(Kind::Velvet, 0.480, 0.036, 0.036), carpet: finish(Kind::Persian(9), 0.170, 0.016, 0.014), sky: finish(Kind::Mural(0), 0.52, 0.62, 0.72), carved: true };
pub const SLEEPING: Decor = Decor { wood: of::MAHOGANY, upper: of::MARQUETRY, lower: of::BURR, drapes: finish(Kind::Velvet, 0.060, 0.230, 0.125), carpet: finish(Kind::Carpet, 0.034, 0.100, 0.060), sky: finish(Kind::Mural(2), 0.76, 0.69, 0.55), carved: true };
pub const SALOON: Decor = Decor { wood: of::ROSEWOOD, upper: finish(Kind::Damask, 0.095, 0.180, 0.340), lower: of::BURR, drapes: finish(Kind::Velvet, 0.120, 0.235, 0.520), carpet: finish(Kind::Persian(1), 0.036, 0.060, 0.160), sky: finish(Kind::Mural(1), 0.50, 0.62, 0.74), carved: true };
pub const SMOKING: Decor = Decor { wood: of::MAHOGANY, upper: CORDOVAN, lower: of::BURR, drapes: CRIMSON, carpet: finish(Kind::Persian(2), 0.190, 0.030, 0.018), sky: finish(Kind::Mural(0), 0.66, 0.57, 0.42), carved: true };

/// Top of the wall panelling, where the cove begins.
const TOP: f32 = 3.10;
/// Flat middle of the ceiling.
const DECK: f32 = 3.64;
const STEP: f32 = 0.80;

/// Height of the ceiling at `x`.
fn vault(x: f32) -> f32 {
    let x = x.abs();
    if x <= STEP { return DECK; }
    let t = ((x - STEP) / (FACE - STEP)).min(1.0);
    TOP + 0.40 * (1.0 - t.powf(2.2)).max(0.0).powf(1.0 / 2.2)
}

/// A sheet over the points `at(i, j)` of a grid, only where `stands` says something stands there,
/// true to `fine` metres.
fn relief(n: [usize; 2], fine: f64, at: impl Fn(usize, usize) -> Vec3, stands: impl Fn(usize, usize) -> bool) -> Mesh {
    let mut index = vec![u32::MAX; (n[0] + 1) * (n[1] + 1)];
    let mut m = Mesh::default();
    for i in 0..n[0] {
        for j in 0..n[1] {
            let c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
            if !c.iter().any(|&(i, j)| stands(i, j)) {
                continue;
            }
            let [a, b, c, d] = c.map(|(i, j)| {
                let k = &mut index[i * (n[1] + 1) + j];
                if *k == u32::MAX {
                    *k = m.points.len() as u32;
                    m.points.push(at(i, j));
                }
                *k
            });
            m.tris.extend([[a, b, c], [a, c, d]]);
        }
    }
    // carving is most of a car's corners: no more of them than the eye finds from a chair
    thinned(&m, fine)
}

/// Scrolling vines carved to fill `size`, standing up to `high` out of the plane z = 0, from the
/// lower left corner at the origin.
fn vines(size: Vec2, seed: u32, high: f32, fine: f64) -> Mesh {
    const STEP: f32 = 0.0055;
    let edge = vec![[0.0, 0.0], [size.x, 0.0], [size.x, size.y], [0.0, size.y]];
    let r = Field { edge, seed }.cut(Ornament::Vine, STEP * 0.6);
    let most = r.cuts.iter().map(|c| c.height).fold(1e-4, f32::max);
    let n = [(size.x / STEP).ceil() as usize, (size.y / STEP).ceil() as usize];
    let p = |i: usize, j: usize| [size.x * i as f32 / n[0] as f32, size.y * j as f32 / n[1] as f32];
    // carving is cut steep at its edge, then flattens out
    let h = |i, j| (r.height(p(i, j)) / most).max(0.0).powf(0.70);
    relief(n, fine, |i, j| { let q = p(i, j); v(q[0], q[1], high * h(i, j) - 0.0015) }, |i, j| h(i, j) > 0.09)
}

/// A field that rises from a sunk edge over a bevel to a flat middle.
fn raised(a: [f32; 2], b: [f32; 2], z: [f32; 2], bevel: f32) -> Mesh {
    let ring = |d: f32, z: f32| [v(a[0] + d, b[0] + d, z), v(a[1] - d, b[0] + d, z), v(a[1] - d, b[1] - d, z), v(a[0] + d, b[1] - d, z)];
    let mut m = Mesh { points: [ring(0.0, z[0]), ring(bevel, z[1] - 0.003), ring(bevel, z[1])].concat(), ..Mesh::default() };
    for k in 0..4u32 {
        let l = (k + 1) % 4;
        for r in [0, 4] {
            m.tris.extend([[r + k, r + l, r + l + 4], [r + k, r + l + 4, r + k + 4]]);
        }
    }
    m.tris.extend([[8, 9, 10], [8, 10, 11]]);
    m
}

/// A framed panel in the wall frame, `z` out of the wall: four bars, a moulding that laps over
/// them, a gilt bead, and deep inside it a raised field, padded where it is silk or leather.
fn panel(m: &mut Model, x: [f32; 2], y: [f32; 2], field: Finish, wood: Finish, bar: f32, carved: bool) {
    let (a, b) = ([x[0] + bar, x[1] - bar], [y[0] + bar, y[1] - bar]);
    let (w, h) = (a[1] - a[0], b[1] - b[0]);
    for (lo, hi) in [([x[0], y[0]], [a[0], y[1]]), ([a[1], y[0]], [x[1], y[1]]), ([a[0], y[0]], [a[1], b[0]]), ([a[0], b[1]], [a[1], y[1]])] {
        m.put("panel bar", boxed(v(lo[0], lo[1], 0.0), v(hi[0], hi[1], 0.030), 0.0045), wood);
    }
    let around = |d: f32, z: f32| -> Vec<Vec3> { rect(Vec2::new(a[0] + d, b[0] + d), Vec2::new(a[1] - d, b[1] - d), 0.004).iter().map(|q| v(q.x, q.y, z)).collect() };
    let run = |d: f32, z: f32, wide: f32, high: f32| Mesh::sweep(&around(d, z), &oval(Vec2::ZERO, wide, high, 10), true, true, |_| Vec3::Z, |_| 1.0);
    m.put("panel back", boxed(v(a[0] - 0.004, b[0] - 0.004, 0.001), v(a[1] + 0.004, b[1] + 0.004, 0.004), 0.0), wood);
    if w.min(h) < 0.09 {
        m.put("panel field", boxed(v(a[0] + 0.006, b[0] + 0.006, 0.003), v(a[1] - 0.006, b[1] - 0.006, 0.012), 0.002), field);
        m.put("panel bead", run(0.002, 0.018, 0.0048, 0.0048), of::GILT);
        return;
    }
    m.put("panel moulding", run(-0.002, 0.029, 0.0105, 0.0085), wood);
    m.put("panel bead", run(0.011, 0.020, 0.0048, 0.0048), of::GILT);
    if matches!(field.kind, Kind::Damask | Kind::GiltLeather) {
        // stretched over horsehair
        let g = Mesh::grid(16, 16, |s, t| {
            let ease = |q: f32| 0.5 - 0.5 * (PI * q).cos();
            let (s, t) = (ease(s), ease(t));
            let rim = |q: f32, l: f32| 1.0 - (1.0 - (q.min(1.0 - q) * l / 0.075).min(1.0)).powi(2);
            v(a[0] + 0.004 + (w - 0.008) * s, b[0] + 0.004 + (h - 0.008) * t, 0.004 + 0.021 * (rim(s, w) * rim(t, h)).max(0.0).sqrt())
        });
        let g = if g.normals().iter().map(|n| n.z).sum::<f32>() < 0.0 { g.flipped() } else { g };
        m.put("panel silk", g, field);
        // carved leaves in the corners hold it
        let l = (w.min(h) * 0.30).min(0.10);
        let leaf = corner_leaf(l);
        m.many("panel corner", leaf, of::GILT, [(a[0], b[0], 0.0), (a[1], b[0], 1.0), (a[1], b[1], 2.0), (a[0], b[1], 3.0)].map(|(x, y, q)| shift(x, y, 0.020) * Affine3A::from_rotation_z(q * FRAC_PI_2)));
        return;
    }
    let bevel = (w.min(h) * 0.10).min(0.030);
    m.put("panel field", raised([a[0] + 0.016, a[1] - 0.016], [b[0] + 0.016, b[1] - 0.016], [0.005, 0.024], bevel), if carved && field.kind == Kind::Burr { finish(Kind::Burr, 0.150, 0.056, 0.022) } else { field });
    if carved && field.kind == Kind::Burr {
        let inset = 0.016 + bevel + 0.006;
        let size = Vec2::new(w - 2.0 * inset, h - 2.0 * inset);
        if size.min_element() > 0.08 {
            m.put("panel carving", vines(size, 7 + (size.x * 100.0) as u32, 0.017, 0.0020).moved(v(a[0] + inset, b[0] + inset, 0.024)), CARVED);
        }
    }
}

/// An acanthus leaf between the two arms of a corner, `l` long along the diagonal, foot at the origin.
fn corner_leaf(l: f32) -> Mesh {
    let mut m = Mesh::default();
    for (turn, long, wide) in [(0.0f32, 1.0f32, 0.17f32), (0.50, 0.80, 0.13), (-0.50, 0.80, 0.13), (0.76, 0.95, 0.07), (-0.76, 0.95, 0.07)] {
        let (s, c) = (PI * 0.25 + turn).sin_cos();
        let to = v(c, s, 0.05);
        m.add(&turned_smooth(Vec3::ZERO, to, &[[0.0, 0.0], [l * long * 0.12, l * wide * 0.45], [l * long * 0.45, l * wide * 0.62], [l * long * 0.80, l * wide * 0.36], [l * long, 0.0]], 10, 10));
    }
    m
}

/// Horizontal mouldings of a stretch of wall.
fn rails(m: &mut Model, x: [f32; 2], d: &Decor, dado: bool) {
    m.put("skirting", boxed(v(x[0], FLOOR, 0.0), v(x[1], FLOOR + 0.13, 0.034), 0.006), d.wood);
    m.put("skirting bead", rod(v(x[0], FLOOR + 0.135, 0.026), v(x[1], FLOOR + 0.135, 0.026), 0.006), of::GILT);
    if dado {
        m.put("chair rail", boxed(v(x[0], 2.005, 0.0), v(x[1], 2.055, 0.046), 0.012), d.wood);
        m.put("chair rail bead", rod(v(x[0], 1.998, 0.028), v(x[1], 1.998, 0.028), 0.0045), of::GILT);
    }
}

fn frieze(m: &mut Model, x: [f32; 2], d: &Decor) {
    m.put("frieze", boxed(v(x[0], HEAD + 0.035, 0.0), v(x[1], TOP + 0.01, 0.018), 0.001), CORDOVAN);
    m.put("frieze rail", boxed(v(x[0], HEAD + 0.005, 0.0), v(x[1], HEAD + 0.040, 0.030), 0.006), d.wood);
    // cornice with a gilt ball row under it
    m.put("cornice", boxed(v(x[0], TOP - 0.018, 0.0), v(x[1], TOP + 0.022, 0.060), 0.014), d.wood);
    m.put("cornice bead", rod(v(x[0], TOP - 0.024, 0.030), v(x[1], TOP - 0.024, 0.030), 0.0055), of::GILT);
    let n = ((x[1] - x[0]) / 0.021) as usize;
    m.many("ball row", turned(v(0.0, -0.0062, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0018, 0.0045], [0.0062, 0.0062], [0.0106, 0.0045], [0.0124, 0.0]], 8), of::GILT, (0..n).map(|k| shift(x[0] + (k as f32 + 0.5) * (x[1] - x[0]) / n as f32, HEAD + 0.052, 0.020)));
}

/// Panelled wall `x` wide in its own frame, floor to cornice.
fn wainscot(m: &mut Model, x: [f32; 2], d: &Decor) {
    rails(m, x, d, true);
    frieze(m, x, d);
    let w = x[1] - x[0];
    let n = (w / 0.80).round().max(1.0) as u32;
    let l = w / n as f32;
    for k in 0..n {
        let c = [x[0] + l * k as f32, x[0] + l * (k + 1) as f32];
        let bar = (l * 0.12).clamp(0.018, 0.050);
        panel(m, c, [FLOOR + 0.13, 2.005], d.lower, d.wood, bar, d.carved);
        panel(m, c, [2.055, HEAD + 0.01], d.upper, d.wood, bar, d.carved);
    }
}

/// Inside of a side wall between two places along the car, with its windows and their drapes.
fn side(m: &mut Model, left: bool, z: [f32; 2], windows: &[Window], d: &Decor, drapes: bool) {
    let s = if left { 1.0f32 } else { -1.0 };
    m.within(wall(left, 0.0), |m| {
        // along the wall `x` runs with `z` on the left and against it on the right
        let (a, b) = if left { (z[0], z[1]) } else { (-z[1], -z[0]) };
        let mut w: Vec<(f32, f32, Pane)> = windows.iter().filter(|w| w.z > z[0] && w.z < z[1]).map(|w| (s * w.z, w.wide, w.pane)).collect();
        w.sort_by(|p, q| p.0.total_cmp(&q.0));
        let mut x = a;
        for (c, wide, pane) in &w {
            let (l, r) = (c - wide * 0.5, c + wide * 0.5);
            if l - x > 0.03 {
                wainscot(m, [x, l], d);
            }
            rails(m, [l, r], d, false);
            frieze(m, [l, r], d);
            panel(m, [l, r], [FLOOR + 0.13, SILL - 0.045], d.lower, d.wood, 0.050, d.carved);
            m.put("window shelf", boxed(v(l - 0.02, SILL - 0.045, -0.02), v(r + 0.02, SILL - 0.012, 0.055), 0.010), d.wood);
            // casing round the hole
            for (p, q) in [([l - 0.004, SILL - 0.012], [l + 0.040, HEAD + 0.006]), ([r - 0.040, SILL - 0.012], [r + 0.004, HEAD + 0.006]), ([l + 0.040, HEAD - 0.034], [r - 0.040, HEAD + 0.006])] {
                m.put("window casing", boxed(v(p[0], p[1], -0.004), v(q[0], q[1], 0.032), 0.006), d.wood);
            }
            if drapes && *pane != Pane::Etched {
                drape(m, shift(*c, HEAD + 0.010, 0.030), *wide, HEAD - SILL + 0.52, d.drapes);
            } else if *pane != Pane::Etched {
                // a short lace curtain on a brass rod
                m.put("curtain rod", rod(v(l + 0.03, HEAD - 0.05, 0.02), v(r - 0.03, HEAD - 0.05, 0.02), 0.005), of::BRASS);
                for e in [-1.0f32, 1.0] {
                    m.many("lace curtain", curtain(wide * 0.46, HEAD - SILL - 0.07, e, 0.70, 5.0), of::LACE, [shift(c + e * wide * 0.25, HEAD - 0.05, 0.014)]);
                }
            }
            x = r;
        }
        if b - x > 0.03 {
            wainscot(m, [x, b], d);
        }
    });
}

/// Wall across the car (or part of it) at `z`; a doorway where `door` says, with a glazed leaf.
fn across(m: &mut Model, z: f32, x: [f32; 2], faces: [Option<&Decor>; 2], door: Option<f32>) {
    let t = 0.022;
    let mut o = vec![Vec2::new(x[0], FLOOR - 0.01), Vec2::new(x[1], FLOOR - 0.01)];
    o.extend((0..=40).map(|i| { let q = x[1] + (x[0] - x[1]) * i as f32 / 40.0; Vec2::new(q, vault(q) + 0.03) }));
    let wide = 0.33;
    let holes: Vec<Vec<Vec2>> = door.iter().map(|c| rect(Vec2::new(c - wide, FLOOR), Vec2::new(c + wide, 3.02), 0.0)).collect();
    let wood = faces[0].or(faces[1]).map_or(of::MAHOGANY, |d| d.wood);
    m.put("partition", plate(&o, &holes, t, 0.0).moved(v(0.0, 0.0, z - t * 0.5)), wood);
    for (k, d) in faces.into_iter().enumerate() {
        let Some(d) = d else { continue };
        let s = if k == 0 { 1.0f32 } else { -1.0 };
        m.within(Affine3A::from_translation(v(0.0, 0.0, z + s * t * 0.5)) * Affine3A::from_rotation_y(if k == 0 { 0.0 } else { PI }), |m| {
            let (a, b) = if k == 0 { (x[0], x[1]) } else { (-x[1], -x[0]) };
            match door.map(|c| c * s) {
                Some(c) => {
                    if c - wide - 0.06 - a > 0.03 { wainscot(m, [a, c - wide - 0.06], d); }
                    if b - (c + wide + 0.06) > 0.03 { wainscot(m, [c + wide + 0.06, b], d); }
                    for e in [-1.0f32, 1.0] {
                        m.put("door casing", boxed(v(c + e * (wide + 0.03) - 0.032, FLOOR, 0.0), v(c + e * (wide + 0.03) + 0.032, 3.02, 0.044), 0.010), d.wood);
                    }
                    m.put("door head", boxed(v(c - wide - 0.075, 3.02, 0.0), v(c + wide + 0.075, 3.085, 0.055), 0.012), d.wood);
                    // a carved shell between two scrolls
                    let mut crest = turned_smooth(v(c, 3.108, 0.012), Vec3::Z, &[[0.0, 0.0], [0.0, 0.022], [0.012, 0.020], [0.020, 0.012], [0.024, 0.0]], 10, 20);
                    for k in -4i32..=4 {
                        let t = k as f32 * 0.35;
                        let long = 0.118 - 0.0045 * (k * k) as f32 * 0.8;
                        crest.add(&turned_smooth(v(c + 0.012 * t.sin(), 3.106 + 0.012 * t.cos(), 0.012), v(t.sin(), t.cos(), 0.10), &[[0.0, 0.0], [long * 0.25, 0.0055], [long * 0.6, 0.0115], [long * 0.86, 0.0125], [long * 0.97, 0.007], [long, 0.0]], 12, 12));
                    }
                    for side in [-1.0f32, 1.0] {
                        let curl: Vec<Vec3> = (0..=26).map(|i| { let f = i as f32 / 26.0; let (a, r) = (-1.2 + 7.4 * f, 0.034 * (1.0 - 0.78 * f)); v(c + side * (0.205 + r * a.sin()), 3.118 - r * a.cos(), 0.014) }).collect();
                        let arm: Vec<Vec3> = (0..=8).map(|i| { let f = i as f32 / 8.0; v(c + side * (0.022 + 0.150 * f), 3.098 - 0.006 * (f * std::f32::consts::PI).sin(), 0.014) }).chain(curl).collect();
                        crest.add(&pipe(&arm, 0.02, 0.0075));
                    }
                    m.put("door crest", crest, of::GILT);
                }
                None => wainscot(m, [a, b], d),
            }
            // tympanum over the cornice
            let mut o: Vec<Vec2> = vec![Vec2::new(a, TOP + 0.02), Vec2::new(b, TOP + 0.02)];
            o.extend((0..=40).map(|i| { let q = b + (a - b) * i as f32 / 40.0; Vec2::new(q, (vault(q) - 0.002).max(TOP + 0.021)) }));
            m.put("tympanum", plate(&o, &[], 0.008, 0.0), d.sky);
        });
    }
    if let Some(c) = door {
        let w = wide - 0.004;
        m.hang(Way::Room, [v(c - w, FLOOR, z - 0.016), v(c + w, 3.0, z + 0.016)], v(c - w, 0.0, z), 1.45, true, |m| m.within(shift(c, 0.0, z), |m| leaf(m, w, wood)));
    }
}

/// Glazed door `2 w` wide standing at the origin.
pub(crate) fn leaf(m: &mut Model, w: f32, wood: Finish) {
    let (y0, y1) = (FLOOR + 0.008, 3.012);
    let holes = [rect(Vec2::new(-w + 0.095, 2.08), Vec2::new(w - 0.095, y1 - 0.095), 0.03), rect(Vec2::new(-w + 0.095, y0 + 0.13), Vec2::new(w - 0.095, 1.96), 0.01)];
    m.put("room door", plate(&rect(Vec2::new(-w, y0), Vec2::new(w, y1), 0.002), &holes, 0.032, 0.003).moved(v(0.0, 0.0, -0.016)), wood);
    m.put("door light", boxed(v(-w + 0.085, 2.07, -0.003), v(w - 0.085, y1 - 0.085, 0.003), 0.0), of::ETCHED);
    m.put("door panel", boxed(v(-w + 0.085, y0 + 0.12, -0.003), v(w - 0.085, 1.97, 0.003), 0.0), of::BURR);
    let (a, b) = ([-w + 0.095, w - 0.095], [y0 + 0.13, 1.96]);
    let size = Vec2::new(a[1] - a[0] - 0.062, b[1] - b[0] - 0.062);
    let sides = [Affine3A::IDENTITY, Affine3A::from_rotation_y(PI)];
    m.many("door field", raised([a[0] + 0.010, a[1] - 0.010], [b[0] + 0.010, b[1] - 0.010], [0.003, 0.012], 0.018), of::BURR, sides);
    m.many("door carving", vines(size, 23, 0.015, 0.0010).moved(v(a[0] + 0.031, b[0] + 0.031, 0.012)), of::GILT, sides);
    for s in [-1.0f32, 1.0] {
        for h in &holes {
            let ring: Vec<Vec3> = h.iter().map(|q| v(q.x, q.y, s * 0.0125)).collect();
            let lap: Vec<Vec3> = h.iter().map(|q| v(q.x + 0.006 * q.x.signum(), q.y, s * 0.0165)).collect();
            m.put("door moulding", Mesh::sweep(&lap, &oval(Vec2::ZERO, 0.010, 0.007, 10), true, true, |_| Vec3::Z, |_| 1.0), wood);
            m.put("door bead", Mesh::sweep(&ring, &oval(Vec2::ZERO, 0.005, 0.005, 8), true, true, |_| Vec3::Z, |_| 1.0), of::GILT);
        }
        m.put("door plate", boxed(v(w - 0.070, 1.98, s * 0.018 - 0.002), v(w - 0.030, 2.14, s * 0.018 + 0.002), 0.0015), of::BRASS);
        m.put("door handle", turned(v(w - 0.050, 2.07, s * 0.018), Vec3::Z * s, &[[0.0, 0.0], [0.0, 0.012], [0.02, 0.009], [0.032, 0.020], [0.048, 0.024], [0.060, 0.015], [0.062, 0.0]], 24), of::BRASS);
    }
}

/// Height of a carved moulding on a grid: `n` steps along `long` and across `wide`, up to 1.
fn moulding(what: Band, wide: f32, long: f32) -> ([usize; 2], impl Fn(usize, usize) -> f32) {
    let step = if what == Band::Vine { 0.0048 } else { 0.0065 };
    let n = [(long / step).ceil() as usize, (wide / step).ceil() as usize];
    let pitch = long / (long / what.pitch(wide)).round().max(1.0);
    let h = move |i: usize, j: usize| what.height((j as f32 / n[1] as f32 - 0.5) * wide, i as f32 / n[0] as f32 * long, wide * 0.98, pitch);
    let most = (0..=n[0].min(200)).flat_map(|i| (0..=n[1]).map(move |j| (i, j))).map(|(i, j)| h(i, j)).fold(1e-4, f32::max);
    (n, move |i, j| (h(i, j) / most).max(0.0))
}

/// A carved moulding that hangs from the plane y = 0, `long` along z.
fn strip(what: Band, wide: f32, long: f32, high: f32) -> Mesh {
    let (n, h) = moulding(what, wide, long);
    relief(n, 0.0030, |i, j| v((j as f32 / n[1] as f32 - 0.5) * wide, 0.001 - high * h(i, j), (i as f32 / n[0] as f32 - 0.5) * long), |i, j| h(i, j) > 0.03).flipped()
}

/// The same on the left cove, its middle `up` metres from the foot along the bend.
fn along_cove(what: Band, up: f32, wide: f32, half: f32, high: f32) -> Mesh {
    let line: Vec<Vec2> = (0..=240).map(|i| { let x = STEP + (FACE - STEP) * (1.0 - (i as f32 / 240.0).powi(3)); Vec2::new(x, vault(x)) }).collect();
    let run: Vec<f32> = line.windows(2).scan(0.0, |s, w| { *s += w[0].distance(w[1]); Some(*s) }).collect();
    let up = up.min(run[239] - wide * 0.5 - 0.022);
    let at = |s: f32| {
        let k = run.partition_point(|r| *r < s).min(239);
        let from = if k == 0 { 0.0 } else { run[k - 1] };
        let way = (line[k + 1] - line[k]).normalize_or(Vec2::Y);
        (line[k] + way * (s - from), Vec2::new(-way.y, way.x))
    };
    let (n, h) = moulding(what, wide, 2.0 * half);
    let m = relief(n, if what == Band::Vine { 0.0009 } else { 0.0030 }, |i, j| {
        // `way` climbs inwards, so its left is out of the room
        let (q, out) = at(up + (j as f32 / n[1] as f32 - 0.5) * wide);
        let q = q + out * (high * h(i, j) - 0.001);
        v(q.x, q.y, (i as f32 / n[0] as f32 * 2.0 - 1.0) * half)
    }, |i, j| h(i, j) > 0.03);
    // it looks into the room: down and inwards
    if m.normals().iter().map(|n| -n.x - n.y).sum::<f32>() < 0.0 { m.flipped() } else { m }
}

/// Floor, carpet and painted ceiling between two places; `lamps` are where chandeliers hang.
fn shell(m: &mut Model, z: [f32; 2], d: &Decor, carpets: &[([f32; 2], [f32; 2])], lamps: &[(f32, f32)]) {
    let n = 18;
    for k in 0..n {
        let x = -FACE - 0.02 + (2.0 * FACE + 0.04) / n as f32 * k as f32;
        m.put("floor board", boxed(v(x + 0.0006, FLOOR - 0.028, z[0]), v(x + 0.1515, FLOOR, z[1]), 0.0015), of::BOARDS);
    }
    for (x, z) in carpets {
        m.put("carpet", boxed(v(x[0], FLOOR, z[0]), v(x[1], FLOOR + 0.013, z[1]), 0.0055), d.carpet);
        // the warps, knotted off at both ends
        let n = ((x[1] - x[0]) / 0.0105) as usize;
        m.many("carpet fringe", rod(Vec3::ZERO, v(0.0, 0.0, 0.046), 0.0024), WARP, (0..n * 2).map(|k| {
            let q = x[0] + (x[1] - x[0]) * ((k / 2) as f32 + 0.5) / n as f32;
            let (at, turn) = if k % 2 == 0 { (z[1] - 0.004, 0.0) } else { (z[0] + 0.004, PI) };
            stand(v(q, FLOOR + 0.0035, at), turn + 0.5 * (chance(k as u32, 9) - 0.5))
        }));
    }
    // ribs, painted coves and deck panels by bays
    let l = z[1] - z[0];
    let bays = (l / 1.75).round().max(1.0) as usize;
    let p = l / bays as f32;
    let line = |x0: f32, x1: f32, off: f32, zc: f32| -> Vec<Vec3> { (0..=14).map(|i| { let x = x0 + (x1 - x0) * (1.0 - (1.0 - i as f32 / 14.0).powi(2)); v(x, vault(x) - off, zc) }).collect() };
    for k in 0..=bays {
        let zc = (z[0] + p * k as f32).clamp(z[0] + 0.022, z[1] - 0.022);
        for s in [-1.0f32, 1.0] {
            let l: Vec<Vec3> = line(STEP, FACE, 0.012, zc).into_iter().map(|q| v(s * q.x, q.y, q.z)).collect();
            m.put("ceiling rib", Mesh::sweep(&l, &rect(Vec2::new(-0.034, -0.020), Vec2::new(0.034, 0.020), 0.006), true, false, |i| { let a = l[i.saturating_sub(1)]; let b = l[(i + 1).min(l.len() - 1)]; (b - a).cross(Vec3::Z) * s }, |_| 1.0), d.wood);
        }
        m.put("ceiling rib", boxed(v(-STEP, DECK - 0.034, zc - 0.034), v(STEP, DECK, zc + 0.034), 0.006), d.wood);
    }
    // every bay alike; the right side is the left one turned round
    let half = p * 0.5 - 0.03;
    let mid = |k: usize| z[0] + p * (k as f32 + 0.5);
    let both: Vec<Affine3A> = (0..bays).flat_map(|k| [stand(v(0.0, 0.0, mid(k)), 0.0), stand(v(0.0, 0.0, mid(k)), PI)]).collect();
    let g = Mesh::grid(20, 2, |i, j| { let x = STEP + (FACE + 0.03 - STEP) * (1.0 - (1.0 - i).powi(2)); v(x, vault(x) + 0.004, -half + 2.0 * half * j) });
    let g = if g.normals().iter().map(|n| n.y).sum::<f32>() > 0.0 { g.flipped() } else { g };
    m.many("cove", g, d.sky, both.iter().copied());
    m.many("ceiling panel", boxed(v(-STEP + 0.01, DECK - 0.012, -half), v(STEP - 0.01, DECK + 0.004, half), 0.0), d.sky, (0..bays).map(|k| shift(0.0, 0.0, mid(k))));
    if d.carved {
        // carved and gilded: a vine along the foot of the cove, roses at its head and round the deck
        m.many("cove vine", along_cove(Band::Vine, 0.075, 0.120, half, 0.020), of::GILT, both.iter().copied());
        m.many("cove roses", along_cove(Band::Roses, 0.655, 0.060, half, 0.014), of::GILT, both.iter().copied());
        let ends = |k: usize| [(0.0, STEP - 0.05), (PI, STEP - 0.05)].map(|(r, x)| stand(v(0.0, DECK - 0.011, mid(k)), r) * shift(x, 0.0, 0.0));
        m.many("deck roses", strip(Band::Roses, 0.052, 2.0 * half, 0.013), of::GILT, (0..bays).flat_map(ends));
        let across = |k: usize| [FRAC_PI_2, -FRAC_PI_2].map(|r| stand(v(0.0, DECK - 0.011, mid(k)), r) * shift(half - 0.032, 0.0, 0.0));
        m.many("deck roses", strip(Band::Roses, 0.052, 2.0 * STEP - 0.15, 0.013), of::GILT, (0..bays).flat_map(across));
    }
    for s in [-1.0f32, 1.0] {
        // the step between cove and deck
        m.put("ceiling step", boxed(v(s * STEP - 0.022, vault(STEP + 0.001) - 0.03, z[0]), v(s * STEP + 0.022, DECK + 0.004, z[1]), 0.008), d.wood);
        for y in [vault(STEP + 0.001) - 0.028, DECK - 0.030] {
            m.put("ceiling bead", rod(v(s * (STEP - 0.024), y, z[0]), v(s * (STEP - 0.024), y, z[1]), 0.0055), of::GILT);
        }
    }
    for (x, z) in lamps {
        chandelier(m, shift(*x, DECK - 0.012, *z), 0.36);
    }
}

fn mirrored(w: &[Window]) -> Vec<Window> {
    w.to_vec()
}

/// A vestibule at each end: plain boards and one lamp.
fn lobbies(m: &mut Model, d: &Decor) {
    for s in [-1.0f32, 1.0] {
        let z = if s > 0.0 { [LOBBY + 0.01, 9.64] } else { [-9.64, -LOBBY - 0.01] };
        m.put("lobby floor", boxed(v(-1.38, FLOOR - 0.028, z[0]), v(1.38, FLOOR, z[1]), 0.002), of::BOARDS);
        m.put("lobby ceiling", boxed(v(-1.38, 3.24, z[0]), v(1.38, 3.27, z[1]), 0.002), d.wood);
        m.within(stand(v(0.0, 3.24, (z[0] + z[1]) * 0.5), 0.0), |m| chandelier(m, shift(0.0, 0.0, 0.0), 0.20));
    }
}

/// The dining car: seven bays, tables for four on one side and for two on the other, 42 places;
/// kitchen behind.
#[must_use]
pub fn dining() -> Model {
    let bays: Vec<f32> = (0..7).map(|k| 1.62 + (k as f32 - 3.0) * 1.75).collect();
    let mut w: Vec<Window> = bays.iter().map(|z| Window { z: *z, wide: 1.24, pane: Pane::Clear }).collect();
    let (front, back) = (7.76, -4.52);
    let mut l = mirrored(&w);
    l.extend([Window { z: -6.0, wide: 0.70, pane: Pane::Vented }, Window { z: -7.4, wide: 0.70, pane: Pane::Vented }]);
    w.extend([Window { z: -5.6, wide: 0.90, pane: Pane::Clear }, Window { z: -7.2, wide: 0.90, pane: Pane::Clear }]);
    let car = Shell { left: l.clone(), right: w.clone(), board: "DAMASK · GRAND EXPRESS OF EUROPE · PARIS · BERLIN · ST PETERSBURG", title: "DINING CAR", number: "2" };
    let mut m = car.build();
    let d = &DINING;
    let m_ = &mut m;
    shell(m_, [back, front], d, &[([-1.30, 1.30], [back + 0.06, front - 0.06])], &[(-0.18, bays[0]), (-0.18, bays[2]), (-0.18, bays[4]), (-0.18, bays[6])]);
    side(m_, true, [back, front], &l, d, true);
    side(m_, false, [back, front], &w, d, true);
    across(m_, front, [-FACE - 0.03, FACE + 0.03], [Some(&SMOKING), Some(d)], Some(-0.18));
    across(m_, back, [-FACE - 0.03, FACE + 0.03], [Some(d), None], Some(-0.18));
    // tables, chairs, lamps between the windows
    let chair = dining_chair();
    let mut seats = vec![];
    let (four, two) = (0.95f32, 0.60f32);
    for (k, z) in bays.iter().enumerate() {
        m_.append(&set_table(four, 0.80, 4, k as u32 + 1), "", stand(v(FACE - four * 0.5, FLOOR + 0.009, *z), PI));
        m_.append(&set_table(two, 0.72, 2, k as u32 + 31), "", shift(-FACE + two * 0.5, FLOOR + 0.009, *z));
        for (x, s) in [(FACE - 0.24, 1.0f32), (FACE - 0.71, 1.0), (FACE - 0.24, -1.0), (FACE - 0.71, -1.0), (-FACE + 0.31, 1.0), (-FACE + 0.31, -1.0)] {
            let q = seats.len() as u32;
            let (jx, jz, jr) = (0.02 * (chance(q, 1) - 0.5), 0.035 * (chance(q, 2) - 0.5), 0.09 * (chance(q, 3) - 0.5));
            seats.push(stand(v(x + jx, FLOOR + 0.009, z + s * (0.545 + jz)), if s > 0.0 { PI } else { 0.0 } + jr));
        }
        if k > 0 {
            for left in [true, false] {
                let at = wall(left, (z + bays[k - 1]) * 0.5);
                sconce(m_, at * shift(0.0, 2.72, 0.028));
            }
        }
    }
    m_.copies(&chair, seats);
    kitchen(m_, back, &l, &w);
    // the little room ahead: a sideboard with fruit and bottles
    shell(m_, [front, LOBBY], &SMOKING, &[], &[]);
    side(m_, true, [front, LOBBY], &[], &SMOKING, false);
    side(m_, false, [front, LOBBY], &[], &SMOKING, false);
    lobbies(m_, d);
    across(m_, LOBBY, [-FACE - 0.03, FACE + 0.03], [None, Some(&SMOKING)], Some(-0.18));
    m
}

/// Range, copper, sink and dresser.
fn kitchen(m: &mut Model, end: f32, l: &[Window], r: &[Window]) {
    let plain = Decor { wood: of::OAK, upper: of::OAK, lower: of::OAK, drapes: CRIMSON, carpet: DINING.carpet, sky: finish(Kind::Enamel, 0.60, 0.58, 0.50), carved: false };
    let back = -LOBBY;
    shell(m, [back, end], &plain, &[], &[(-0.3, -6.5)]);
    side(m, true, [back, end], l, &plain, false);
    side(m, false, [back, end], r, &plain, false);
    across(m, back, [-FACE - 0.03, FACE + 0.03], [Some(&plain), None], Some(-0.90));
    // cast-iron range on the left wall
    let f = FLOOR;
    m.put("range", boxed(v(0.72, f, -6.9), v(1.34, f + 0.80, -5.3), 0.012), of::IRON);
    m.put("range top", boxed(v(0.70, f + 0.80, -6.92), v(1.34, f + 0.83, -5.28), 0.006), of::STEEL);
    for (k, z) in [-6.6f32, -6.1, -5.6].into_iter().enumerate() {
        m.put("range door", boxed(v(0.700, f + 0.20, z - 0.20), v(0.722, f + 0.62, z + 0.20), 0.008), of::IRON);
        m.put("range handle", rod(v(0.685, f + 0.54, z - 0.10), v(0.685, f + 0.54, z + 0.10), 0.008), of::BRASS);
        if k == 1 {
            m.put("range fire", boxed(v(0.698, f + 0.66, z - 0.16), v(0.702, f + 0.74, z + 0.16), 0.0), finish(Kind::Glow, 14.0, 4.6, 1.0));
        }
        let q = v(0.98, f + 0.83, z + 0.06);
        let r = 0.15 - 0.02 * k as f32;
        m.put("copper pot", turned(q, Vec3::Y, &[[0.0, 0.0], [0.0, r], [0.20, r], [0.205, r + 0.006], [0.212, r + 0.004], [0.225, r * 0.5], [0.232, 0.018], [0.25, 0.022], [0.262, 0.0]], 40), of::COPPER);
    }
    m.put("range rail", rod(v(0.67, f + 0.78, -6.9), v(0.67, f + 0.78, -5.3), 0.011), of::BRASS);
    m.put("range flue", rod(v(1.18, f + 0.82, -6.78), v(1.18, 3.3, -6.78), 0.075), of::IRON);
    // copper pans in a row over the dresser on the right
    m.put("pan rail", rod(v(-1.30, 2.02 + 0.9, -8.2), v(-1.30, 2.92, -4.8), 0.010), of::BRASS);
    m.put("dresser", boxed(v(-1.35, f, -8.4), v(-0.92 - 0.2, f + 0.86, -5.2), 0.008), of::OAK);
    m.put("dresser top", boxed(v(-1.36, f + 0.86, -8.42), v(-1.10, f + 0.89, -5.18), 0.004), of::MARBLE);
    for k in 0..5 {
        let r = 0.16 - 0.016 * k as f32;
        let c = v(-1.27, 2.74 - r, -7.0 + 0.24 * k as f32);
        m.put("copper pan", turned(c, Vec3::X, &[[0.0, 0.0], [0.0, r], [0.07, r * 1.03], [0.072, r * 1.0], [0.006, r * 0.96], [0.006, 0.0]], 36).with(&rod(c + v(0.02, r, 0.0), v(-1.25, 2.92, c.z), 0.007)), of::COPPER);
    }
}

/// The sleeping car: a corridor on the right, six rooms for two with a washroom between each
/// pair, a room for four, the attendant's corner.
#[must_use]
pub fn sleeping(number: &'static str) -> Model {
    let d = &SLEEPING;
    let lane = -0.62f32;
    // rooms from the front: (length, sort)
    let plan = [(1.80f32, 'r'), (0.76, 'w'), (1.80, 'n'), (1.80, 'r'), (0.76, 'w'), (1.80, 'n'), (1.80, 'r'), (0.76, 'w'), (1.80, 'n'), (2.30, 'f'), (0.80, 'w'), (0.92, 'a')];
    let total: f32 = plan.iter().map(|p| p.0).sum();
    let k = 2.0 * LOBBY / total;
    let mut z = LOBBY;
    let mut rooms = vec![];
    let mut left = vec![];
    for (l, sort) in plan {
        let l = l * k;
        let c = z - l * 0.5;
        rooms.push((z - l, z, sort));
        left.push(match sort { 'w' => Window { z: c, wide: 0.46, pane: Pane::Etched }, 'a' => Window { z: c, wide: 0.56, pane: Pane::Vented }, 'f' => Window { z: c, wide: 1.24, pane: Pane::Clear }, _ => Window { z: c, wide: 1.06, pane: Pane::Clear } });
        z -= l;
    }
    let right: Vec<Window> = (0..9).map(|k| Window { z: -7.4 + 1.85 * k as f32, wide: if k % 2 == 0 { 1.10 } else { 0.62 }, pane: if k % 2 == 0 { Pane::Clear } else { Pane::Vented } }).collect();
    let car = Shell { left: left.clone(), right: right.clone(), board: "DAMASK · GRAND EXPRESS OF EUROPE · PARIS · BERLIN · ST PETERSBURG", title: "SLEEPING CAR", number };
    let mut m = car.build();
    let m_ = &mut m;
    let whole = [-LOBBY, LOBBY];
    let lamps: Vec<(f32, f32)> = rooms.iter().filter(|r| r.2 != 'w' && r.2 != 'a').map(|r| (0.36, (r.0 + r.1) * 0.5)).collect();
    let mut carpets = vec![([-1.24, lane - 0.10], [-LOBBY + 0.05, LOBBY - 0.05])];
    carpets.extend(rooms.iter().filter(|r| r.2 != 'w').map(|r| ([lane + 0.06, 1.30], [r.0 + 0.05, r.1 - 0.05])));
    shell(m_, whole, d, &carpets, &lamps);
    side(m_, false, whole, &right, d, false);
    // the corridor's inner wall, with a door to every room
    let lane_wall = |out: f32| Affine3A::from_rotation_translation(Quat::from_rotation_y(-out * FRAC_PI_2), v(lane - out * 0.011, 0.0, 0.0));
    m_.put("corridor wall", boxed(v(lane - 0.011, TOP, -LOBBY), v(lane + 0.011, DECK, LOBBY), 0.0), d.wood);
    for (z0, z1, sort) in &rooms {
        side(m_, true, [z0 + 0.011, z1 - 0.011], &left, d, *sort != 'w');
        // between the two sofas, or beside the one
        let c = if matches!(sort, 'w' | 'a' | 'f') { (z0 + z1) * 0.5 } else { z1 - 0.52 };
        let wide = 0.30;
        for out in [1.0f32, -1.0] {
            // out = 1 faces the corridor, -1 the room
            m_.within(lane_wall(out), |m| {
                let (a, b, c) = if out > 0.0 { (*z0, *z1, c) } else { (-z1, -z0, -c) };
                let (l, r) = (c - wide - 0.05, c + wide + 0.05);
                if l - a > 0.03 { wainscot(m, [a, l], d); }
                if b - r > 0.03 { wainscot(m, [r, b], d); }
                for e in [-1.0f32, 1.0] {
                    m.put("door casing", boxed(v(c + e * (wide + 0.025) - 0.027, FLOOR, 0.0), v(c + e * (wide + 0.025) + 0.027, 3.02, 0.040), 0.009), d.wood);
                }
                m.put("door head", boxed(v(l - 0.01, 3.02, 0.0), v(r + 0.01, TOP + 0.02, 0.050), 0.010), d.wood);
                m.put("wall fill", boxed(v(a, FLOOR, -0.011), v(l + 0.05, TOP, 0.0), 0.0), d.wood);
                m.put("wall fill", boxed(v(r - 0.05, FLOOR, -0.011), v(b, TOP, 0.0), 0.0), d.wood);
            });
        }
        // hinged on the side of the glass, it opens into the room
        let w = wide - 0.004;
        let shut = Affine3A::from_rotation_translation(Quat::from_rotation_y(FRAC_PI_2), v(lane, 0.0, c));
        m_.hang(Way::Room, [v(lane - 0.016, FLOOR, c - w), v(lane + 0.016, 3.0, c + w)], v(lane, 0.0, c + w), -1.45, false, |m| m.within(shut, |m| leaf(m, w, d.wood)));
    }
    for w in rooms.windows(2) {
        across(m_, w[0].0, [lane + 0.011, FACE + 0.03], [Some(d), Some(d)], None);
    }
    for (n, (z0, z1, sort)) in rooms.iter().enumerate() {
        match sort {
            'w' => washroom(m_, *z0, *z1),
            'a' => m_.append(&stool(BOTTLE), "", shift(0.8, FLOOR + 0.009, (z0 + z1) * 0.5)),
            _ => bedroom(m_, [*z0, *z1], lane, *sort, n as u32),
        }
    }
    // the corridor's brass rail, wall lamps between the windows
    m_.put("corridor rail", rod(v(-FACE + 0.095, 2.02, -LOBBY + 0.1), v(-FACE + 0.095, 2.02, LOBBY - 0.1), 0.014), of::BRASS);
    m_.many("rail bracket", rod(v(-FACE + 0.02, 2.02, 0.0), v(-FACE + 0.095, 2.02, 0.0), 0.009), of::BRASS, (0..9).map(|k| shift(0.0, 0.0, -8.0 + 2.0 * k as f32)));
    for k in 0..8 {
        sconce(m_, wall(false, -6.475 + 1.85 * k as f32) * shift(0.0, 2.72, 0.028));
    }
    lobbies(m_, d);
    for s in [-1.0f32, 1.0] {
        let faces = if s > 0.0 { [None, Some(d)] } else { [Some(d), None] };
        across(m_, s * LOBBY, [-FACE - 0.03, FACE + 0.03], faces, Some(-0.98));
    }
    m
}

fn washroom(m: &mut Model, z0: f32, z1: f32) {
    let c = (z0 + z1) * 0.5;
    let f = FLOOR;
    m.put("tiles", boxed(v(-0.58, f, z0 + 0.03), v(1.34, f + 0.006, z1 - 0.03), 0.001), of::MARBLE);
    m.append(&washstand(0.50), "", stand(v(0.62, f, z0 + 0.255), 0.0));
    mirror(m, shift(0.62, 2.52, z0 + 0.040), 0.42, 0.62);
    sconce(m, shift(0.18, 2.62, z0 + 0.040));
    m.put("towel rail", rod(v(0.98, 2.02, z0 + 0.09), v(1.28, 2.02, z0 + 0.09), 0.007), of::BRASS);
    m.put("towel", Mesh::grid(20, 12, |a, b| v(1.01 + 0.24 * b, 2.03 - 0.52 * (a - 0.5).abs() * 1.6, z0 + 0.09 + 0.012 * (if a < 0.5 { -1.0 } else { 1.0 }) + 0.004 * (b * 12.0).sin())), of::LINEN);
    // the seat under its polished lid, by the window
    m.put("commode", boxed(v(0.96, f, c - 0.10), v(1.33, f + 0.44, z1 - 0.05), 0.012), of::MAHOGANY);
    m.put("commode lid", boxed(v(0.945, f + 0.44, c - 0.115), v(1.33, f + 0.468, z1 - 0.05), 0.010), of::BURR);
}

/// A room with a sofa across the car; `n` is made up for the night, `f` has two sofas.
fn bedroom(m: &mut Model, z: [f32; 2], lane: f32, sort: char, seed: u32) {
    let f = FLOOR + 0.009;
    let (x0, x1) = (lane + 0.045, FACE - 0.01);
    let (w, mid) = (x1 - x0 - 0.02, (x0 + x1) * 0.5);
    // carpet work by day, in two of its colourways
    let velvet = if seed % 3 == 0 { finish(Kind::Turkey(1), 0.42, 0.070, 0.085) } else { finish(Kind::Turkey(5), 0.036, 0.060, 0.160) };
    let depth = 0.66;
    let night = sort == 'n';
    let mut sides = vec![(z[0] + 0.036 + depth * 0.5, 0.0f32)];
    if sort == 'f' {
        sides.push((z[1] - 0.036 - depth * 0.5, PI));
    }
    for (zc, yaw) in sides {
        let at = stand(v(mid, f, zc), yaw);
        m.append(&sofa(w, depth, 0.98, velvet, !night && sort != 'f'), "", at);
        let b = at * shift(0.0, 0.0, -depth * 0.5);
        if night {
            // bed below, upper berth let down on its straps with a ladder
            m.append(&bed(w - 0.04, depth + 0.02, finish(Kind::Damask, 0.030, 0.085, 0.052)), "", at * shift(0.0, 0.44, 0.02));
            let y = 1.10;
            m.within(b * shift(0.0, y, 0.0), |m| {
                m.put("berth", boxed(v(-w * 0.5, -0.055, 0.03), v(w * 0.5, 0.0, 0.70), 0.012), of::BURR);
                m.put("berth edge", boxed(v(-w * 0.5, -0.060, 0.69), v(w * 0.5, 0.115, 0.715), 0.010), of::ROSEWOOD);
                m.put("berth bead", rod(v(-w * 0.5 + 0.02, 0.095, 0.717), v(w * 0.5 - 0.02, 0.095, 0.717), 0.0045), of::GILT);
                for x in [-w * 0.488, w * 0.42] {
                    m.put("berth strap", boxed(v(-0.016, 0.0, -0.0015), v(0.016, 0.93, 0.0015), 0.001).turned(Quat::from_rotation_x(-0.72)).moved(v(x, 0.05, 0.695)), finish(Kind::Leather, 0.075, 0.028, 0.012));
                }
            });
            m.append(&bed(w - 0.06, 0.55, finish(Kind::Damask, 0.030, 0.085, 0.052)), "", b * shift(0.0, y + 0.001, 0.36));
            let mut l = Mesh::default();
            let (a, c) = (v(w * 0.5 - 0.62, 0.0, 1.10), v(w * 0.5 - 0.62, y + 0.12, 0.735));
            for e in [0.0f32, 0.30] {
                l.add(&rod(a + v(e, 0.0, 0.0), c + v(e, 0.05, 0.0), 0.016));
            }
            for k in 1..5 {
                let q = a.lerp(c, k as f32 / 5.0);
                l.add(&boxed(q + v(0.0, -0.010, -0.035), q + v(0.30, 0.010, 0.035), 0.005));
            }
            m.many("berth ladder", l, of::MAHOGANY, [b]);
        } else {
            // luggage over the sofa
            rack(m, b * shift(0.0, 1.47, 0.0), w - 0.10);
            m.append(&valise(0.58, 0.20, 0.27, finish(Kind::Leather, 0.21, 0.085, 0.030)), "", b * shift(-0.38, 1.475, 0.175));
            m.append(&valise(0.40, 0.17, 0.24, finish(Kind::Leather, 0.055, 0.020, 0.012)), "", b * shift(0.32, 1.475, 0.175));
            m.append(&loose_cushion(finish(Kind::Damask, 0.42, 0.20, 0.050)), "", at * shift(-0.55, 0.60, 0.02));
        }
    }
    // table under the window with a lamp and a book
    let tz = (z[0] + z[1]) * 0.5 + if sort == 'f' { 0.0 } else { 0.32 };
    let ty = f + 0.66;
    m.put("window table", boxed(v(FACE - 0.42, ty - 0.022, tz - 0.23), v(FACE, ty, tz + 0.23), 0.007), of::BURR);
    m.put("window table edge", rod(v(FACE - 0.42, ty - 0.011, tz - 0.22), v(FACE - 0.42, ty - 0.011, tz + 0.22), 0.0085), of::BRASS);
    m.put("table strut", rod(v(FACE - 0.38, ty - 0.025, tz), v(FACE + 0.01, ty - 0.36, tz), 0.010), of::BRASS);
    table_lamp(m, shift(FACE - 0.10, ty, tz + 0.10));
    if seed % 2 == 0 {
        flowers(m, shift(FACE - 0.11, ty, tz - 0.10), seed + 3);
    }
    m.many("open book", Mesh::grid(20, 2, |a, b| { let x = a * 2.0 - 1.0; v(x * 0.105, 0.004 + 0.020 * (x.abs() * PI * 0.9).sin().max(0.0) * (1.0 - 0.3 * x.abs()), (b - 0.5) * 0.15) }).flipped(), finish(Kind::Paper, 0.72, 0.67, 0.54), [stand(v(FACE - 0.29, ty, tz - 0.02), 1.25)]);
    if sort != 'f' {
        // facing wall: glass, lamps, hooks with a dressing gown, a low stool
        let zf = z[1] - 0.040;
        let turn = |x: f32, y: f32| Affine3A::from_rotation_translation(Quat::from_rotation_y(PI), v(x, y, zf));
        mirror(m, turn(0.62, 2.50), 0.52, 0.80);
        sconce(m, turn(0.16, 2.62));
        m.append(&stool(velvet), "", shift(0.50, f, z[1] - 0.33));
        for k in 0..3 {
            m.many("coat hook", rod(v(0.0, 0.0, 0.0), v(0.0, 0.012, 0.055), 0.006).with(&turned(v(0.0, 0.012, 0.055), Vec3::Z, &[[0.0, 0.0], [0.0, 0.010], [0.010, 0.012], [0.016, 0.0]], 14)), of::BRASS, [turn(-0.12 - 0.13 * k as f32, 2.86)]);
        }
    }
}

fn loose_cushion(f: Finish) -> Model {
    let mut m = Model::default();
    m.many("loose cushion", cushion(0.40, 0.13, 0.40, 0.03), f, [Affine3A::from_rotation_x(1.15) * Affine3A::from_rotation_y(0.4)]);
    m
}

/// The saloon car: a drawing room with piano, sofas and armchairs, a smoking room with books.
#[must_use]
pub fn saloon() -> Model {
    let w: Vec<Window> = (0..9).map(|k| Window { z: -7.4 + 1.85 * k as f32, wide: 1.24, pane: Pane::Clear }).collect();
    let car = Shell { left: w.clone(), right: w.clone(), board: "DAMASK · GRAND EXPRESS OF EUROPE · PARIS · BERLIN · ST PETERSBURG", title: "SALOON CAR", number: "1" };
    let mut m = car.build();
    let m_ = &mut m;
    let split = -2.78f32;
    let f = FLOOR + 0.009;
    let ends = [-FACE - 0.03, FACE + 0.03];
    // drawing room
    let d = &SALOON;
    let room = [split, LOBBY];
    shell(m_, room, d, &[([-1.26, 1.26], [split + 0.07, LOBBY - 0.07])], &[(0.0, -1.0), (0.0, 1.85), (0.0, 4.7), (0.0, 7.4)]);
    for left in [true, false] {
        side(m_, left, room, &w, d, true);
        for k in 2..8 {
            sconce(m_, wall(left, -6.475 + 1.85 * k as f32) * shift(0.0, 2.72, 0.028));
        }
    }
    across(m_, split, ends, [Some(d), Some(&SMOKING)], Some(0.0));
    across(m_, LOBBY, ends, [None, Some(d)], Some(0.0));
    m_.append(&piano(), "", stand(v(1.02, f, 6.85), -FRAC_PI_2));
    m_.append(&stool(MIDNIGHT), "", shift(0.32, f, 6.85));
    m_.append(&sofa(1.75, 0.66, 1.00, MIDNIGHT, true), "", stand(v(-0.98, f, 1.0), FRAC_PI_2));
    m_.append(&sofa(1.75, 0.66, 1.00, MIDNIGHT, true), "", stand(v(0.98, f, 3.8), -FRAC_PI_2));
    // knotted like the carpet, in two of its colourways
    let (blue, rose) = (armchair(finish(Kind::Turkey(5), 0.036, 0.060, 0.160)), armchair(finish(Kind::Turkey(1), 0.42, 0.070, 0.085)));
    m_.copies(&blue, [stand(v(0.92, f, 1.95), -1.95), stand(v(0.92, f, 0.35), -1.15), stand(v(-0.92, f, 4.55), 1.95), stand(v(-0.92, f, 3.05), 1.15)]);
    m_.copies(&rose, [stand(v(-0.90, f, 6.95), 1.95), stand(v(-0.90, f, 5.65), 1.15), stand(v(0.90, f, -1.15), -1.45), stand(v(-0.90, f, -1.15), 1.45)]);
    for (k, (x, z)) in [(1.02f32, 1.15f32), (-1.02, 3.80), (-1.02, 6.30)].into_iter().enumerate() {
        m_.append(&side_table(0.24, 0.66), "", shift(x, f, z));
        flowers(m_, shift(x + 0.05, f + 0.66, z + 0.06), 5 + k as u32);
        cup(m_, v(x - 0.10, f + 0.66, z - 0.07));
    }
    for (x, z) in [(-1.10f32, 2.15f32), (1.10, 5.0)] {
        m_.append(&side_table(0.18, 0.72), "", shift(x, f, z));
        table_lamp(m_, shift(x, f + 0.72, z));
    }
    // smoking room: leather, books, a card table
    let d = &SMOKING;
    let room = [-LOBBY, split];
    shell(m_, room, d, &[([-1.26, 1.26], [-LOBBY + 0.07, split - 0.07])], &[(0.0, -4.4), (0.0, -6.9)]);
    for left in [true, false] {
        side(m_, left, room, &w, d, true);
        for k in 0..2 {
            sconce(m_, wall(left, -6.475 + 1.85 * k as f32) * shift(0.0, 2.72, 0.028));
        }
    }
    across(m_, -LOBBY, ends, [Some(d), None], Some(0.0));
    // leather outside, knotted wool where one sits
    let club = clad(finish(Kind::Leather, 0.150, 0.034, 0.014), finish(Kind::Turkey(6), 0.036, 0.060, 0.160));
    m_.copies(&club, [stand(v(0.90, f, -7.0), -1.3), stand(v(0.90, f, -5.6), -1.85), stand(v(-0.90, f, -7.0), 1.3), stand(v(-0.90, f, -5.6), 1.85), stand(v(0.86, f, -3.9), -1.6)]);
    for (k, x) in [1.0f32, -1.0].into_iter().enumerate() {
        m_.append(&side_table(0.24, 0.62), "", shift(x * 1.05, f, -6.30));
        bottle(m_, shift(x * 1.10, f + 0.62, -6.22));
        for e in 0..2 {
            m_.put("tumbler", glass(0.030, 0.13).moved(v(x * 0.94, f + 0.62, -6.34 + 0.09 * e as f32)), of::CRYSTAL);
        }
        m_.append(&bookcase(0.88, 1.58, 11 + k as u32), "", stand(v(x * 0.86, f, -LOBBY + 0.21), 0.0));
    }
    m_.append(&sofa(1.45, 0.66, 1.0, finish(Kind::Turkey(6), 0.036, 0.060, 0.160), true), "", stand(v(-0.98, f, -3.85), FRAC_PI_2));
    lobbies(m_, d);
    m
}

/// Coffee cup on its saucer.
fn cup(m: &mut Model, p: Vec3) {
    m.put("saucer", turned(p, Vec3::Y, &[[0.0, 0.0], [0.0, 0.040], [0.010, 0.070], [0.012, 0.068], [0.004, 0.036], [0.004, 0.0]], 36), of::CHINA);
    m.put("cup", turned(p + v(0.0, 0.004, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, 0.020], [0.006, 0.022], [0.022, 0.036], [0.055, 0.042], [0.055, 0.040], [0.022, 0.033], [0.008, 0.018], [0.008, 0.0]], 36), of::CHINA);
    m.put("coffee", turned(p + v(0.0, 0.045, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, 0.0385], [0.001, 0.0385], [0.001, 0.0]], 28), finish(Kind::Wine, 0.030, 0.012, 0.005));
    m.put("cup ear", Mesh::tube(&(0..=14).map(|i| { let t = -1.4 + 2.8 * i as f32 / 14.0; p + v(0.038 + 0.018 * t.cos(), 0.032 + 0.016 * t.sin(), 0.0) }).collect::<Vec<_>>(), 0.0028, 8), of::CHINA);
}

/// The luggage van: few windows, wide doors, the guard's look-out.
#[must_use]
pub fn van(number: &'static str) -> Model {
    let w = vec![Window { z: 6.6, wide: 0.62, pane: Pane::Clear }, Window { z: 3.0, wide: 0.62, pane: Pane::Vented }, Window { z: -3.0, wide: 0.62, pane: Pane::Vented }, Window { z: -6.6, wide: 0.62, pane: Pane::Vented }];
    let mut m = Shell { left: w.clone(), right: w, board: "DAMASK · GRAND EXPRESS OF EUROPE · PARIS · BERLIN · ST PETERSBURG", title: "LUGGAGE", number }.build();
    m.put("van floor", boxed(v(-1.38, FLOOR - 0.03, -9.6), v(1.38, FLOOR, 9.6), 0.002), of::BOARDS);
    m.put("van lining", boxed(v(-1.38, 3.24, -9.6), v(1.38, 3.27, 9.6), 0.002), of::OAK);
    for k in 0..46u32 {
        let (w, h, d) = (0.50 + 0.45 * chance(k, 1), 0.30 + 0.30 * chance(k, 2), 0.35 + 0.25 * chance(k, 3));
        let c = [[0.21, 0.085, 0.030], [0.060, 0.022, 0.012], [0.10, 0.075, 0.045], [0.030, 0.040, 0.030]][(chance(k, 4) * 3.99) as usize];
        let x = if k % 2 == 0 { -1.05 } else { 1.05 };
        let layer = (k / 2) % 2;
        m.append(&valise(w, h, d, finish(Kind::Leather, c[0], c[1], c[2])), "", stand(v(x, FLOOR + layer as f32 * 0.60, -8.2 + 1.45 * (k / 4) as f32 + 0.2 * chance(k, 5)), FRAC_PI_2 + 0.2 * (chance(k, 6) - 0.5)));
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_dining_car_seats_forty_two() {
        let m = dining();
        let count = |n: &str| m.placed.iter().filter(|p| m.shapes[p.shape as usize].name == n).count();
        assert_eq!(count("chair seat"), 42);
        assert_eq!(count("napkin"), 42);
        assert_eq!(m.faults(), Vec::<String>::new());
    }

    #[test]
    fn the_other_cars_are_sound_and_nothing_sticks_out() {
        for m in [sleeping("3"), saloon(), van("5")] {
            assert_eq!(m.faults(), Vec::<String>::new());
            for n in ["curtain", "sofa", "armchair", "panel field", "cove", "ceiling", "piano", "bookcase", "berth"] {
                let (lo, hi) = m.bounds(n);
                if lo.x < hi.x {
                    assert!(hi.x < 1.43 && lo.x > -1.43 && hi.y < 3.75, "{n}: {lo} {hi}");
                }
            }
        }
    }
}
