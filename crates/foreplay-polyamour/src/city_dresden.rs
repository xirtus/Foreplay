// SPDX-License-Identifier: MPL-2.0
//! Dresden as it stood in the 1920s (`foreplay-polyamour::city_dresden`).
//!
//! Licensed under `MPL-2.0`.
//!
//! **The Zwinger** (Pöppelmann, 1710–1728; Semper's gallery 1847–1855). Published measures, from
//! de.wikipedia "Dresdner Zwinger" and the Saxon building office's report "Zwinger Dresden,
//! Baumaßnahmen 1991 bis 2015" (SIB Sachsen, 2016):
//! - court 204 × 116 m;
//! - four arched galleries (Bogengalerien) of 16 arches each, 10 straight and 6 on a quarter circle,
//!   one storey, linking the corner pavilions to the Wallpavillon and the Glockenspielpavillon;
//! - the long galleries on either side of the Kronentor; the corner pavilions of two storeys;
//! - the Semper gallery 127.35 m long and 23.77 m high, its flat dome 8.97 m over the building;
//! - Elbe sandstone throughout, roofs of copper sheet, the Kronentor's crown of gilded copper;
//! - about 1.2 km of balustrades, the gallery roofs walkable terraces.
//!
//! Estimated from photographs, as no published figure was found: the gallery bay (about 4.8 m on the
//! straights), the gallery depth (7.5 m), the terrace level (8.8 m), the pavilion sizes and storey
//! heights, the Kronentor's height (about 30 m to the crown), the depth of the Semper gallery
//! (22 m), and how the 10 straight arches split round the quarter circle (3 before it, 7 after).
//! The Nymphenbad, the sculpture (herms, the Hercules group, the four eagles) and the moat bridge's
//! detail are left out; urns stand for the figures on the balustrades.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, lathe};
use crate::classical::{ClassicalError, check_size, lid, skin, v2, v3};
use crate::classical_run::{BalustradeSpec, Run, balustrade};
use crate::roman_arch::{ArcadeSpec, ArchRing, Cell, DomeSpec, arcade_bay, dome, outward, stone, wall_bay};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI};

/// Sizes of the Zwinger.
#[derive(Clone, Debug, PartialEq)]
pub struct ZwingerSpec {
    /// Court, inside the galleries: length (north-west to south-east) and width.
    pub court: [f64; 2],
    /// Arches of each curved gallery: straight before the bend, on the bend, straight after it.
    pub arches: [u32; 3],
    /// Depth of the galleries and height of their roof terraces.
    pub gallery: [f64; 2],
    /// Semper gallery: length, height, depth, rise of the dome over the roof.
    pub semper: [f64; 4],
    pub stuff: Stuff,
}

impl Default for ZwingerSpec {
    fn default() -> Self {
        Self { court: [204.0, 116.0], arches: [3, 6, 7], gallery: [7.5, 8.8], semper: [127.35, 23.77, 22.0, 8.97], stuff: Stuff::Sandstone }
    }
}

/// Cells along a line of points, each facing `out` from the line (mitred at the corners).
fn path_cells(pts: &[DVec3]) -> Vec<Cell> {
    let n = pts.len();
    let seg_out = |i: usize| (pts[i + 1] - pts[i]).cross(DVec3::Y).normalize_or(DVec3::Z);
    let normal = |i: usize| {
        let o = if i == 0 {
            seg_out(0)
        } else if i == n - 1 {
            seg_out(n - 2)
        } else {
            (seg_out(i - 1) + seg_out(i)).normalize_or(seg_out(i))
        };
        // keep the depth a metre at the mitre
        let s = if i == 0 || i == n - 1 { 1.0 } else { o.dot(seg_out(i)).max(0.5) };
        o / s
    };
    (0..n - 1).map(|i| Cell { a: pts[i], b: pts[i + 1], na: normal(i), nb: normal(i + 1) }).collect()
}

/// A closed slab of four corners `c` (anticlockwise seen along `n`), `t` thick behind them.
fn sheet4(c: [DVec3; 4], n: DVec3, t: f64) -> PieceMesh {
    let lo: Vec<DVec3> = c.iter().map(|p| *p - n * t).collect();
    let rows = vec![lo.clone(), c.to_vec()];
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&c, n));
    let mut back = lid(&lo.iter().rev().copied().collect::<Vec<_>>(), -n);
    join(&mut m, &std::mem::take(&mut back));
    m
}

/// A stone urn on a post, `h` high, standing at `at`.
fn urn(h: f64) -> PieceMesh {
    let p = [(0.0, 0.0), (0.32, 0.0), (0.32, 0.08), (0.18, 0.14), (0.14, 0.24), (0.36, 0.46), (0.40, 0.62), (0.30, 0.78), (0.20, 0.84), (0.24, 0.90), (0.10, 0.97), (0.0, 1.0)];
    lathe(&p.map(|(r, y)| v2(r * h * 0.55, y * h)), DVec3::ZERO, 12)
}

/// Copper roof of a pavilion: a steep lower slope and a flatter upper one, in standing-seam strips
/// about `strip` wide. `c` is the middle at the eaves, `half` the half sizes at the eaves.
fn copper_roof(m: &mut BuildingModel, c: DVec3, half: DVec2, slopes: [(f64, f64); 2]) {
    let b = m.bears;
    m.bears = false;
    let mut lo = half;
    let mut y = c.y;
    for (rise, inset) in slopes {
        let hi = (lo - DVec2::splat(inset)).max(DVec2::splat(0.3));
        for side in 0..4 {
            // corners of the trapezoid, walked along the side
            let (s, along) = match side {
                0 => (v3(0.0, 0.0, 1.0), v3(1.0, 0.0, 0.0)),
                1 => (v3(1.0, 0.0, 0.0), v3(0.0, 0.0, -1.0)),
                2 => (v3(0.0, 0.0, -1.0), v3(-1.0, 0.0, 0.0)),
                _ => (v3(-1.0, 0.0, 0.0), v3(0.0, 0.0, 1.0)),
            };
            let (dl, wl) = if side % 2 == 0 { (lo.y, lo.x) } else { (lo.x, lo.y) };
            let (dh, wh) = if side % 2 == 0 { (hi.y, hi.x) } else { (hi.x, hi.y) };
            let n_strips = ((wl * 2.0) / 0.62).round().max(2.0) as usize;
            for k in 0..n_strips {
                let (t0, t1) = (k as f64 / n_strips as f64, (k + 1) as f64 / n_strips as f64);
                let at = |w: f64, d: f64, yy: f64, t: f64| c.with_y(yy) + s * d + along * (-w + 2.0 * w * t);
                let q = [at(wl, dl, y, t0), at(wl, dl, y, t1 - 0.002), at(wh, dh, y + rise, t1 - 0.002), at(wh, dh, y + rise, t0)];
                let n = (q[1] - q[0]).cross(q[3] - q[0]).normalize_or(DVec3::Y);
                m.once(sheet4(q, n, 0.012), Stuff::Verdigris);
            }
        }
        y += rise;
        lo = hi;
    }
    // the flat top
    m.block(c.with_y(y) - v3(lo.x, 0.0, lo.y), c.with_y(y + 0.05) + v3(lo.x, 0.0, lo.y), 0.01, Stuff::Verdigris);
    m.bears = b;
}

/// A glass pane filling an arched opening `w` wide whose arch springs at `spring`, set `deep` into
/// the cell.
fn arch_pane(m: &mut BuildingModel, cell: &Cell, u: f64, w: f64, foot: f64, spring: f64, deep: f64) {
    let mut p = vec![v2(u - w * 0.5, foot), v2(u + w * 0.5, foot)];
    for i in 0..=12 {
        let a = PI * f64::from(i) / 12.0;
        p.push(v2(u + w * 0.5 * a.cos(), spring + w * 0.5 * a.sin()));
    }
    p.dedup_by(|a, b| a.distance(*b) < 1e-6);
    let b = m.bears;
    m.bears = false;
    stone(m, cell, &p, [-deep - 0.02, -deep], 0.0, Stuff::Glass);
    // the sash: glazing bars in small panes, one piece for the window
    let r = w * 0.5;
    let mut sash = PieceMesh::default();
    let bar = 0.045;
    let top_at = |x: f64| spring + (r * r - (x - u).powi(2)).max(0.0).sqrt();
    let nx = ((w / 0.5).round() as usize).max(2);
    for i in 1..nx {
        let x = u - r + w * i as f64 / nx as f64;
        let q = [v2(x - bar * 0.5, foot), v2(x + bar * 0.5, foot), v2(x + bar * 0.5, top_at(x) - 0.02), v2(x - bar * 0.5, top_at(x) - 0.02)];
        join(&mut sash, &cell.bend(crate::roman_arch::prism(&q, -deep + 0.005, -deep + 0.05, 0.0)));
    }
    let mut y = foot + 0.6;
    while y < spring + r * 0.5 {
        let half = if y <= spring { r } else { (r * r - (y - spring).powi(2)).max(0.0).sqrt() };
        let q = [v2(u - half + 0.02, y - bar * 0.5), v2(u + half - 0.02, y - bar * 0.5), v2(u + half - 0.02, y + bar * 0.5), v2(u - half + 0.02, y + bar * 0.5)];
        join(&mut sash, &cell.bend(crate::roman_arch::prism(&q, -deep + 0.005, -deep + 0.05, 0.0)));
        y += 0.6;
    }
    m.once(outward(sash), Stuff::PaintedWood);
    m.bears = b;
}

/// One storey of arches round a run of cells: open arcade in front, coursed wall `depth` behind
/// with an arched window in each bay, a frieze and cornice on both faces, and `top` the level of
/// the floor or terrace over it.
fn arcade_storey(m: &mut BuildingModel, cells: &[Cell], y0: f64, top: f64, depth: f64, glazed: bool, stuff: Stuff) {
    let ent = 1.4;
    let height = top - y0 - ent;
    for c in cells {
        let w = c.width();
        let span = (w * 0.62).min(3.4);
        let spring = height * 0.62;
        let ring = ArchRing { key: 0.12, moulded: true, ..ArchRing::new(span, 0.42, 11) };
        let spec = ArcadeSpec { height, spring, ring, thick: 0.9, course: 0.82, length: 1.8, wear: 0.012, impost: 0.32, rings: 1, stuff };
        let front = c.moved(0.0, y0);
        arcade_bay(m, &front, &spec, &|_| true);
        if glazed {
            arch_pane(m, &front, w * 0.5, span, 0.0, spring, 0.55);
        }
        // pilasters between the arches
        let pw = ((w - span) * 0.5 * 0.6).min(0.7);
        for u in [pw * 0.5 + 0.05, w - pw * 0.5 - 0.05] {
            let p = [v2(u - pw * 0.5, 0.0), v2(u + pw * 0.5, 0.0), v2(u + pw * 0.5, height), v2(u - pw * 0.5, height)];
            stone(m, &front, &p, [0.0, 0.16], 0.01, stuff);
            let cap = [v2(u - pw * 0.6, height - 0.45), v2(u + pw * 0.6, height - 0.45), v2(u + pw * 0.6, height), v2(u - pw * 0.6, height)];
            stone(m, &front, &cap, [0.16, 0.26], 0.01, stuff);
        }
        // the wall behind, with a window
        let back = c.moved(depth, y0).back();
        let bw = back.width();
        let win = (bw * 0.42).min(2.2);
        let hole = [v2(bw * 0.5 - win * 0.5, height * 0.18), v2(bw * 0.5 + win * 0.5, height * 0.62 + win * 0.5)];
        wall_bay(m, &back, [0.0, height], 0.8, v2(1.8, 0.82), Some(hole), 0.012, stuff, &|_| true);
        arch_pane(m, &back, bw * 0.5, win, height * 0.18, height * 0.62, 0.45);
        // frieze and cornice, front and back
        for (cell, w_) in [(front, w), (back, bw)] {
            let fr = [v2(0.0, height), v2(w_, height), v2(w_, height + ent * 0.62), v2(0.0, height + ent * 0.62)];
            stone(m, &cell, &fr, [-0.9, 0.12], 0.01, stuff);
            let co = [v2(0.0, height + ent * 0.62), v2(w_, height + ent * 0.62), v2(w_, height + ent), v2(0.0, height + ent)];
            stone(m, &cell, &co, [-0.6, 0.5], 0.015, stuff);
        }
        // the floor over it, a slab a bay
        let slab = c.moved(0.0, 0.0);
        let p = [v2(0.0, top - 0.32), v2(w, top - 0.32), v2(w, top), v2(0.0, top)];
        let mut mesh = crate::roman_arch::prism(&p, -depth + 0.4, -0.5, 0.0);
        mesh = slab.bend(mesh);
        m.once(outward(mesh), Stuff::Sandstone);
    }
}

/// Balustrade along a line at height `y`, with an urn on every `every`-th post.
fn parapet(m: &mut BuildingModel, pts: &[DVec3], y: f64, every: usize, stuff: Stuff) {
    let run = Run::new(pts.iter().map(|p| p.with_y(y)).collect(), false);
    let mut posts = vec![0.0];
    let mut at = 0.0;
    for w in pts.windows(2) {
        at += w[0].distance(w[1]);
        posts.push(at);
    }
    let spec = BalustradeSpec::new(1.05, stuff);
    balustrade(m, &run, &posts, &BalustradeSpec { pitch: spec.pitch * 1.3, ..spec });
    let b = m.bears;
    m.bears = false;
    let u = m.shape(urn(1.25), stuff);
    for (i, p) in pts.iter().enumerate() {
        if i % every == 0 {
            m.stand(u, p.with_y(y + 1.05), 0.0);
        }
    }
    m.bears = b;
}

/// The court face of a curved gallery from the corner pavilion to the end pavilion: straight,
/// a quarter circle, straight again, as points between the arches.
fn bow(start: DVec3, end_x: f64, end_z: f64, arches: [u32; 3], bay: f64) -> Vec<DVec3> {
    let sx = (end_x - start.x).signum();
    let sz = (end_z - start.z).signum();
    let first = bay * f64::from(arches[0]);
    let r = (end_x - start.x).abs() - first;
    let mut pts = vec![start];
    for i in 1..=arches[0] {
        pts.push(start + v3(sx * bay * f64::from(i), 0.0, 0.0));
    }
    let c = start + v3(sx * first, 0.0, sz * r);
    for i in 1..=arches[1] {
        let a = FRAC_PI_2 * f64::from(i) / f64::from(arches[1]);
        pts.push(c + v3(sx * r * a.sin(), 0.0, -sz * r * a.cos()));
    }
    let from = c + v3(sx * r, 0.0, 0.0);
    for i in 1..=arches[2] {
        let t = f64::from(i) / f64::from(arches[2]);
        pts.push(from.lerp(v3(end_x, 0.0, end_z), t));
    }
    pts
}

/// Turns a line so that its cells face the point `toward`.
fn facing(mut pts: Vec<DVec3>, toward: DVec3) -> Vec<DVec3> {
    let mid = (pts[0] + pts[1]) * 0.5;
    let out = (pts[1] - pts[0]).cross(DVec3::Y);
    if out.dot(toward - mid) < 0.0 {
        pts.reverse();
    }
    pts
}

/// A pavilion of two storeys of arches, `half` its half sizes, with a copper roof; `open` leaves
/// the upper arches unglazed (the Kronentor's hall).
fn pavilion(m: &mut BuildingModel, c: DVec3, half: DVec2, levels: [f64; 2], open: bool, stuff: Stuff) {
    let corners = [c + v3(-half.x, 0.0, -half.y), c + v3(half.x, 0.0, -half.y), c + v3(half.x, 0.0, half.y), c + v3(-half.x, 0.0, half.y)];
    for side in 0..4 {
        // walk each side so its cells face out of the pavilion
        let (a, b) = (corners[(side + 1) % 4], corners[side]);
        let len = a.distance(b);
        let n = (len / 4.6).round().max(1.0) as usize;
        let pts: Vec<DVec3> = (0..=n).map(|i| a.lerp(b, i as f64 / n as f64)).collect();
        let cells = path_cells(&pts);
        arcade_storey(m, &cells, 0.0, levels[0], 0.95, true, stuff);
        arcade_storey(m, &cells, levels[0], levels[1], 0.95, !open, stuff);
        parapet(m, &pts, levels[1], n.max(1), stuff);
    }
    m.storey = 1;
    for (i, y) in levels.iter().enumerate() {
        let lo = c + v3(-half.x + 1.0, y - 0.3, -half.y + 1.0);
        let hi = c + v3(half.x - 1.0, *y, half.y - 1.0);
        if i == 0 {
            crate::city_street::bays(m, lo, hi, 0.01, Stuff::Sandstone, 6.0);
        }
    }
    m.storey = 0;
}

/// Builds the Zwinger with the Semper gallery, the moat on the south-west and the court.
pub fn zwinger(s: &ZwingerSpec) -> Result<BuildingModel, ClassicalError> {
    check_size("court length", s.court[0], 120.0, 300.0)?;
    check_size("court width", s.court[1], 70.0, 170.0)?;
    check_size("gallery depth", s.gallery[0], 4.0, 12.0)?;
    check_size("terrace", s.gallery[1], 5.0, 14.0)?;
    let st = s.stuff;
    let (hl, hw) = (s.court[0] * 0.5, s.court[1] * 0.5);
    let (depth, terrace) = (s.gallery[0], s.gallery[1]);
    let mut m = BuildingModel { bears: true, ..Default::default() };
    let upper = terrace * 1.9;
    m.storeys.push(Storey {
        outline: vec![v2(-hl - 20.0, hw + 30.0), v2(-hl - 20.0, -hw - 20.0), v2(hl + 20.0, -hw - 20.0), v2(hl + 20.0, hw + 30.0)],
        holes: vec![],
        elevation: 0.0,
        height: terrace,
    });
    m.storeys.push(Storey {
        outline: vec![v2(-hl - 20.0, hw + 30.0), v2(-hl - 20.0, -hw - 20.0), v2(hl + 20.0, -hw - 20.0), v2(hl + 20.0, hw + 30.0)],
        holes: vec![],
        elevation: terrace,
        height: upper - terrace,
    });

    // corner pavilions, square, on the line of the galleries
    let ph = 6.75 * (s.court[1] / 116.0).clamp(0.8, 1.2);
    let semper_half = s.semper[0] * 0.5;
    let px = semper_half + ph;
    let pz = hw + depth * 0.5;
    for (sx, sz) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
        pavilion(&mut m, v3(sx * px, 0.0, sz * pz), v2(ph, ph), [terrace, upper], false, st);
        copper_roof(&mut m, v3(sx * px, upper + 1.2, sz * pz), v2(ph + 0.3, ph + 0.3), [(3.4, 1.6), (1.6, 2.4)]);
    }

    // the four curved galleries, to the Wallpavillon (north-west, -x) and Glockenspielpavillon
    let end_half = 11.0;
    let bay_guess = ((hl - px - ph) / (f64::from(s.arches[0]) + 1.0 + 0.5)).clamp(3.5, 6.0);
    for sx in [1.0, -1.0] {
        for sz in [1.0, -1.0] {
            let start = v3(sx * (px + ph), 0.0, sz * hw);
            let pts = facing(bow(start, sx * hl, sz * end_half, s.arches, bay_guess.min((hl - px - ph) * 0.45 / f64::from(s.arches[0]).max(1.0))), v3(0.0, 0.0, 0.0));
            let cells = path_cells(&pts);
            arcade_storey(&mut m, &cells, 0.0, terrace, depth, true, st);
            parapet(&mut m, &pts, terrace, 2, st);
            let back: Vec<DVec3> = cells.iter().map(|c| c.a - c.na * depth).chain(cells.last().map(|c| c.b - c.nb * depth)).collect();
            parapet(&mut m, &back, terrace, 4, st);
        }
        // the end pavilion: wider, a storey higher, a heavier roof
        let c = v3(sx * (hl + 8.0), 0.0, 0.0);
        pavilion(&mut m, c, v2(8.0, end_half), [terrace, upper + 1.0], false, st);
        copper_roof(&mut m, c.with_y(upper + 2.2), v2(8.3, end_half + 0.3), [(2.6, 1.8), (2.4, 2.6)]);
    }

    // the long galleries either side of the Kronentor, and the Kronentor over the moat
    let gate = 6.0;
    for sx in [1.0, -1.0] {
        let (a, b) = (sx * gate, sx * (px - ph));
        let n = ((b - a).abs() / 4.8).round().max(2.0) as usize;
        let pts: Vec<DVec3> = (0..=n).map(|i| v3(a + (b - a) * i as f64 / n as f64, 0.0, -hw)).collect();
        let pts = facing(pts, DVec3::ZERO);
        let cells = path_cells(&pts);
        arcade_storey(&mut m, &cells, 0.0, terrace, depth, true, st);
        parapet(&mut m, &pts, terrace, 2, st);
        let back: Vec<DVec3> = pts.iter().map(|p| *p - v3(0.0, 0.0, depth)).collect();
        parapet(&mut m, &back, terrace, 4, st);
    }
    let kz = -hw - depth * 0.5;
    pavilion(&mut m, v3(0.0, 0.0, kz), v2(gate, gate), [terrace, upper], true, st);
    // the crown: drum, onion of copper, gilt crown
    let b = m.bears;
    let top = upper + 1.2;
    let drum: Vec<DVec2> = [(0.0, 0.0), (4.6, 0.0), (4.6, 1.6), (4.2, 1.8), (0.0, 1.8)].map(|(r, y)| v2(r, y)).to_vec();
    m.once(lathe(&drum, v3(0.0, top, kz), 24), st);
    m.bears = false;
    let onion: Vec<DVec2> = [(0.0, 0.0), (4.3, 0.0), (4.9, 1.4), (4.6, 3.0), (3.2, 4.6), (1.4, 5.8), (0.9, 6.6), (0.0, 6.8)].map(|(r, y)| v2(r, y)).to_vec();
    m.once(lathe(&onion, v3(0.0, top + 1.8, kz), 32), Stuff::Verdigris);
    let crown: Vec<DVec2> = [(0.0, 0.0), (1.1, 0.0), (1.5, 0.9), (1.2, 1.5), (0.5, 1.9), (0.3, 2.6), (0.45, 2.9), (0.0, 3.2)].map(|(r, y)| v2(r, y)).to_vec();
    m.once(lathe(&crown, v3(0.0, top + 8.4, kz), 16), Stuff::Gilt);
    m.bears = b;
    // the moat outside, with its stone edge, and the bridge to the gate
    let moat = [-hw - depth - 2.0, -hw - depth - 22.0];
    m.bears = false;
    for sx in [-1.0, 1.0] {
        let (x0, x1) = (sx * (gate + 1.0), sx * (px + ph + 8.0));
        crate::city_street::bays(&mut m, v3(x0.min(x1), -0.4, moat[1]), v3(x0.max(x1), 0.06, moat[0]), 0.0, Stuff::Water, 9.0);
    }
    m.bears = true;
    crate::city_street::bays(&mut m, v3(-gate + 0.5, -2.6, moat[1] - 2.0), v3(gate - 0.5, -0.05, moat[0] + 1.0), 0.02, st, 4.0);

    // four basins in the court, sandstone kerbs round the water
    for (sx, sz) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
        let c = v3(sx * hl * 0.32, 0.0, sz * hw * 0.38);
        let (bx, bz) = (8.0 * hl / 102.0, 4.5 * hw / 58.0);
        m.bears = false;
        m.block(c + v3(-bx, 0.0, -bz), c + v3(bx, 0.28, bz), 0.0, Stuff::Water);
        m.bears = true;
        let kerb = 0.5;
        for (lo, hi) in [
            (v3(-bx - kerb, -0.3, -bz - kerb), v3(bx + kerb, 0.55, -bz)),
            (v3(-bx - kerb, -0.3, bz), v3(bx + kerb, 0.55, bz + kerb)),
            (v3(-bx - kerb, -0.3, -bz), v3(-bx, 0.55, bz)),
            (v3(bx, -0.3, -bz), v3(bx + kerb, 0.55, bz)),
        ] {
            let len = (hi - lo).max_element();
            let n = (len / 1.6).ceil().max(1.0) as usize;
            let along_x = hi.x - lo.x > hi.z - lo.z;
            for i in 0..n {
                let (t0, t1) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
                let (a, b) = if along_x {
                    (v3(lo.x + (hi.x - lo.x) * t0 + 0.004, lo.y, lo.z), v3(lo.x + (hi.x - lo.x) * t1 - 0.004, hi.y, hi.z))
                } else {
                    (v3(lo.x, lo.y, lo.z + (hi.z - lo.z) * t0 + 0.004), v3(hi.x, hi.y, lo.z + (hi.z - lo.z) * t1 - 0.004))
                };
                m.block(c + a, c + b, 0.03, st);
            }
        }
    }

    // the Semper gallery closes the north-east side
    let [sl, sh, sd, rise] = s.semper;
    let z0 = hw;
    let face = |u: f64| v3(-sl * 0.5 + u, 0.0, z0);
    let n = (sl / 5.3).round() as usize;
    let pts: Vec<DVec3> = facing((0..=n).map(|i| face(sl * i as f64 / n as f64)).collect(), DVec3::ZERO);
    let cells = path_cells(&pts);
    arcade_storey(&mut m, &cells, 0.0, sh * 0.42, 1.2, true, st);
    arcade_storey(&mut m, &cells, sh * 0.42, sh * 0.92, 1.2, true, st);
    parapet(&mut m, &pts, sh * 0.92, 3, st);
    let back: Vec<DVec3> = pts.iter().map(|p| *p + v3(0.0, 0.0, sd)).collect();
    let back = facing(back, v3(0.0, 0.0, z0 + sd * 4.0));
    let bcells = path_cells(&back);
    arcade_storey(&mut m, &bcells, 0.0, sh * 0.42, 1.2, true, st);
    arcade_storey(&mut m, &bcells, sh * 0.42, sh * 0.92, 1.2, true, st);
    parapet(&mut m, &back, sh * 0.92, 3, st);
    for x in [-sl * 0.5, sl * 0.5] {
        let side = facing(vec![v3(x, 0.0, z0), v3(x, 0.0, z0 + sd)], v3(x * 3.0, 0.0, z0 + sd * 0.5));
        let sc = path_cells(&side);
        arcade_storey(&mut m, &sc, 0.0, sh * 0.42, 1.2, true, st);
        arcade_storey(&mut m, &sc, sh * 0.42, sh * 0.92, 1.2, true, st);
    }
    m.storey = 1;
    crate::city_street::bays(&mut m, v3(-sl * 0.5 + 1.0, sh * 0.92 - 0.35, z0 + 1.0), v3(sl * 0.5 - 1.0, sh * 0.92, z0 + sd - 1.0), 0.01, Stuff::Zinc, 6.0);
    m.storey = 0;
    // the flat dome over the middle passage, on a drum
    let dc = v3(0.0, sh * 0.92, z0 + sd * 0.5);
    let r = sd * 0.42;
    let drum: Vec<DVec2> = [(0.0, 0.0), (r + 0.4, 0.0), (r + 0.4, rise * 0.35), (r, rise * 0.4), (0.0, rise * 0.4)].map(|(a, b)| v2(a, b)).to_vec();
    m.once(lathe(&drum, dc, 32), st);
    let spec = DomeSpec { radius: r, rings: (1..=6).map(|i| FRAC_PI_2 * f64::from(i) / 6.0).collect(), around: 24, coffers: vec![None; 6], thick: [0.6, 0.35], stuff: Stuff::Verdigris };
    let squash = (rise * 0.6) / r;
    let before = m.pieces.len();
    dome(&mut m, dc + v3(0.0, rise * 0.4, 0.0), &spec);
    for p in &mut m.pieces[before..] {
        // flatten the dome to its published rise
        for c in 0..4 {
            p.m[1][c] *= squash as f32;
        }
        p.m[1][3] += ((dc.y + rise * 0.4) * (1.0 - squash)) as f32;
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zwinger_has_the_published_sizes() {
        let m = zwinger(&ZwingerSpec::default()).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        // court 204 m long inside the galleries; the end pavilions stand outside it
        let len = hi.x - lo.x;
        assert!(len > 204.0 && len < 204.0 + 2.0 * 17.0, "length {len}");
        // Semper gallery 23.77 m to its cornice, the dome 8.97 m over that
        let semper: Vec<f64> = m.boxes().iter().filter(|b| b.center.z > 60.0 && b.center.x.abs() < 2.0).map(|b| b.center.y + b.half.y).collect();
        let top = semper.iter().copied().fold(0.0, f64::max);
        assert!((top - (23.77 * 0.92 + 8.97)).abs() < 1.5, "Semper top {top}");
        let mut by = std::collections::BTreeMap::<String, usize>::new();
        for p in &m.pieces { *by.entry(format!("{:?} {}", m.shapes[p.shape as usize].stuff, p.bears)).or_default() += 1; }
        assert!(m.pieces.len() < 40_000, "{} pieces {by:?}", m.pieces.len());
    }

    #[test]
    fn other_sizes_build_the_same_way() {
        for k in [0.7, 1.3] {
            let s = ZwingerSpec { court: [204.0 * k, 116.0 * k], ..Default::default() };
            zwinger(&s).unwrap();
        }
        let a = zwinger(&ZwingerSpec::default()).unwrap();
        let b = zwinger(&ZwingerSpec::default()).unwrap();
        assert_eq!(a.pieces.len(), b.pieces.len());
    }
}
