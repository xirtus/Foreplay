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
use crate::roman_arch::{
    ArcadeSpec, ArchRing, Cell, DomeSpec, arcade_bay, dome, outward, stone, wall_bay,
};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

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
        Self {
            court: [204.0, 116.0],
            arches: [3, 6, 7],
            gallery: [7.5, 8.8],
            semper: [127.35, 23.77, 22.0, 8.97],
            stuff: Stuff::Sandstone,
        }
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
        let s = if i == 0 || i == n - 1 {
            1.0
        } else {
            o.dot(seg_out(i)).max(0.5)
        };
        o / s
    };
    (0..n - 1)
        .map(|i| Cell {
            a: pts[i],
            b: pts[i + 1],
            na: normal(i),
            nb: normal(i + 1),
        })
        .collect()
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
    let p = [
        (0.0, 0.0),
        (0.32, 0.0),
        (0.32, 0.08),
        (0.18, 0.14),
        (0.14, 0.24),
        (0.36, 0.46),
        (0.40, 0.62),
        (0.30, 0.78),
        (0.20, 0.84),
        (0.24, 0.90),
        (0.10, 0.97),
        (0.0, 1.0),
    ];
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
            let (dl, wl) = if side % 2 == 0 {
                (lo.y, lo.x)
            } else {
                (lo.x, lo.y)
            };
            let (dh, wh) = if side % 2 == 0 {
                (hi.y, hi.x)
            } else {
                (hi.x, hi.y)
            };
            let n_strips = ((wl * 2.0) / 0.62).round().max(2.0) as usize;
            for k in 0..n_strips {
                let (t0, t1) = (k as f64 / n_strips as f64, (k + 1) as f64 / n_strips as f64);
                let at = |w: f64, d: f64, yy: f64, t: f64| {
                    c.with_y(yy) + s * d + along * (-w + 2.0 * w * t)
                };
                let q = [
                    at(wl, dl, y, t0),
                    at(wl, dl, y, t1 - 0.002),
                    at(wh, dh, y + rise, t1 - 0.002),
                    at(wh, dh, y + rise, t0),
                ];
                let n = (q[1] - q[0]).cross(q[3] - q[0]).normalize_or(DVec3::Y);
                m.once(sheet4(q, n, 0.012), Stuff::Verdigris);
            }
        }
        y += rise;
        lo = hi;
    }
    // the flat top
    m.block(
        c.with_y(y) - v3(lo.x, 0.0, lo.y),
        c.with_y(y + 0.05) + v3(lo.x, 0.0, lo.y),
        0.01,
        Stuff::Verdigris,
    );
    m.bears = b;
}

/// A glass pane filling an arched opening `w` wide whose arch springs at `spring`, set `deep` into
/// the cell.
fn arch_pane(
    m: &mut BuildingModel,
    cell: &Cell,
    u: f64,
    w: f64,
    foot: f64,
    spring: f64,
    deep: f64,
) {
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
        let q = [
            v2(x - bar * 0.5, foot),
            v2(x + bar * 0.5, foot),
            v2(x + bar * 0.5, top_at(x) - 0.02),
            v2(x - bar * 0.5, top_at(x) - 0.02),
        ];
        join(
            &mut sash,
            &cell.bend(crate::roman_arch::prism(
                &q,
                -deep + 0.005,
                -deep + 0.05,
                0.0,
            )),
        );
    }
    let mut y = foot + 0.6;
    while y < spring + r * 0.5 {
        let half = if y <= spring {
            r
        } else {
            (r * r - (y - spring).powi(2)).max(0.0).sqrt()
        };
        let q = [
            v2(u - half + 0.02, y - bar * 0.5),
            v2(u + half - 0.02, y - bar * 0.5),
            v2(u + half - 0.02, y + bar * 0.5),
            v2(u - half + 0.02, y + bar * 0.5),
        ];
        join(
            &mut sash,
            &cell.bend(crate::roman_arch::prism(
                &q,
                -deep + 0.005,
                -deep + 0.05,
                0.0,
            )),
        );
        y += 0.6;
    }
    m.once(outward(sash), Stuff::PaintedWood);
    m.bears = b;
}

/// One storey of arches round a run of cells: open arcade in front, coursed wall `depth` behind
/// with an arched window in each bay, a frieze and cornice on both faces, and `top` the level of
/// the floor or terrace over it.
fn arcade_storey(
    m: &mut BuildingModel,
    cells: &[Cell],
    y0: f64,
    top: f64,
    depth: f64,
    glazed: bool,
    stuff: Stuff,
) {
    let ent = 1.4;
    let height = top - y0 - ent;
    for c in cells {
        let w = c.width();
        let span = (w * 0.62).min(3.4);
        let spring = height * 0.62;
        let ring = ArchRing {
            key: 0.12,
            moulded: true,
            ..ArchRing::new(span, 0.42, 11)
        };
        let spec = ArcadeSpec {
            height,
            spring,
            ring,
            thick: 0.9,
            course: 0.82,
            length: 1.8,
            wear: 0.012,
            impost: 0.32,
            rings: 1,
            stuff,
        };
        let front = c.moved(0.0, y0);
        arcade_bay(m, &front, &spec, &|_| true);
        if glazed {
            arch_pane(m, &front, w * 0.5, span, 0.0, spring, 0.55);
        }
        // pilasters between the arches
        let pw = ((w - span) * 0.5 * 0.6).min(0.7);
        for u in [pw * 0.5 + 0.05, w - pw * 0.5 - 0.05] {
            let p = [
                v2(u - pw * 0.5, 0.0),
                v2(u + pw * 0.5, 0.0),
                v2(u + pw * 0.5, height),
                v2(u - pw * 0.5, height),
            ];
            stone(m, &front, &p, [0.0, 0.16], 0.01, stuff);
            let cap = [
                v2(u - pw * 0.6, height - 0.45),
                v2(u + pw * 0.6, height - 0.45),
                v2(u + pw * 0.6, height),
                v2(u - pw * 0.6, height),
            ];
            stone(m, &front, &cap, [0.16, 0.26], 0.01, stuff);
        }
        // the wall behind, with a window
        let back = c.moved(depth, y0).back();
        let bw = back.width();
        let win = (bw * 0.42).min(2.2);
        let hole = [
            v2(bw * 0.5 - win * 0.5, height * 0.18),
            v2(bw * 0.5 + win * 0.5, height * 0.62 + win * 0.5),
        ];
        wall_bay(
            m,
            &back,
            [0.0, height],
            0.8,
            v2(1.8, 0.82),
            Some(hole),
            0.012,
            stuff,
            &|_| true,
        );
        arch_pane(m, &back, bw * 0.5, win, height * 0.18, height * 0.62, 0.45);
        // frieze and cornice, front and back
        for (cell, w_) in [(front, w), (back, bw)] {
            let fr = [
                v2(0.0, height),
                v2(w_, height),
                v2(w_, height + ent * 0.62),
                v2(0.0, height + ent * 0.62),
            ];
            stone(m, &cell, &fr, [-0.9, 0.12], 0.01, stuff);
            let co = [
                v2(0.0, height + ent * 0.62),
                v2(w_, height + ent * 0.62),
                v2(w_, height + ent),
                v2(0.0, height + ent),
            ];
            stone(m, &cell, &co, [-0.6, 0.5], 0.015, stuff);
        }
        // the floor over it, a slab a bay
        let slab = c.moved(0.0, 0.0);
        let p = [
            v2(0.0, top - 0.32),
            v2(w, top - 0.32),
            v2(w, top),
            v2(0.0, top),
        ];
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
    balustrade(
        m,
        &run,
        &posts,
        &BalustradeSpec {
            pitch: spec.pitch * 1.3,
            ..spec
        },
    );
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
fn pavilion(
    m: &mut BuildingModel,
    c: DVec3,
    half: DVec2,
    levels: [f64; 2],
    open: bool,
    stuff: Stuff,
) {
    let corners = [
        c + v3(-half.x, 0.0, -half.y),
        c + v3(half.x, 0.0, -half.y),
        c + v3(half.x, 0.0, half.y),
        c + v3(-half.x, 0.0, half.y),
    ];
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
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let upper = terrace * 1.9;
    m.storeys.push(Storey {
        outline: vec![
            v2(-hl - 20.0, hw + 30.0),
            v2(-hl - 20.0, -hw - 20.0),
            v2(hl + 20.0, -hw - 20.0),
            v2(hl + 20.0, hw + 30.0),
        ],
        holes: vec![],
        elevation: 0.0,
        height: terrace,
    });
    m.storeys.push(Storey {
        outline: vec![
            v2(-hl - 20.0, hw + 30.0),
            v2(-hl - 20.0, -hw - 20.0),
            v2(hl + 20.0, -hw - 20.0),
            v2(hl + 20.0, hw + 30.0),
        ],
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
        pavilion(
            &mut m,
            v3(sx * px, 0.0, sz * pz),
            v2(ph, ph),
            [terrace, upper],
            false,
            st,
        );
        copper_roof(
            &mut m,
            v3(sx * px, upper + 1.2, sz * pz),
            v2(ph + 0.3, ph + 0.3),
            [(3.4, 1.6), (1.6, 2.4)],
        );
        let b = m.bears;
        m.bears = false;
        for (k, (dx, dz)) in [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)]
            .iter()
            .enumerate()
        {
            let fig = m.shape(crate::dome_kit::statue(2.0, k as u32), st);
            m.stand(
                fig,
                v3(
                    sx * px + dx * (ph - 0.3),
                    upper + 1.05,
                    sz * pz + dz * (ph - 0.3),
                ),
                dx.atan2(*dz),
            );
        }
        m.bears = b;
    }

    // the four curved galleries, to the Wallpavillon (north-west, -x) and Glockenspielpavillon
    let end_half = 11.0;
    let bay_guess = ((hl - px - ph) / (f64::from(s.arches[0]) + 1.0 + 0.5)).clamp(3.5, 6.0);
    for sx in [1.0, -1.0] {
        for sz in [1.0, -1.0] {
            let start = v3(sx * (px + ph), 0.0, sz * hw);
            let pts = facing(
                bow(
                    start,
                    sx * hl,
                    sz * end_half,
                    s.arches,
                    bay_guess.min((hl - px - ph) * 0.45 / f64::from(s.arches[0]).max(1.0)),
                ),
                v3(0.0, 0.0, 0.0),
            );
            let cells = path_cells(&pts);
            arcade_storey(&mut m, &cells, 0.0, terrace, depth, true, st);
            parapet(&mut m, &pts, terrace, 2, st);
            let back: Vec<DVec3> = cells
                .iter()
                .map(|c| c.a - c.na * depth)
                .chain(cells.last().map(|c| c.b - c.nb * depth))
                .collect();
            parapet(&mut m, &back, terrace, 4, st);
        }
        // the end pavilion: wider, a storey higher, a heavier roof
        let c = v3(sx * (hl + 8.0), 0.0, 0.0);
        pavilion(
            &mut m,
            c,
            v2(8.0, end_half),
            [terrace, upper + 1.0],
            false,
            st,
        );
        copper_roof(
            &mut m,
            c.with_y(upper + 2.2),
            v2(8.3, end_half + 0.3),
            [(2.6, 1.8), (2.4, 2.6)],
        );
    }

    // the long galleries either side of the Kronentor, and the Kronentor over the moat
    let gate = 6.0;
    for sx in [1.0, -1.0] {
        let (a, b) = (sx * gate, sx * (px - ph));
        let n = ((b - a).abs() / 4.8).round().max(2.0) as usize;
        let pts: Vec<DVec3> = (0..=n)
            .map(|i| v3(a + (b - a) * i as f64 / n as f64, 0.0, -hw))
            .collect();
        let pts = facing(pts, DVec3::ZERO);
        let cells = path_cells(&pts);
        arcade_storey(&mut m, &cells, 0.0, terrace, depth, true, st);
        parapet(&mut m, &pts, terrace, 2, st);
        let back: Vec<DVec3> = pts.iter().map(|p| *p - v3(0.0, 0.0, depth)).collect();
        parapet(&mut m, &back, terrace, 4, st);
    }
    let kz = -hw - depth * 0.5;
    pavilion(
        &mut m,
        v3(0.0, 0.0, kz),
        v2(gate, gate),
        [terrace, upper],
        true,
        st,
    );
    // paired columns on every face of the gate, both storeys, and figures on the parapet's corners
    for side in 0..4 {
        let a = FRAC_PI_2 * f64::from(side);
        let (out, along) = (v3(a.sin(), 0.0, a.cos()), v3(a.cos(), 0.0, -a.sin()));
        for u in [-gate + 0.75, -gate + 1.85, gate - 1.85, gate - 0.75] {
            let at = v3(0.0, 0.0, kz) + out * (gate + 0.55) + along * u;
            m.storey = 0;
            column(&mut m, at, 0.36, terrace - 1.4, st);
            m.storey = 1;
            column(&mut m, at.with_y(terrace), 0.34, upper - terrace - 1.4, st);
        }
        let b = m.bears;
        m.bears = false;
        let fig = m.shape(crate::dome_kit::statue(2.2, side as u32), st);
        for u in [-gate + 0.3, gate - 0.3] {
            m.stand(
                fig,
                v3(0.0, upper + 1.05, kz) + out * (gate - 0.3) + along * u,
                a,
            );
        }
        m.bears = b;
    }
    m.storey = 0;
    // the crown: drum, onion of copper, gilt crown
    let b = m.bears;
    let top = upper + 1.2;
    let drum: Vec<DVec2> = [(0.0, 0.0), (4.6, 0.0), (4.6, 1.6), (4.2, 1.8), (0.0, 1.8)]
        .map(|(r, y)| v2(r, y))
        .to_vec();
    m.once(lathe(&drum, v3(0.0, top, kz), 24), st);
    m.bears = false;
    // the onion, a smooth bulb of copper with eight gilt ribs and a gilt band at its foot
    let bulb = crate::dome_kit::DomeProfile::Bulb {
        swell: 0.14,
        rise: 6.8 / 4.3,
    };
    let onion: Vec<DVec2> = (0..=28)
        .map(|i| bulb.at(f64::from(i) / 28.0) * 4.3)
        .chain([v2(0.0, 6.8)])
        .collect();
    let mut onion = onion;
    onion.insert(0, v2(0.0, 0.0));
    onion.dedup_by(|a, b| a.distance(*b) < 1e-4);
    let foot = v3(0.0, top + 1.8, kz);
    m.once(lathe(&onion, foot, 64), Stuff::Verdigris);
    m.once(
        lathe(
            &[
                v2(0.0, 0.0),
                v2(4.45, 0.0),
                v2(4.5, 0.12),
                v2(4.42, 0.3),
                v2(0.0, 0.3),
            ],
            foot,
            64,
        ),
        Stuff::Gilt,
    );
    for k in 0..8 {
        let a = PI * f64::from(k) / 4.0 + PI / 8.0;
        let path: Vec<DVec3> = (2..=24)
            .map(|i| {
                let q = bulb.at(f64::from(i) / 28.0) * 4.3;
                foot + v3((q.x + 0.04) * a.cos(), q.y, (q.x + 0.04) * a.sin())
            })
            .collect();
        m.once(crate::building_trim::tube(&path, 0.1, 8), Stuff::Gilt);
    }
    // four gilt eagles on the top of the onion carry the crown on their spread wings
    let cy = top + 1.8 + 6.4;
    for k in 0..4 {
        let a = PI * f64::from(k) / 2.0 + PI / 4.0;
        let (d, sd) = (v3(a.cos(), 0.0, a.sin()), v3(-a.sin(), 0.0, a.cos()));
        let at = v3(0.0, cy, kz) + d * 0.9;
        let mut bird = lathe(
            &[
                v2(0.0, 0.0),
                v2(0.22, 0.1),
                v2(0.3, 0.5),
                v2(0.24, 0.9),
                v2(0.14, 1.05),
                v2(0.17, 1.2),
                v2(0.12, 1.34),
                v2(0.0, 1.4),
            ],
            at,
            10,
        );
        // the wings, raised and spread to the sides of the eagle
        for side in [-1.0, 1.0] {
            let root = at + DVec3::Y * 0.85;
            let tip = root + sd * side * 1.05 + DVec3::Y * 0.75 - d * 0.1;
            let q = [
                root - DVec3::Y * 0.35,
                root + sd * side * 0.5 - DVec3::Y * 0.2,
                tip,
                root + DVec3::Y * 0.15,
            ];
            let n = (q[1] - q[0]).cross(q[3] - q[0]).normalize_or(d);
            join(&mut bird, &sheet4(q, n, 0.06));
        }
        m.once(bird, Stuff::Gilt);
    }
    // the crown: a band with eight points, four arches over it, an orb and a cross
    let cb = v3(0.0, cy + 1.6, kz);
    m.once(
        lathe(
            &[
                v2(0.0, -0.1),
                v2(1.35, -0.1),
                v2(1.5, 0.0),
                v2(1.4, 0.55),
                v2(1.5, 0.65),
                v2(0.0, 0.65),
            ],
            cb,
            40,
        ),
        Stuff::Gilt,
    );
    for k in 0..8 {
        let a = PI * f64::from(k) / 4.0;
        let p = cb + v3(1.38 * a.cos(), 0.65, 1.38 * a.sin());
        m.once(
            lathe(
                &[
                    v2(0.0, 0.0),
                    v2(0.16, 0.0),
                    v2(0.1, 0.32),
                    v2(0.12, 0.42),
                    v2(0.0, 0.55),
                ],
                p,
                8,
            ),
            Stuff::Gilt,
        );
    }
    for k in 0..4 {
        let a = PI * f64::from(k) / 4.0;
        let path: Vec<DVec3> = (0..=12)
            .map(|i| {
                let t = PI * f64::from(i) / 12.0;
                cb + v3(
                    1.3 * t.cos() * a.cos(),
                    0.6 + 1.5 * t.sin(),
                    1.3 * t.cos() * a.sin(),
                )
            })
            .collect();
        m.once(crate::building_trim::tube(&path, 0.08, 8), Stuff::Gilt);
    }
    let orb: Vec<DVec2> = (0..=10)
        .map(|i| {
            let a = PI * f64::from(i) / 10.0 - FRAC_PI_2;
            v2(0.32 * a.cos(), 0.32 * a.sin() + 0.32)
        })
        .collect();
    m.once(lathe(&orb, cb + DVec3::Y * 2.05, 16), Stuff::Gilt);
    m.block(
        cb + v3(-0.05, 2.65, -0.05),
        cb + v3(0.05, 3.35, 0.05),
        0.01,
        Stuff::Gilt,
    );
    m.block(
        cb + v3(-0.22, 3.0, -0.05),
        cb + v3(0.22, 3.1, 0.05),
        0.01,
        Stuff::Gilt,
    );
    m.bears = b;
    // the moat outside, with its stone edge, and the bridge to the gate
    let moat = [-hw - depth - 2.0, -hw - depth - 22.0];
    m.bears = false;
    for sx in [-1.0, 1.0] {
        let (x0, x1) = (sx * (gate + 1.0), sx * (px + ph + 8.0));
        crate::city_street::bays(
            &mut m,
            v3(x0.min(x1), -0.4, moat[1]),
            v3(x0.max(x1), 0.06, moat[0]),
            0.0,
            Stuff::Water,
            9.0,
        );
    }
    m.bears = true;
    crate::city_street::bays(
        &mut m,
        v3(-gate + 0.5, -2.6, moat[1] - 2.0),
        v3(gate - 0.5, -0.05, moat[0] + 1.0),
        0.02,
        st,
        4.0,
    );

    // four basins in the court, sandstone kerbs round the water
    for (sx, sz) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
        let c = v3(sx * hl * 0.32, 0.0, sz * hw * 0.38);
        let (bx, bz) = (8.0 * hl / 102.0, 4.5 * hw / 58.0);
        m.bears = false;
        m.block(
            c + v3(-bx, 0.0, -bz),
            c + v3(bx, 0.28, bz),
            0.0,
            Stuff::Water,
        );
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
                    (
                        v3(lo.x + (hi.x - lo.x) * t0 + 0.004, lo.y, lo.z),
                        v3(lo.x + (hi.x - lo.x) * t1 - 0.004, hi.y, hi.z),
                    )
                } else {
                    (
                        v3(lo.x, lo.y, lo.z + (hi.z - lo.z) * t0 + 0.004),
                        v3(hi.x, hi.y, lo.z + (hi.z - lo.z) * t1 - 0.004),
                    )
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
    let pts: Vec<DVec3> = facing(
        (0..=n).map(|i| face(sl * i as f64 / n as f64)).collect(),
        DVec3::ZERO,
    );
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
        let side = facing(
            vec![v3(x, 0.0, z0), v3(x, 0.0, z0 + sd)],
            v3(x * 3.0, 0.0, z0 + sd * 0.5),
        );
        let sc = path_cells(&side);
        arcade_storey(&mut m, &sc, 0.0, sh * 0.42, 1.2, true, st);
        arcade_storey(&mut m, &sc, sh * 0.42, sh * 0.92, 1.2, true, st);
    }
    m.storey = 1;
    crate::city_street::bays(
        &mut m,
        v3(-sl * 0.5 + 1.0, sh * 0.92 - 0.35, z0 + 1.0),
        v3(sl * 0.5 - 1.0, sh * 0.92, z0 + sd - 1.0),
        0.01,
        Stuff::Zinc,
        6.0,
    );
    m.storey = 0;
    // the flat dome over the middle passage, on a drum
    let dc = v3(0.0, sh * 0.92, z0 + sd * 0.5);
    let r = sd * 0.42;
    let drum: Vec<DVec2> = [
        (0.0, 0.0),
        (r + 0.4, 0.0),
        (r + 0.4, rise * 0.35),
        (r, rise * 0.4),
        (0.0, rise * 0.4),
    ]
    .map(|(a, b)| v2(a, b))
    .to_vec();
    m.once(lathe(&drum, dc, 32), st);
    let spec = DomeSpec {
        radius: r,
        rings: (1..=6).map(|i| FRAC_PI_2 * f64::from(i) / 6.0).collect(),
        around: 24,
        coffers: vec![None; 6],
        thick: [0.6, 0.35],
        stuff: Stuff::Verdigris,
    };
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

// ---------------------------------------------------------------------------------------------
// The Semperoper

/// Sizes of the opera house. No measures of the building are published; all are estimated from
/// photographs and the town plan (see the module notes).
#[derive(Clone, Debug, PartialEq)]
pub struct SemperoperSpec {
    /// Radius of the curved front round the auditorium.
    pub radius: f64,
    /// Top of the ground storey, of the upper storey and of the attic.
    pub levels: [f64; 3],
    /// Stage house: half width, front and back (along +Z from the middle of the curve), wall height
    /// and the rise of its gable.
    pub stage: [f64; 5],
    /// The back front, along +Z.
    pub back: f64,
    /// Rise of the auditorium roof over the attic: the steep part and the flat part.
    pub roof: [f64; 2],
    pub stuff: Stuff,
}

impl Default for SemperoperSpec {
    fn default() -> Self {
        Self {
            radius: 33.0,
            levels: [10.5, 21.0, 23.9],
            stage: [22.0, 18.0, 58.0, 34.0, 8.0],
            back: 70.0,
            roof: [6.0, 2.4],
            stuff: Stuff::Sandstone,
        }
    }
}

/// A closed block between four corners and four more behind them, matched one to one.
fn block8(front: [DVec3; 4], back: [DVec3; 4]) -> PieceMesh {
    let n = (front[1] - front[0])
        .cross(front[3] - front[0])
        .normalize_or(DVec3::Y);
    let mut m = skin(&[back.to_vec(), front.to_vec()], true);
    join(&mut m, &lid(&front, n));
    join(
        &mut m,
        &lid(&back.iter().rev().copied().collect::<Vec<_>>(), -n),
    );
    outward(m)
}

/// A round column with base, two drums with a little taper and a bell capital: four pieces, not
/// bearing (it stands in front of a pier).
fn column(m: &mut BuildingModel, foot: DVec3, r: f64, h: f64, stuff: Stuff) {
    let b = m.bears;
    m.bears = false;
    let (base, cap) = (r * 0.9, r * 2.4);
    let shaft = (h - base - cap) * 0.5;
    let p = |q: &[(f64, f64)]| q.iter().map(|&(x, y)| v2(x * r, y * r)).collect::<Vec<_>>();
    m.once(
        lathe(
            &p(&[
                (0.0, 0.0),
                (1.42, 0.0),
                (1.42, 0.28),
                (1.22, 0.5),
                (1.08, 0.72),
                (1.02, 0.9),
                (0.0, 0.9),
            ]),
            foot,
            20,
        ),
        stuff,
    );
    let y1 = foot.y + base;
    m.once(
        lathe(
            &[
                v2(0.0, 0.0),
                v2(r, 0.0),
                v2(r * 0.97, shaft),
                v2(0.0, shaft),
            ],
            foot.with_y(y1),
            20,
        ),
        stuff,
    );
    m.once(
        lathe(
            &[
                v2(0.0, 0.0),
                v2(r * 0.97, 0.0),
                v2(r * 0.86, shaft),
                v2(0.0, shaft),
            ],
            foot.with_y(y1 + shaft),
            20,
        ),
        stuff,
    );
    let bell = p(&[
        (0.0, 0.0),
        (0.92, 0.0),
        (0.98, 0.14),
        (1.12, 0.8),
        (1.32, 1.5),
        (1.5, 1.85),
        (1.5, 2.05),
        (1.62, 2.1),
        (1.62, 2.4),
        (0.0, 2.4),
    ]);
    m.once(lathe(&bell, foot.with_y(y1 + shaft * 2.0), 16), stuff);
    m.bears = b;
}

/// A plain attic over a run of cells, `y` from its foot to its top, with a coping that stands out.
fn attic(m: &mut BuildingModel, cells: &[Cell], y: [f64; 2], stuff: Stuff) {
    for c in cells {
        wall_bay(
            m,
            c,
            [y[0], y[1] - 0.5],
            0.9,
            v2(1.8, 0.82),
            None,
            0.012,
            stuff,
            &|_| true,
        );
        let w = c.width();
        stone(
            m,
            c,
            &[
                v2(0.0, y[1] - 0.5),
                v2(w, y[1] - 0.5),
                v2(w, y[1]),
                v2(0.0, y[1]),
            ],
            [-1.1, 0.35],
            0.015,
            stuff,
        );
    }
}

/// A big cat walking along +Z, `l` long, feet at Y = 0: body, head, legs and tail, joined.
fn panther(l: f64, step: f64) -> PieceMesh {
    // round body turned from Y onto Z, then narrowed
    let prof = [
        (0.0, -0.52),
        (0.08, -0.50),
        (0.15, -0.38),
        (0.17, -0.12),
        (0.16, 0.10),
        (0.19, 0.26),
        (0.14, 0.38),
        (0.0, 0.42),
    ];
    let mut body = lathe(&prof.map(|(r, y)| v2(r * l, y * l)), DVec3::ZERO, 14);
    for v in &mut body.vertices {
        let [x, y, z] = v.pos.map(f64::from);
        // Y onto Z (a quarter turn about X), narrower than high, lifted to the back's height
        v.pos = v3(x * 0.82, -z + 0.62 * l + 0.03 * l * (y / l * 3.0).sin(), y)
            .as_vec3()
            .to_array();
        let [nx, ny, nz] = v.normal.map(f64::from);
        v.normal = v3(nx, -nz, ny).normalize_or(DVec3::Y).as_vec3().to_array();
    }
    let mut m = outward(body);
    let ball = |c: DVec3, r: f64| {
        lathe(
            &(0..=8)
                .map(|i| {
                    let a = PI * f64::from(i) / 8.0 - FRAC_PI_2;
                    v2(r * a.cos(), r * a.sin())
                })
                .collect::<Vec<_>>(),
            c,
            12,
        )
    };
    join(&mut m, &ball(v3(0.0, 0.86, 0.46) * l, 0.10 * l));
    join(&mut m, &ball(v3(0.0, 0.83, 0.55) * l, 0.055 * l));
    for (sx, z, s) in [
        (1.0, 0.27, step),
        (-1.0, 0.27, -step),
        (1.0, -0.34, -step),
        (-1.0, -0.34, step),
    ] {
        let hip = v3(sx * 0.09, 0.6, z);
        let knee = v3(
            sx * 0.10,
            0.32,
            z + if z > 0.0 { 0.02 } else { -0.06 } + s * 0.06,
        );
        let paw = v3(sx * 0.10, 0.03, z + s * 0.14);
        join(
            &mut m,
            &crate::building_trim::tube(&[hip * l, knee * l, paw * l], 0.045 * l, 8),
        );
    }
    join(
        &mut m,
        &crate::building_trim::tube(
            &[
                v3(0.0, 0.62, -0.48) * l,
                v3(0.0, 0.45, -0.66) * l,
                v3(0.02, 0.30, -0.70) * l,
                v3(0.05, 0.36, -0.80) * l,
            ],
            0.022 * l,
            6,
        ),
    );
    m
}

/// The bronze group on the exedra: four panthers abreast, the chariot, and the two figures of the
/// god and his bride standing in it, the whole facing -Z with its back at `at`.
fn quadriga(m: &mut BuildingModel, at: DVec3) {
    let b = m.bears;
    m.bears = false;
    let l = 2.5;
    for (i, x) in [-1.5, -0.5, 0.5, 1.5].iter().enumerate() {
        let mut p = panther(l, if i % 2 == 0 { 1.0 } else { -1.0 });
        for v in &mut p.vertices {
            let q = DVec3::from(v.pos.map(f64::from));
            v.pos = (at + v3(-q.x + x * 0.62, q.y, -q.z - 3.2))
                .as_vec3()
                .to_array();
            let n = DVec3::from(v.normal.map(f64::from));
            v.normal = v3(-n.x, n.y, -n.z).as_vec3().to_array();
        }
        m.once(p, Stuff::Bronze);
    }
    // the chariot: a car on two wheels, the pole forward to the yoke
    let car = [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.05, 0.4),
        (1.2, 1.25),
        (1.1, 1.3),
        (0.0, 1.3),
    ]
    .map(|(r, y)| v2(r, y))
    .to_vec();
    m.once(lathe(&car, at + v3(0.0, 0.5, -0.6), 16), Stuff::Bronze);
    for sx in [-1.3, 1.3] {
        let rim: Vec<DVec3> = (0..=24)
            .map(|i| {
                let a = TAU * f64::from(i) / 24.0;
                at + v3(sx, 0.75 + 0.72 * a.sin(), -0.6 + 0.72 * a.cos())
            })
            .collect();
        m.once(crate::building_trim::tube(&rim, 0.07, 8), Stuff::Bronze);
    }
    m.once(
        crate::building_trim::tube(&[at + v3(0.0, 0.7, -1.5), at + v3(0.0, 1.2, -3.0)], 0.07, 8),
        Stuff::Bronze,
    );
    // the god and his bride
    let god = m.shape(crate::dome_kit::statue(3.0, 2), Stuff::Bronze);
    let bride = m.shape(crate::dome_kit::statue(2.8, 0), Stuff::Bronze);
    m.stand(god, at + v3(0.45, 1.8, -0.6), PI);
    m.stand(bride, at + v3(-0.55, 1.8, -0.3), PI);
    m.bears = b;
}

/// Copper roof over the auditorium and its wings: the half circle of the curved front and the
/// straight sides back to `zs`, in standing-seam strips on iron rafters.
fn auditorium_roof(m: &mut BuildingModel, r: f64, zs: f64, y0: f64, rise: [f64; 2]) {
    // edge points with the way in, at most 0.65 m apart
    let mut edge: Vec<(DVec3, DVec3)> = Vec::new();
    let n_side = (zs / 0.65).ceil().max(1.0) as usize;
    for i in 0..n_side {
        edge.push((v3(r, y0, zs * (1.0 - i as f64 / n_side as f64)), -DVec3::X));
    }
    let n_arc = (PI * r / 0.65).ceil() as usize;
    for i in 0..=n_arc {
        let a = PI * i as f64 / n_arc as f64;
        let o = v3(a.cos(), 0.0, -a.sin());
        edge.push((o * r + DVec3::Y * y0, -o));
    }
    for i in 1..=n_side {
        edge.push((v3(-r, y0, zs * i as f64 / n_side as f64), DVec3::X));
    }
    let d = [0.4, r * 0.45, r * 0.8];
    let y = [y0, y0 + rise[0], y0 + rise[0] + rise[1]];
    let at = |k: usize, j: usize| edge[k].0 + edge[k].1 * d[j] + DVec3::Y * (y[j] - y0);
    let b = m.bears;
    for k in 0..edge.len() - 1 {
        for j in 0..2 {
            m.bears = false;
            let q = [
                at(k, j),
                at(k, j).lerp(at(k + 1, j), 0.994),
                at(k, j + 1).lerp(at(k + 1, j + 1), 0.994),
                at(k, j + 1),
            ];
            let n = (q[1] - q[0]).cross(q[3] - q[0]);
            let q = if n.y < 0.0 {
                [q[1], q[0], q[3], q[2]]
            } else {
                q
            };
            let n = (q[1] - q[0]).cross(q[3] - q[0]).normalize_or(DVec3::Y);
            m.once(sheet4(q, n, 0.012), Stuff::Verdigris);
            // an iron rafter under every seventh seam
            if k % 7 == 0 {
                m.bears = true;
                let (a0, a1) = (at(k, j) - DVec3::Y * 0.02, at(k, j + 1) - DVec3::Y * 0.02);
                let s = edge[k].1.cross(DVec3::Y).normalize_or(DVec3::X) * 0.09;
                let q = [a0 - s, a0 + s, a1 + s, a1 - s];
                let n = (q[1] - q[0]).cross(q[3] - q[0]);
                let q = if n.y < 0.0 {
                    [q[1], q[0], q[3], q[2]]
                } else {
                    q
                };
                let n = (q[1] - q[0]).cross(q[3] - q[0]).normalize_or(DVec3::Y);
                m.once(sheet4(q, n, 0.28), Stuff::WroughtIron);
            }
        }
    }
    // the flat top: a lead-thin copper disc over the half circle and a deck back to the stage
    m.bears = false;
    let top = y[2];
    let rt = r - d[2] + 0.3;
    m.once(
        lathe(
            &[v2(0.0, -0.02), v2(rt, -0.02), v2(rt, 0.06), v2(0.0, 0.22)],
            v3(0.0, top - 0.04, 0.0),
            32,
        ),
        Stuff::Verdigris,
    );
    crate::city_street::bays(
        m,
        v3(-rt, top - 0.06, 0.0),
        v3(rt, top + 0.04, zs),
        0.0,
        Stuff::Verdigris,
        2.4,
    );
    m.bears = true;
    crate::city_street::bays(
        m,
        v3(-rt + 0.2, top - 0.36, -rt * 0.7),
        v3(rt - 0.2, top - 0.06, zs),
        0.0,
        Stuff::WroughtIron,
        6.0,
    );
    m.bears = b;
}

/// Stone wall bands with a window in each bay above `glaze_from`; cells face out.
fn stage_walls(
    m: &mut BuildingModel,
    cells: &[Cell],
    bands: &[[f64; 2]],
    glaze_from: f64,
    stuff: Stuff,
) {
    for c in cells {
        let w = c.width();
        for band in bands {
            let h = band[1] - band[0];
            let hole = (band[0] >= glaze_from && w > 3.0).then(|| {
                [
                    v2(w * 0.5 - 0.85, band[0] + h * 0.22),
                    v2(w * 0.5 + 0.85, band[0] + h * 0.78),
                ]
            });
            wall_bay(m, c, *band, 1.2, v2(1.8, 0.82), hole, 0.012, stuff, &|_| {
                true
            });
            if let Some([lo, hi]) = hole {
                let b = m.bears;
                m.bears = false;
                stone(
                    m,
                    c,
                    &[lo, v2(hi.x, lo.y), hi, v2(lo.x, hi.y)],
                    [-0.62, -0.6],
                    0.0,
                    Stuff::Glass,
                );
                // stone surround and sill
                stone(
                    m,
                    c,
                    &[
                        v2(lo.x - 0.3, lo.y - 0.3),
                        v2(hi.x + 0.3, lo.y - 0.3),
                        v2(hi.x + 0.3, lo.y),
                        v2(lo.x - 0.3, lo.y),
                    ],
                    [0.0, 0.2],
                    0.01,
                    stuff,
                );
                stone(
                    m,
                    c,
                    &[
                        v2(lo.x - 0.3, hi.y),
                        v2(hi.x + 0.3, hi.y),
                        v2(hi.x + 0.3, hi.y + 0.45),
                        v2(lo.x - 0.3, hi.y + 0.45),
                    ],
                    [0.0, 0.25],
                    0.01,
                    stuff,
                );
                m.bears = b;
            }
        }
        // the cornice on top
        let top = bands.last().map_or(0.0, |b| b[1]);
        stone(
            m,
            c,
            &[
                v2(0.0, top - 0.8),
                v2(w, top - 0.8),
                v2(w, top),
                v2(0.0, top),
            ],
            [-1.2, 0.45],
            0.015,
            stuff,
        );
    }
}

/// Builds Semper's second opera house (1871–1878) as it stood until 1945: the curved front round
/// the auditorium with its two storeys of arches, the exedra with the panther quadriga, the side and
/// back fronts, the stage house with its gables, and the copper roofs. The curve faces -Z; its middle
/// is the origin.
pub fn semperoper(s: &SemperoperSpec) -> Result<BuildingModel, ClassicalError> {
    check_size("radius of the front", s.radius, 15.0, 60.0)?;
    check_size("ground storey", s.levels[0], 5.0, 16.0)?;
    check_size("upper storey", s.levels[1] - s.levels[0], 5.0, 16.0)?;
    let st = s.stuff;
    let r = s.radius;
    let [l0, l1, l2] = s.levels;
    let [sw, zs, ze, sh, ridge] = s.stage;
    let zb = s.back;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let outline = vec![
        v2(-r - 6.0, zb + 6.0),
        v2(-r - 6.0, -r - 8.0),
        v2(r + 6.0, -r - 8.0),
        v2(r + 6.0, zb + 6.0),
    ];
    for (e, h) in [(0.0, l0), (l0, l1 - l0), (l1, sh + ridge - l1)] {
        m.storeys.push(Storey {
            outline: outline.clone(),
            holes: vec![],
            elevation: e,
            height: h,
        });
    }
    let depth = 5.5;

    // the curved front, an even number of bays so that the exedra takes the middle four
    let mut n = (PI * r / 4.2).round() as usize;
    n += n % 2;
    let arc = |k: usize| {
        let a = PI * k as f64 / n as f64;
        v3(r * a.cos(), 0.0, -r * a.sin())
    };
    let runs: Vec<Vec<DVec3>> = vec![
        (0..=n / 2 - 2).map(arc).collect(),
        (n / 2 + 2..=n).map(arc).collect(),
    ];
    // the side fronts and the back, as one run each side, walked so that they face out
    let side = |sx: f64| -> Vec<DVec3> {
        let k = (zb / 4.4).round().max(2.0) as usize;
        let pts: Vec<DVec3> = (0..=k)
            .map(|i| v3(sx * r, 0.0, zb * i as f64 / k as f64))
            .collect();
        facing(pts, v3(sx * r * 3.0, 0.0, zb * 0.5))
    };
    let kb = (2.0 * r / 4.4).round().max(2.0) as usize;
    let back: Vec<DVec3> = facing(
        (0..=kb)
            .map(|i| v3(-r + 2.0 * r * i as f64 / kb as f64, 0.0, zb))
            .collect(),
        v3(0.0, 0.0, zb * 3.0),
    );
    let mut fronts = vec![
        facing(runs[0].clone(), v3(r * 3.0, 0.0, -1.0)),
        facing(runs[1].clone(), v3(-r * 3.0, 0.0, -1.0)),
        side(1.0),
        side(-1.0),
        back,
    ];
    // the curve runs must face out of the curve, not toward a far point
    for f in fronts.iter_mut().take(2) {
        let mid = (f[0] + f[1]) * 0.5;
        if (f[1] - f[0]).cross(DVec3::Y).dot(mid.with_y(0.0)) < 0.0 {
            f.reverse();
        }
    }
    for (i, pts) in fronts.iter().enumerate() {
        let cells = path_cells(pts);
        m.storey = 0;
        arcade_storey(&mut m, &cells, 0.0, l0, depth, true, st);
        m.storey = 1;
        arcade_storey(&mut m, &cells, l0, l1, depth, true, st);
        // columns between the upper windows of the curve
        if i < 2 {
            let h = l1 - l0 - 1.4;
            for (j, c) in cells.iter().enumerate() {
                if j > 0 {
                    column(
                        &mut m,
                        c.a + c.na.normalize_or(DVec3::Z) * 0.52 + DVec3::Y * l0,
                        0.36,
                        h,
                        st,
                    );
                }
            }
        }
        m.storey = 2;
        attic(&mut m, &cells, [l1, l2], st);
    }

    // the exedra in the middle of the curve: two piers, a deep niche with a half dome, the
    // entablature, a pedestal and the quadriga
    let ex = r * (2.0 * PI / n as f64).sin();
    let nr = ex * 0.62;
    let zf = -r - 3.0;
    let zc = zf + 1.0;
    let spring = l1 * 0.78;
    let top_e = spring + nr;
    m.storey = 0;
    for sx in [-1.0, 1.0] {
        let (x0, x1) = (sx * nr, sx * (ex + 0.7));
        let (xa, xb) = (x0.min(x1), x0.max(x1));
        let mut y = 0.0;
        let mut row = 0;
        while y < top_e - 0.01 {
            let y1 = (y + 0.9).min(top_e);
            m.storey = if y < l0 {
                0
            } else if y < l1 {
                1
            } else {
                2
            };
            let off = if row % 2 == 0 { 0.0 } else { 0.6 };
            crate::city_street::bays(
                &mut m,
                v3(xa, y, zf),
                v3(xb, y1, zf + 2.4 + off),
                0.02,
                st,
                1.9,
            );
            crate::city_street::bays(
                &mut m,
                v3(xa, y, zf + 2.4 + off),
                v3(xb, y1, -r * (2.0 * PI / n as f64).cos() + 0.5),
                0.02,
                st,
                2.4,
            );
            y = y1;
            row += 1;
        }
        // a band at each floor and two columns a storey on the face
        for yb in [l0 - 0.5, l1 - 0.5] {
            m.block(
                v3(xa - 0.1, yb, zf - 0.95),
                v3(xb + 0.1, yb + 0.5, zf),
                0.02,
                st,
            );
        }
        for x in [sx * (nr + 0.9), sx * (ex - 0.1)] {
            m.storey = 0;
            column(&mut m, v3(x, 0.0, zf - 0.45), 0.42, l0 - 0.5, st);
            m.storey = 1;
            column(&mut m, v3(x, l0, zf - 0.45), 0.4, l1 - l0 - 0.5, st);
        }
    }
    // the niche: a half ring of wall with three doors and three windows over them
    let k = 7;
    let c0 = v3(0.0, 0.0, zc);
    let niche: Vec<DVec3> = facing(
        (0..=k)
            .map(|i| {
                let t = PI * f64::from(i) / f64::from(k);
                c0 + v3(nr * t.cos(), 0.0, nr * t.sin())
            })
            .collect(),
        c0,
    );
    for (i, c) in path_cells(&niche).iter().enumerate() {
        let w = c.width();
        let door = (2..=4).contains(&i);
        for (band, sto) in [([0.0, l0], 0), ([l0, spring], 1)] {
            m.storey = sto;
            let hole = door.then(|| {
                if sto == 0 {
                    [v2(w * 0.5 - 0.8, 0.0), v2(w * 0.5 + 0.8, 4.6)]
                } else {
                    [v2(w * 0.5 - 0.7, l0 + 1.0), v2(w * 0.5 + 0.7, spring - 1.2)]
                }
            });
            wall_bay(
                &mut m,
                c,
                band,
                1.2,
                v2(1.8, 0.82),
                hole,
                0.012,
                st,
                &|_| true,
            );
            if let Some([lo, hi]) = hole {
                let b = m.bears;
                m.bears = false;
                let (stuff, z) = if sto == 0 {
                    (Stuff::PaintedWood, [-0.75, -0.6])
                } else {
                    (Stuff::Glass, [-0.62, -0.6])
                };
                stone(
                    &mut m,
                    c,
                    &[lo, v2(hi.x, lo.y), hi, v2(lo.x, hi.y)],
                    z,
                    0.0,
                    stuff,
                );
                m.bears = b;
            }
        }
    }
    // the half dome: rings of wedge stones, fewer to a ring as it closes
    m.storey = 1;
    let mid = v3(0.0, spring, zc);
    let rings = 5;
    let thick = 0.8;
    for i in 0..rings {
        let (b0, b1) = (
            0.44 * PI * f64::from(i) / f64::from(rings),
            0.44 * PI * f64::from(i + 1) / f64::from(rings),
        );
        let segs = ((9.0 * ((b0 + b1) * 0.5).cos()).round() as u32).max(3);
        for j in 0..segs {
            let (t0, t1) = (
                PI * f64::from(j) / f64::from(segs),
                PI * f64::from(j + 1) / f64::from(segs),
            );
            let p = |t: f64, b: f64, rr: f64| {
                mid + v3(rr * b.cos() * t.cos(), rr * b.sin(), rr * b.cos() * t.sin())
            };
            let rr = nr + thick;
            let mut f = [p(t0, b0, rr), p(t1, b0, rr), p(t1, b1, rr), p(t0, b1, rr)];
            let mut bk = [p(t0, b0, nr), p(t1, b0, nr), p(t1, b1, nr), p(t0, b1, nr)];
            if (f[1] - f[0]).cross(f[3] - f[0]).dot(f[0] - mid) < 0.0 {
                f.reverse();
                bk.reverse();
            }
            m.once(block8(f, bk), st);
        }
    }
    let gap = nr * (0.44 * PI).cos() + 0.1;
    m.block(
        v3(-gap, spring + nr * (0.44 * PI).sin() - 0.3, zc),
        v3(gap, top_e, zc + gap),
        0.0,
        st,
    );
    // entablature, cornice, pedestal
    m.storey = 2;
    let (xe, zx) = (ex + 0.9, -r * (2.0 * PI / n as f64).cos() + 0.5);
    for (y0, y1, z0, most) in [
        (top_e, top_e + 1.2, zf - 0.2, 2.6),
        (top_e + 1.2, top_e + 2.4, zf - 0.2, 2.6),
        (top_e + 2.4, top_e + 2.9, zf - 0.8, 2.0),
    ] {
        crate::city_street::bays(&mut m, v3(-xe, y0, z0), v3(xe, y1, zx), 0.02, st, most);
    }
    let yq = top_e + 2.9;
    let ped = 2.8;
    for y in [yq, yq + ped * 0.5] {
        crate::city_street::bays(
            &mut m,
            v3(-4.4, y, zf + 0.4),
            v3(4.4, y + ped * 0.5, zf + 6.4),
            0.03,
            st,
            2.2,
        );
    }
    quadriga(&mut m, v3(0.0, yq + ped, zf + 4.8));

    // floors under the roofs: over the auditorium, the wings beside the stage and the back
    m.storey = 2;
    let grid = |x0: f64,
                x1: f64,
                z0: f64,
                z1: f64,
                keep: &dyn Fn(f64, f64) -> bool,
                m: &mut BuildingModel,
                y: f64| {
        let (nx, nz) = (
            ((x1 - x0) / 8.0).ceil() as usize,
            ((z1 - z0) / 8.0).ceil() as usize,
        );
        for i in 0..nx {
            for j in 0..nz {
                let (a0, a1) = (
                    x0 + (x1 - x0) * i as f64 / nx as f64,
                    x0 + (x1 - x0) * (i + 1) as f64 / nx as f64,
                );
                let (c0, c1) = (
                    z0 + (z1 - z0) * j as f64 / nz as f64,
                    z0 + (z1 - z0) * (j + 1) as f64 / nz as f64,
                );
                if keep((a0 + a1) * 0.5, (c0 + c1) * 0.5) {
                    m.block(
                        v3(a0 + 0.003, y - 0.35, c0 + 0.003),
                        v3(a1 - 0.003, y, c1 - 0.003),
                        0.01,
                        Stuff::Concrete,
                    );
                }
            }
        }
    };
    let ri = r - depth + 0.3;
    grid(
        -ri,
        ri,
        -ri,
        zs,
        &|x, z| z > 0.0 || x * x + z * z < (ri - 2.0) * (ri - 2.0),
        &mut m,
        l1,
    );
    for sx in [-1.0, 1.0] {
        let (a, b) = (sx * (sw + 1.2), sx * ri);
        grid(
            a.min(b),
            a.max(b),
            zs,
            zb - depth + 0.3,
            &|_, _| true,
            &mut m,
            l1,
        );
    }
    grid(
        -sw - 1.2,
        sw + 1.2,
        ze,
        zb - depth + 0.3,
        &|_, _| true,
        &mut m,
        l1,
    );
    // roofs over the side wings and the back, zinc on the deck
    m.bears = false;
    for sx in [-1.0, 1.0] {
        let (a, b) = (sx * (sw + 1.2), sx * (r - 0.9));
        crate::city_street::bays(
            &mut m,
            v3(a.min(b), l1, zs),
            v3(a.max(b), l1 + 0.05, zb - 0.9),
            0.0,
            Stuff::Zinc,
            2.4,
        );
    }
    crate::city_street::bays(
        &mut m,
        v3(-sw - 1.2, l1, ze),
        v3(sw + 1.2, l1 + 0.05, zb - 0.9),
        0.0,
        Stuff::Zinc,
        2.4,
    );
    m.bears = true;
    auditorium_roof(&mut m, r - 0.6, zs, l2 - 0.2, s.roof);

    // the stage house
    let corners = [
        v3(-sw, 0.0, zs),
        v3(sw, 0.0, zs),
        v3(sw, 0.0, ze),
        v3(-sw, 0.0, ze),
    ];
    let bands = [[0.0, l0], [l0, l1], [l1, sh]];
    for i in 0..4 {
        let (a, b) = (corners[i], corners[(i + 1) % 4]);
        let len = a.distance(b);
        let kk = (len / 4.4).round().max(1.0) as usize;
        let pts = facing(
            (0..=kk).map(|j| a.lerp(b, j as f64 / kk as f64)).collect(),
            (a + b) * 0.5 * 2.0 - v3(0.0, 0.0, (zs + ze) * 0.5),
        );
        m.storey = 0;
        stage_walls(&mut m, &path_cells(&pts), &bands, l2 + 1.0, st);
    }
    // gables front and back, in courses, no stone over 2.6 m
    m.storey = 2;
    for (z, toward) in [(zs, -1.0), (ze, 1.0)] {
        let cell = if toward > 0.0 {
            Cell::flat(v3(-sw, 0.0, z), v3(sw, 0.0, z))
        } else {
            Cell::flat(v3(sw, 0.0, z), v3(-sw, 0.0, z))
        };
        let mut y = sh;
        while y < sh + ridge - 0.05 {
            let y1 = (y + 1.0).min(sh + ridge);
            let half = |yy: f64| sw * (1.0 - (yy - sh) / ridge);
            let (w0, w1) = (half(y), half(y1));
            let nn = ((2.0 * w0) / 2.6).ceil().max(1.0) as usize;
            for q in 0..nn {
                let (t0, t1) = (q as f64 / nn as f64, (q + 1) as f64 / nn as f64);
                let lo = |t: f64| sw - w0 + 2.0 * w0 * t;
                let hi = |t: f64| sw - w1 + 2.0 * w1 * t;
                let p = [v2(lo(t0), y), v2(lo(t1), y), v2(hi(t1), y1), v2(hi(t0), y1)];
                stone(&mut m, &cell, &p, [-1.0, 0.0], 0.012, st);
            }
            y = y1;
        }
    }
    // the stage roof: copper strips down both slopes on iron rafters, and the ridge
    let strips = ((ze - zs) / 0.65).round() as usize;
    for sx in [-1.0, 1.0] {
        for i in 0..strips {
            let (z0, z1) = (
                zs - 0.4 + (ze - zs + 0.8) * i as f64 / strips as f64,
                zs - 0.4 + (ze - zs + 0.8) * (i as f64 + 0.994) / strips as f64,
            );
            let q = [
                v3(sx * (sw + 0.5), sh - 0.1, z0),
                v3(sx * (sw + 0.5), sh - 0.1, z1),
                v3(0.0, sh + ridge + 0.1, z1),
                v3(0.0, sh + ridge + 0.1, z0),
            ];
            let nq = (q[1] - q[0]).cross(q[3] - q[0]);
            let q = if nq.y < 0.0 {
                [q[1], q[0], q[3], q[2]]
            } else {
                q
            };
            let nq = (q[1] - q[0]).cross(q[3] - q[0]).normalize_or(DVec3::Y);
            m.bears = false;
            m.once(sheet4(q, nq, 0.012), Stuff::Verdigris);
            if i % 7 == 3 {
                m.bears = true;
                let zm = (z0 + z1) * 0.5;
                let r4 = [
                    v3(sx * sw, sh - 0.12, zm - 0.09),
                    v3(sx * sw, sh - 0.12, zm + 0.09),
                    v3(0.0, sh + ridge - 0.02, zm + 0.09),
                    v3(0.0, sh + ridge - 0.02, zm - 0.09),
                ];
                let nr4 = (r4[1] - r4[0]).cross(r4[3] - r4[0]);
                let r4 = if nr4.y < 0.0 {
                    [r4[1], r4[0], r4[3], r4[2]]
                } else {
                    r4
                };
                let nr4 = (r4[1] - r4[0]).cross(r4[3] - r4[0]).normalize_or(DVec3::Y);
                m.once(sheet4(r4, nr4, 0.3), Stuff::WroughtIron);
            }
        }
    }
    m.bears = false;
    crate::city_street::bays(
        &mut m,
        v3(-0.25, sh + ridge - 0.05, zs - 0.4),
        v3(0.25, sh + ridge + 0.3, ze + 0.4),
        0.05,
        Stuff::Verdigris,
        2.4,
    );
    m.bears = true;
    m.storey = 0;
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
        let semper: Vec<f64> = m
            .boxes()
            .iter()
            .filter(|b| b.center.z > 60.0 && b.center.x.abs() < 2.0)
            .map(|b| b.center.y + b.half.y)
            .collect();
        let top = semper.iter().copied().fold(0.0, f64::max);
        assert!(
            (top - (23.77 * 0.92 + 8.97)).abs() < 1.5,
            "Semper top {top}"
        );
        let mut by = std::collections::BTreeMap::<String, usize>::new();
        for p in &m.pieces {
            *by.entry(format!(
                "{:?} {}",
                m.shapes[p.shape as usize].stuff, p.bears
            ))
            .or_default() += 1;
        }
        assert!(m.pieces.len() < 40_000, "{} pieces {by:?}", m.pieces.len());
    }

    #[test]
    fn other_sizes_build_the_same_way() {
        for k in [0.7, 1.3] {
            let s = ZwingerSpec {
                court: [204.0 * k, 116.0 * k],
                ..Default::default()
            };
            zwinger(&s).unwrap();
        }
        let a = zwinger(&ZwingerSpec::default()).unwrap();
        let b = zwinger(&ZwingerSpec::default()).unwrap();
        assert_eq!(a.pieces.len(), b.pieces.len());
    }

    #[test]
    fn semperoper_stands_on_its_plan() {
        let s = SemperoperSpec::default();
        let m = semperoper(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        // curve and exedra in front, the back front behind; the stage gable is the highest
        assert!(lo.z < -s.radius - 3.0 && hi.z > s.back - 0.5, "{lo} {hi}");
        assert!(
            (hi.x - lo.x - 2.0 * s.radius).abs() < 3.0,
            "width {}",
            hi.x - lo.x
        );
        assert!(
            hi.y > s.stage[3] + s.stage[4] && hi.y < s.stage[3] + s.stage[4] + 1.0,
            "top {}",
            hi.y
        );
        // the quadriga stands on the exedra over the attic
        let bronze: Vec<_> = m
            .boxes()
            .into_iter()
            .filter(|b| b.stuff == Stuff::Bronze)
            .collect();
        assert!(
            bronze
                .iter()
                .all(|b| b.center.y > s.levels[2] && b.center.z < -s.radius + 4.0),
            "quadriga"
        );
        let mut by = std::collections::BTreeMap::<String, usize>::new();
        for p in &m.pieces {
            *by.entry(format!(
                "{:?} {}",
                m.shapes[p.shape as usize].stuff, p.bears
            ))
            .or_default() += 1;
        }
        println!("{} pieces {by:?}", m.pieces.len());
        assert!(m.pieces.len() < 45_000, "{} pieces", m.pieces.len());
        assert!(
            m.pieces
                .iter()
                .all(|p| (p.storey as usize) < m.storeys.len())
        );
    }
}
