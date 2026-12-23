// SPDX-License-Identifier: MPL-2.0
//! Parts of Moorish and Maghrebi building, for any set (`foreplay-polyamour::moorish_arch`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Outlines of the arches (round and pointed horseshoe, multifoil), walls pierced by any
//! outlines, arch bands, stepped merlons, and muqarnas: vaults and cornices built of small
//! concave cells, tier on tier, each cell a piece of its own.
//!
//! Outlines are drawn in the face of a wall as (along, up), counter-clockwise, with the threshold
//! at up = 0. Rules taken from the buildings themselves: the round horseshoe arch of the
//! Umayyad and Almoravid West closes to about three quarters of its span at the springing
//! (its circle runs on below the centre by about a third of the radius); the Almohad arch is
//! pointed, from two centres; multifoil arches cut that line into an odd number of lobes, seven
//! to eleven in the twelfth-century mosques of Marrakesh and Tinmal.

use crate::building_mesh::triangulate_region;
use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::handmade_kit::{Mb, slab, v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{PI, TAU};

/// Kind of arch head.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MoorishHead {
    /// Round horseshoe: the circle of radius `span / 2 * swell` runs on below its centre.
    Horseshoe { swell: f64 },
    /// Pointed horseshoe from two centres `split * span` apart.
    Pointed { swell: f64, split: f64 },
    /// A pointed horseshoe cut into `lobes` round lobes `depth` deep (as a share of the span).
    Multifoil { lobes: u32, depth: f64 },
}

impl MoorishHead {
    pub const ROUND: Self = Self::Horseshoe { swell: 1.15 };
    pub const ALMOHAD: Self = Self::Pointed {
        swell: 1.12,
        split: 0.12,
    };
    pub const LOBED: Self = Self::Multifoil {
        lobes: 9,
        depth: 0.07,
    };
}

/// The line of the arch only, from the right springing over the top to the left, `n` points.
pub fn arch_line(span: f64, spring: f64, head: MoorishHead, n: usize) -> Vec<DVec2> {
    let hw = span * 0.5;
    let n = n.max(8);
    match head {
        MoorishHead::Horseshoe { swell } => {
            let r = hw * swell.max(1.0);
            let cy = spring + (r * r - hw * hw).sqrt();
            // from below the centre on the right, round over the top, to below on the left
            let a0 = -((cy - spring) / r).asin();
            (0..=n)
                .map(|i| {
                    let a = a0 + (PI - 2.0 * a0) * i as f64 / n as f64;
                    v2(r * a.cos(), cy + r * a.sin())
                })
                .collect()
        }
        MoorishHead::Pointed { swell, split } => {
            let e = span * split * 0.5; // each centre this far from the axis
            let r = (hw + e) * swell.max(1.0) * 0.5 + (hw + e) * 0.5;
            // right arc has its centre on the left of the axis
            let cy = spring + (r * r - (hw + e) * (hw + e)).max(0.0).sqrt();
            let apex_a = (e / r).acos(); // where the two arcs meet on the axis
            let a0 = -((cy - spring) / r).asin();
            let half = n / 2;
            let right: Vec<DVec2> = (0..=half)
                .map(|i| {
                    let a = a0 + (apex_a - a0) * i as f64 / half as f64;
                    v2(-e + r * a.cos(), cy + r * a.sin())
                })
                .collect();
            let mut out = right.clone();
            out.extend(right.iter().rev().skip(1).map(|p| v2(-p.x, p.y)));
            out
        }
        MoorishHead::Multifoil { lobes, depth } => {
            let base = arch_line(
                span,
                spring,
                MoorishHead::ALMOHAD,
                n.max(lobes as usize * 10),
            );
            let lobes = lobes.max(3) as f64;
            // arc length along the base line
            let mut run = vec![0.0];
            for w in base.windows(2) {
                run.push(run.last().unwrap() + w[0].distance(w[1]));
            }
            let total = *run.last().unwrap();
            let mid = base.iter().fold(DVec2::ZERO, |a, p| a + *p) / base.len() as f64;
            let mid = v2(0.0, mid.y.min(spring + hw * 0.4));
            base.iter()
                .zip(&run)
                .map(|(p, &s)| {
                    let t = s / total * lobes;
                    let f = (PI * t).sin().abs(); // 0 at the cusps, 1 at the middle of a lobe
                    let into = (mid - *p).normalize_or(DVec2::NEG_Y);
                    // round lobes bulge out; cusps point in
                    *p + into * (span * depth * (1.0 - f.powf(0.5)))
                })
                .collect()
        }
    }
}

/// The whole opening: threshold, jambs up to `spring` and the arch, counter-clockwise.
pub fn opening(span: f64, spring: f64, head: MoorishHead) -> Vec<DVec2> {
    let hw = span * 0.5;
    let mut out = vec![v2(-hw, 0.0), v2(hw, 0.0)];
    let line = arch_line(span, spring, head, 40);
    // the jamb meets the arch where the arch comes back to the width of the jamb
    out.push(v2(hw, spring));
    out.extend(
        line.iter()
            .copied()
            .filter(|p| p.y > spring + 1e-6 || p.x.abs() > hw - 1e-6),
    );
    out.push(v2(-hw, spring));
    out.dedup_by(|a, b| a.distance(*b) < 1e-6);
    out
}

/// A slab in the plane of a wall: `outer` (counter-clockwise) with `holes` cut through,
/// from `w = -thick / 2` to `thick / 2`. Front, back, edges and the reveals of the holes.
pub fn pierced(outer: &[DVec2], holes: &[Vec<DVec2>], thick: f64) -> PieceMesh {
    let mut b = Mb::default();
    let mut loops = vec![outer.to_vec()];
    loops.extend(holes.iter().map(|h| {
        let mut h = h.clone();
        if area(&h) > 0.0 {
            h.reverse();
        }
        h
    }));
    let tris = triangulate_region(&loops);
    let pts: Vec<DVec2> = loops.iter().flatten().copied().collect();
    for (z, n) in [(thick * 0.5, 1.0), (-thick * 0.5, -1.0)] {
        let ids: Vec<u32> = pts
            .iter()
            .map(|p| b.v(v3(p.x, p.y, z), v3(0.0, 0.0, n), *p, 0.0))
            .collect();
        for t in &tris {
            b.tri(t.map(|i| ids[i as usize]));
        }
    }
    for l in &loops {
        let k = l.len();
        let hole = area(l) < 0.0;
        for i in 0..k {
            let (p, q) = (l[i], l[(i + 1) % k]);
            let e = (q - p).normalize_or(DVec2::X);
            // outward for the outer loop, into the opening for a hole
            let o = v2(e.y, -e.x);
            let n = if hole { o } else { o };
            let len = p.distance(q);
            let ids = [
                b.v(
                    v3(p.x, p.y, thick * 0.5),
                    n.extend(0.0),
                    v2(0.0, thick),
                    0.6,
                ),
                b.v(
                    v3(q.x, q.y, thick * 0.5),
                    n.extend(0.0),
                    v2(len, thick),
                    0.6,
                ),
                b.v(v3(q.x, q.y, -thick * 0.5), n.extend(0.0), v2(len, 0.0), 0.6),
                b.v(v3(p.x, p.y, -thick * 0.5), n.extend(0.0), v2(0.0, 0.0), 0.6),
            ];
            b.quad(ids);
        }
    }
    b.m
}

fn area(p: &[DVec2]) -> f64 {
    (0..p.len())
        .map(|i| p[i].perp_dot(p[(i + 1) % p.len()]))
        .sum::<f64>()
        * 0.5
}

/// The band round an arch: from the springing on the right over the top to the left, `band`
/// wide, as an outline to give to [`pierced`].
pub fn arch_band(span: f64, spring: f64, head: MoorishHead, band: f64) -> Vec<DVec2> {
    let line = arch_line(span, spring, head, 48);
    let n = line.len();
    let normal = |i: usize| {
        let a = line[i.saturating_sub(1)];
        let c = line[(i + 1).min(n - 1)];
        let d = (c - a).normalize_or(DVec2::X);
        v2(d.y, -d.x) * -1.0
    };
    let mut out: Vec<DVec2> = line
        .iter()
        .enumerate()
        .map(|(i, p)| *p + normal(i) * band)
        .collect();
    out.extend(line.iter().rev().copied());
    if area(&out) < 0.0 {
        out.reverse();
    }
    out
}

/// The band round an arch as a closed solid `thick` deep (from `w = -thick / 2` to `thick / 2`),
/// built as a ribbon along the arch line, so it stays closed where the band folds into the cusps
/// of a lobed head.
pub fn arch_band_solid(
    span: f64,
    spring: f64,
    head: MoorishHead,
    band: f64,
    thick: f64,
) -> PieceMesh {
    let line = arch_line(span, spring, head, 48);
    let n = line.len();
    let normal = |i: usize| {
        let a = line[i.saturating_sub(1)];
        let c = line[(i + 1).min(n - 1)];
        let d = (c - a).normalize_or(DVec2::X);
        v2(-d.y, d.x)
    };
    // which side is out: away from the middle of the opening
    let mid = v2(0.0, spring * 0.5);
    let flip = if normal(n / 2).dot(line[n / 2] - mid) < 0.0 {
        -1.0
    } else {
        1.0
    };
    let outer: Vec<DVec2> = (0..n)
        .map(|i| line[i] + normal(i) * (band * flip))
        .collect();
    let mut b = Mb::default();
    let h = thick * 0.5;
    // corners: inner front, outer front, outer back, inner back
    let ring = |b: &mut Mb, i: usize| -> [u32; 4] {
        let (p, q) = (line[i], outer[i]);
        let nn = normal(i) * flip;
        [
            b.v(v3(p.x, p.y, h), DVec3::Z, p, 0.5),
            b.v(v3(q.x, q.y, h), DVec3::Z, q, 0.5),
            b.v(v3(q.x, q.y, -h), v3(nn.x, nn.y, 0.0), q, 0.5),
            b.v(v3(p.x, p.y, -h), v3(-nn.x, -nn.y, 0.0), p, 0.5),
        ]
    };
    let rings: Vec<[u32; 4]> = (0..n).map(|i| ring(&mut b, i)).collect();
    for w in rings.windows(2) {
        let (a, c) = (w[0], w[1]);
        for k in 0..4 {
            let j = (k + 1) % 4;
            b.quad([a[k], c[k], c[j], a[j]]);
        }
    }
    let (f, l) = (rings[0], rings[n - 1]);
    b.quad([f[3], f[2], f[1], f[0]]);
    b.quad([l[0], l[1], l[2], l[3]]);
    let mut m = b.m;
    crate::handmade_kit::outward(&mut m);
    m
}

/// Places a flat part drawn in a wall frame: `along` is the wall's direction (level), `at` the
/// point of the wall line at the threshold, the part's own `w = 0` on the wall line.
pub fn in_wall(
    m: &mut BuildingModel,
    mesh: PieceMesh,
    stuff: Stuff,
    at: DVec3,
    along: DVec3,
    off: f64,
) -> Option<u32> {
    let along = along.with_y(0.0).normalize_or(DVec3::X);
    let out = along.cross(DVec3::Y); // the wall's front: to the right of `along` seen from above
    let turn = DMat3::from_cols(along, DVec3::Y, out);
    let s = m.shape(mesh, stuff);
    Some(m.place(s, at + out * off, turn, DVec3::ONE))
}

/// A stepped merlon `w` wide and `h` high, `steps` steps up to a point, `thick` deep, standing on
/// up = 0.
pub fn merlon(w: f64, h: f64, steps: u32, thick: f64) -> PieceMesh {
    let steps = steps.max(1);
    let body = h * 0.45;
    let mut right = vec![v2(w * 0.5, 0.0), v2(w * 0.5, body)];
    for k in 0..steps {
        let x = w * 0.5 * (1.0 - (k + 1) as f64 / (steps + 1) as f64);
        let y = body + (h - body) * (k + 1) as f64 / (steps + 1) as f64;
        right.push(v2(right.last().unwrap().x, y));
        right.push(v2(x, y));
    }
    let mut out = right.clone();
    out.push(v2(0.0, h));
    out.extend(right.iter().rev().map(|p| v2(-p.x, p.y)));
    out.dedup_by(|a, b| a.distance(*b) < 1e-9);
    let mut o = out;
    if area(&o) < 0.0 {
        o.reverse();
    }
    pierced(&o, &[], thick)
}

/// One cell of a muqarnas tier: a concave niche from the ring of radius `r0` at `y0` to `r1` at
/// `y1`, `angle` wide, centred on +X, its lower edge drawn up into a pointed arch.
pub fn muqarnas_cell(r0: f64, r1: f64, y0: f64, y1: f64, angle: f64, thick: f64) -> PieceMesh {
    let (ns, nt) = (8, 6);
    let rows: Vec<Vec<DVec3>> = (0..=nt)
        .map(|it| {
            let t = it as f64 / nt as f64;
            (0..=ns)
                .map(|is| {
                    let s = is as f64 / ns as f64;
                    let a = (s - 0.5) * angle;
                    // the lower edge rises to a point in the middle of the cell
                    let lift = (1.0 - (2.0 * s - 1.0).abs()).powf(0.8) * 0.5;
                    let y_low = y0 + (y1 - y0) * lift;
                    let y = y_low + (y1 - y_low) * t;
                    // concave: hollow as a quarter round from the outer ring to the inner one
                    let k = 1.0 - (t * PI * 0.5).cos();
                    let r = r0 + (r1 - r0) * (0.15 * t + 0.85 * k);
                    // the cell is hollowed across too
                    let hollow = 1.0 + 0.07 * (1.0 - (2.0 * s - 1.0).powi(2)) * (1.0 - t);
                    v3(a.cos() * r * hollow, y, a.sin() * r * hollow)
                })
                .collect()
        })
        .collect();
    slab(&rows, thick)
}

/// A muqarnas vault over a ring: `tiers` rows of cells from `radius` at `base` up to a small
/// star at `base + height`. Each tier has fewer cells and is turned half a cell from the one
/// below, so every cell sits on the points of two below. Returns the ids of the pieces.
#[allow(clippy::too_many_arguments)]
pub fn muqarnas_vault(
    m: &mut BuildingModel,
    center: DVec3,
    radius: f64,
    height: f64,
    tiers: u32,
    cells: u32,
    stuff: Stuff,
) -> Vec<u32> {
    let tiers = tiers.max(2);
    let mut ids = Vec::new();
    let mut n = cells.max(6) as f64;
    for k in 0..tiers {
        let (t0, t1) = (k as f64 / tiers as f64, (k + 1) as f64 / tiers as f64);
        // radius falls faster near the top, like a dome
        let rr = |t: f64| radius * (1.0 - t * t).sqrt().max(0.12);
        let (r0, r1) = (rr(t0 * 0.92), rr(t1 * 0.92));
        let (y0, y1) = (center.y + height * t0, center.y + height * t1);
        let count = n.round() as usize;
        let angle = TAU / count as f64;
        let shape = m.shape(
            muqarnas_cell(r0, r1, 0.0, y1 - y0, angle * 1.02, 0.03),
            stuff,
        );
        for c in 0..count {
            let a = angle * (c as f64 + if k % 2 == 1 { 0.5 } else { 0.0 });
            ids.push(m.place(
                shape,
                v3(center.x, y0, center.z),
                DMat3::from_rotation_y(-a),
                DVec3::ONE,
            ));
        }
        n = (n * 0.82).max(6.0);
    }
    // the star at the top
    let top = radius * 0.12 + 0.05;
    // from the axis out along its flat foot, so the turned cap is closed
    let cap: Vec<DVec2> = std::iter::once(v2(0.0, 0.0))
        .chain((0..=6).map(|i| {
            let a = PI * 0.5 * i as f64 / 6.0;
            v2(top * a.cos(), height * 0.04 * a.sin())
        }))
        .collect();
    let mut cap_mesh = crate::classical::turned(&cap, 16);
    for v in &mut cap_mesh.vertices {
        v.pos[1] += (center.y + height) as f32;
        v.pos[0] += center.x as f32;
        v.pos[2] += center.z as f32;
    }
    if let Some(id) = m.once(cap_mesh, stuff) {
        ids.push(id);
    }
    ids
}

/// A straight muqarnas cornice `length` long along +X: `tiers` rows of cells stepping out by
/// `out` each, cell width `cell`. Its back is on z = 0, it hangs out towards +Z, base at y = 0.
pub fn muqarnas_cornice(
    m: &mut BuildingModel,
    at: DVec3,
    along: DVec3,
    length: f64,
    tiers: u32,
    cell: f64,
    out: f64,
    stuff: Stuff,
) -> Vec<u32> {
    let along = along.with_y(0.0).normalize_or(DVec3::X);
    let front = along.cross(DVec3::Y); // to the right of `along` seen from above: out of the wall
    let turn = DMat3::from_cols(along, DVec3::Y, front);
    let mut ids = Vec::new();
    let h = cell * 0.8;
    for k in 0..tiers {
        let n = (length / cell).floor().max(1.0) as usize;
        // a straight cell: a niche from the wall face at `k * out` to `(k + 1) * out`
        let rows: Vec<Vec<DVec3>> = (0..=5)
            .map(|it| {
                let t = it as f64 / 5.0;
                (0..=6)
                    .map(|is| {
                        let s = is as f64 / 6.0;
                        let lift = (1.0 - (2.0 * s - 1.0).abs()).powf(0.8) * 0.5;
                        let y_low = h * lift;
                        let y = y_low + (h - y_low) * t;
                        let d = out * (1.0 - (t * PI * 0.5).cos())
                            + 0.04 * (1.0 - (2.0 * s - 1.0).powi(2)) * (1.0 - t) * -1.0;
                        v3((s - 0.5) * cell, y, d)
                    })
                    .collect()
            })
            .collect();
        let shape = m.shape(slab(&rows, 0.025), stuff);
        let shift = if k % 2 == 1 { 0.5 } else { 0.0 };
        for c in 0..n {
            let x = (c as f64 + 0.5 + shift) * cell;
            if x > length - cell * 0.4 {
                continue;
            }
            let p = at + along * x + DVec3::Y * (h * k as f64) + front * (out * k as f64);
            ids.push(m.place(shape, p, turn, DVec3::ONE));
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn horseshoe_closes_in_and_lobes_cut_in() {
        let span = 2.0;
        let line = arch_line(span, 3.0, MoorishHead::ROUND, 40);
        let widest = line.iter().map(|p| p.x.abs()).fold(0.0, f64::max);
        assert!(widest > 1.1 && widest < 1.2, "{widest}");
        let top = line.iter().map(|p| p.y).fold(0.0, f64::max);
        assert!(top > 3.0 + 1.15 && top < 3.0 + 1.8, "{top}");
        let pointed = arch_line(span, 3.0, MoorishHead::ALMOHAD, 40);
        let apex = pointed
            .iter()
            .copied()
            .max_by(|a, b| a.y.total_cmp(&b.y))
            .unwrap();
        assert!(apex.x.abs() < 1e-6);
        let lobed = arch_line(span, 3.0, MoorishHead::LOBED, 120);
        assert!(lobed.iter().map(|p| p.y).fold(0.0, f64::max) < apex.y + 1e-9);
        let o = opening(span, 3.0, MoorishHead::ROUND);
        assert!(area(&o) > 0.0);
        let wall = pierced(
            &[v2(-2.0, 0.0), v2(2.0, 0.0), v2(2.0, 6.0), v2(-2.0, 6.0)],
            &[o],
            0.5,
        );
        assert!(!wall.indices.is_empty());
        let mut m = BuildingModel::default();
        let ids = muqarnas_vault(&mut m, DVec3::ZERO, 2.0, 1.6, 5, 16, Stuff::Plaster);
        assert!(ids.len() > 40);
        assert!(m.shapes.len() < 10);
        assert!(!merlon(0.6, 0.9, 3, 0.4).indices.is_empty());
    }
}
