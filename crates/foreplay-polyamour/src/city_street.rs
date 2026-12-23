// SPDX-License-Identifier: MPL-2.0
//! Parts that the ordinary street fronts of London, Paris and Berlin share
//! (`foreplay-polyamour::city_street`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Facades stand on `z = 0` and look along +Z, with `x` to the right seen from the street and Y up
//! from the pavement. Every function places separate pieces: a casement is a frame, two leaves,
//! glazing bars and panes; a moulding is cut into stones a mason could lift.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, lathe, plate, soft_box, tube};
use crate::classical::{Frame, run_profile};
use bevy_math::{DMat3, DVec2, DVec3};

pub(crate) fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
pub(crate) fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Small repeatable random numbers from a seed.
#[derive(Clone, Copy, Debug)]
pub struct Dice(pub u32);

impl Dice {
    pub fn next(&mut self) -> f64 {
        let x = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        self.0 = x;
        let h = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
        f64::from((h >> 22) ^ h) / f64::from(u32::MAX)
    }
    pub fn span(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
    /// Index below `n`.
    pub fn pick(&mut self, n: usize) -> usize {
        ((self.next() * n as f64) as usize).min(n.saturating_sub(1))
    }
}

/// Straight moulding along X from `x0` to `x1` at height `y`, standing on the facade plane `z`,
/// cut into stones about `stone` long. The profile is `(out, up)`.
pub fn moulding(
    m: &mut BuildingModel,
    profile: &[DVec2],
    x: [f64; 2],
    y: f64,
    z: f64,
    stone: f64,
    stuff: Stuff,
) {
    let len = x[1] - x[0];
    if len < 0.02 {
        return;
    }
    let n = (len / stone).round().max(1.0);
    let l = len / n;
    let f = |x: f64| Frame {
        at: v3(x, 0.0, 0.0),
        out: DVec3::Z,
        up: DVec3::Y,
    };
    let shape = m.shape(
        run_profile(profile, &[f(0.0005), f(l - 0.0005)], false),
        stuff,
    );
    for i in 0..n as usize {
        m.stand(shape, v3(x[0] + l * i as f64, y, z), 0.0);
    }
}

/// Parts of a French casement window filling an opening `w` by `h`, standing on its sill line at
/// the origin and set `back` into the wall (negative `z`). Two leaves of `rows` panes each, a fixed
/// transom light over them when the opening is tall.
pub fn casement(w: f64, h: f64, rows: u32, back: f64) -> Vec<(Stuff, PieceMesh)> {
    let (mut wood, mut glass) = (PieceMesh::default(), PieceMesh::default());
    let (fr, z0, z1) = (0.06, back - 0.07, back);
    let bx = |a: DVec3, b: DVec3| soft_box(a, b, 0.004);
    // frame
    join(
        &mut wood,
        &bx(v3(-w * 0.5, 0.0, z0), v3(-w * 0.5 + fr, h, z1)),
    );
    join(
        &mut wood,
        &bx(v3(w * 0.5 - fr, 0.0, z0), v3(w * 0.5, h, z1)),
    );
    join(
        &mut wood,
        &bx(v3(-w * 0.5 + fr, h - fr, z0), v3(w * 0.5 - fr, h, z1)),
    );
    join(
        &mut wood,
        &bx(
            v3(-w * 0.5 + fr, 0.0, z0 - 0.01),
            v3(w * 0.5 - fr, 0.05, z1 + 0.01),
        ),
    );
    let transom = if h > 2.2 {
        (h * 0.18).clamp(0.4, 0.7)
    } else {
        0.0
    };
    let top = h - fr - transom;
    if transom > 0.0 {
        join(
            &mut wood,
            &bx(
                v3(-w * 0.5 + fr, top - 0.03, z0 - 0.01),
                v3(w * 0.5 - fr, top + 0.04, z1 + 0.01),
            ),
        );
        join(
            &mut glass,
            &bx(
                v3(-w * 0.5 + fr, top + 0.04, z0 + 0.03),
                v3(w * 0.5 - fr, h - fr, z0 + 0.036),
            ),
        );
        join(
            &mut wood,
            &bx(
                v3(-0.016, top + 0.04, z0 + 0.02),
                v3(0.016, h - fr, z0 + 0.05),
            ),
        );
    }
    // two leaves, slightly proud of the frame, meeting on a moulded central post
    let (lw, st, rail) = ((w - 2.0 * fr) * 0.5, 0.055, 0.075);
    for side in [-1.0, 1.0] {
        let (xa, xb) = if side < 0.0 {
            (-w * 0.5 + fr, 0.0)
        } else {
            (0.0, w * 0.5 - fr)
        };
        let (ya, yb) = (0.05, top - 0.03);
        let zl = [z0 + 0.01, z0 + 0.055];
        join(&mut wood, &bx(v3(xa, ya, zl[0]), v3(xa + st, yb, zl[1])));
        join(&mut wood, &bx(v3(xb - st, ya, zl[0]), v3(xb, yb, zl[1])));
        // bottom rail with a small panel, top rail
        let panel = if h > 1.8 { 0.32 } else { 0.0 };
        join(
            &mut wood,
            &bx(
                v3(xa + st, ya, zl[0]),
                v3(xb - st, ya + rail + panel, zl[1] - 0.012),
            ),
        );
        join(
            &mut wood,
            &bx(v3(xa + st, yb - rail * 0.8, zl[0]), v3(xb - st, yb, zl[1])),
        );
        let (gy0, gy1) = (ya + rail + panel, yb - rail * 0.8);
        let n = rows.max(1);
        for k in 1..n {
            let y = gy0 + (gy1 - gy0) * f64::from(k) / f64::from(n);
            join(
                &mut wood,
                &bx(
                    v3(xa + st, y - 0.014, zl[0] + 0.008),
                    v3(xb - st, y + 0.014, zl[1] - 0.008),
                ),
            );
        }
        join(
            &mut glass,
            &bx(
                v3(xa + st, gy0, zl[0] + 0.02),
                v3(xb - st, gy1, zl[0] + 0.026),
            ),
        );
        let _ = lw;
    }
    join(
        &mut wood,
        &bx(
            v3(-0.022, 0.05, z0 + 0.05),
            v3(0.022, top - 0.03, z0 + 0.075),
        ),
    );
    vec![(Stuff::PaintedWood, wood), (Stuff::Glass, glass)]
}

/// Shapes of one kind of window, ready to place many times.
#[derive(Clone, Debug, Default)]
pub struct Kit(pub Vec<(u32, DVec3)>);

impl Kit {
    pub fn add(&mut self, m: &mut BuildingModel, parts: Vec<(Stuff, PieceMesh)>, at: DVec3) {
        for (s, p) in parts {
            if !p.indices.is_empty() {
                self.0.push((m.shape(p, s), at));
            }
        }
    }
    /// Places the parts at `at` on a facade that looks along +Z; none of them bears load.
    pub fn put(&self, m: &mut BuildingModel, at: DVec3) {
        let b = m.bears;
        m.bears = false;
        for &(s, o) in &self.0 {
            m.place(s, at + o, DMat3::IDENTITY, DVec3::ONE);
        }
        m.bears = b;
    }
}

/// Chimney pot of fired clay, `h` high, standing on its foot at the origin.
pub fn chimney_pot(h: f64, r: f64) -> PieceMesh {
    let p = [
        v2(r * 1.05, 0.0),
        v2(r * 1.05, h * 0.08),
        v2(r * 0.88, h * 0.12),
        v2(r * 0.80, h * 0.70),
        v2(r * 0.86, h * 0.86),
        v2(r * 0.94, h * 0.90),
        v2(r * 0.94, h * 0.97),
        v2(r * 0.70, h),
        v2(r * 0.66, h * 0.9),
    ];
    lathe(&p, DVec3::ZERO, 14)
}

/// Rail of round bars between posts, with a flat handrail: a plain iron railing panel from
/// `x = 0` to `len`.
pub fn bar_railing(len: f64, h: f64, pitch: f64) -> PieceMesh {
    let mut m = soft_box(v3(0.0, h - 0.035, -0.022), v3(len, h, 0.022), 0.006);
    join(
        &mut m,
        &soft_box(v3(0.0, 0.04, -0.012), v3(len, 0.07, 0.012), 0.003),
    );
    let n = (len / pitch).round().max(1.0) as usize;
    for i in 0..=n {
        let x = len * i as f64 / n as f64;
        join(
            &mut m,
            &tube(&[v3(x, 0.0, 0.0), v3(x, h - 0.035, 0.0)], 0.008, 6),
        );
    }
    m
}

/// Shop front glass with a painted timber frame (`Stuff::Timber`) filling `w` by `h` set `back` into the wall: a stall
/// riser, two big lights and a fascia board on top.
pub fn shop_front(w: f64, h: f64, back: f64) -> Vec<(Stuff, PieceMesh)> {
    let (mut wood, mut glass) = (PieceMesh::default(), PieceMesh::default());
    let z = back;
    let bx = |a: DVec3, b: DVec3| soft_box(a, b, 0.006);
    join(
        &mut wood,
        &bx(v3(-w * 0.5, 0.0, z - 0.12), v3(w * 0.5, 0.55, z)),
    );
    join(
        &mut wood,
        &bx(v3(-w * 0.5, h - 0.5, z - 0.12), v3(w * 0.5, h, z + 0.02)),
    );
    join(
        &mut wood,
        &bx(v3(-w * 0.5, 0.55, z - 0.1), v3(-w * 0.5 + 0.09, h - 0.5, z)),
    );
    join(
        &mut wood,
        &bx(v3(w * 0.5 - 0.09, 0.55, z - 0.1), v3(w * 0.5, h - 0.5, z)),
    );
    join(
        &mut wood,
        &bx(v3(-0.04, 0.55, z - 0.1), v3(0.04, h - 0.5, z)),
    );
    join(
        &mut wood,
        &bx(
            v3(-w * 0.5 + 0.09, h - 0.95, z - 0.1),
            v3(w * 0.5 - 0.09, h - 0.9, z),
        ),
    );
    join(
        &mut glass,
        &bx(
            v3(-w * 0.5 + 0.09, 0.55, z - 0.07),
            v3(w * 0.5 - 0.09, h - 0.5, z - 0.064),
        ),
    );
    vec![(Stuff::Timber, wood), (Stuff::Glass, glass)]
}

/// Flat outline in the XY plane turned into a slab `t` thick behind `z = 0`.
pub fn slab(outline: &[DVec2], t: f64, bevel: f64) -> PieceMesh {
    plate(outline, -t, 0.0, bevel)
}

/// How a slope is covered: pieces `width` across and `length` down the slope, laid in courses
/// `gauge` apart (a whole sheet when `gauge` is 0), with a standing seam on one edge when `seam`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cover {
    pub width: f64,
    pub length: f64,
    pub gauge: f64,
    pub thick: f64,
    pub seam: bool,
    pub stuff: Stuff,
}

/// Zinc in long sheets with standing seams, as on Paris roofs.
pub const ZINC: Cover = Cover {
    width: 0.55,
    length: 0.0,
    gauge: 0.0,
    thick: 0.008,
    seam: true,
    stuff: Stuff::Zinc,
};
/// Natural slates in courses.
pub const SLATES: Cover = Cover {
    width: 0.30,
    length: 0.50,
    gauge: 0.21,
    thick: 0.008,
    seam: false,
    stuff: Stuff::Slate,
};
/// Plain clay tiles in courses.
pub const TILES: Cover = Cover {
    width: 0.18,
    length: 0.38,
    gauge: 0.15,
    thick: 0.014,
    seam: false,
    stuff: Stuff::Terracotta,
};

/// Covers a plane slope from `a` to `b` (z, y in section; up the slope) between `x[0]` and `x[1]`,
/// leaving out the stretches `gaps` (x from, x to, up to y) for dormers. `back` slopes face -Z.
pub fn sheets(
    m: &mut BuildingModel,
    x: [f64; 2],
    a: DVec2,
    b: DVec2,
    gaps: &[(f64, f64, f64)],
    back: bool,
    c: &Cover,
) {
    let n = ((x[1] - x[0]) / c.width).round().max(1.0);
    let w = (x[1] - x[0]) / n;
    let d = b - a;
    let len = d.length();
    let up = v3(0.0, d.y, d.x).normalize();
    let normal = DVec3::X.cross(up).normalize();
    let normal = if normal.y < 0.0 { -normal } else { normal };
    let along = if back { DVec3::NEG_X } else { DVec3::X };
    let turn = DMat3::from_cols(along, up, normal);
    let mut cache: Vec<(i64, u32)> = Vec::new();
    let mut shape = |m: &mut BuildingModel, l: f64| -> u32 {
        let k = (l * 1000.0).round() as i64;
        if let Some(s) = cache.iter().find(|s| s.0 == k) {
            return s.1;
        }
        let mut mesh = soft_box(
            v3(0.002, 0.0, -c.thick),
            v3(w - 0.002, l, 0.0),
            (c.thick * 0.3).min(0.003),
        );
        if c.seam {
            join(
                &mut mesh,
                &soft_box(v3(w - 0.012, 0.0, 0.0), v3(w + 0.002, l, 0.03), 0.004),
            );
        }
        let id = m.shape(mesh, c.stuff);
        cache.push((k, id));
        id
    };
    let at = |x: f64, t: f64, lift: f64| {
        let q = a + d * t;
        let xx = if back { x + w } else { x };
        v3(xx, q.y, q.x) + normal * lift
    };
    let b0 = m.bears;
    m.bears = false;
    for i in 0..n as usize {
        let x0 = x[0] + w * i as f64;
        let top = gaps
            .iter()
            .find(|g| x0 + w > g.0 + 0.01 && x0 < g.1 - 0.01)
            .map(|g| g.2);
        // stretches of the slope to cover: below the dormer and above it
        let spans: Vec<(f64, f64)> = match top {
            None => vec![(0.0, 1.0)],
            Some(y) => {
                let t = ((y - a.y) / d.y).clamp(0.0, 1.0);
                vec![(0.0, (0.35 / len).min(t)), (t, 1.0)]
            }
        };
        for (t0, t1) in spans {
            if t1 - t0 < 1e-3 {
                continue;
            }
            if c.gauge <= 0.0 {
                let s = shape(m, len * (t1 - t0));
                m.place(s, at(x0, t0, 0.0), turn, DVec3::ONE);
            } else {
                // courses from the bottom, each lapping the one below; every second one shifted
                let span = len * (t1 - t0);
                let rows = (span / c.gauge).ceil().max(1.0) as usize;
                let s = shape(m, c.length.min(span + 0.05));
                for r in 0..rows {
                    let t = t0 + (r as f64 * c.gauge) / len;
                    let shift = if r % 2 == 1 { w * 0.5 } else { 0.0 };
                    let lift = c.thick * 0.6 * (r % 2) as f64;
                    if shift > 0.0 && i + 1 == n as usize {
                        continue;
                    }
                    m.place(s, at(x0 + shift, t, lift), turn, DVec3::ONE);
                }
            }
        }
    }
    m.bears = b0;
}

/// A box laid as bays no more than `most` metres across in x and z, each its own piece, so that a
/// floor or a slab breaks by the bay as a real one does.
#[allow(clippy::too_many_arguments)]
pub fn bays(m: &mut BuildingModel, lo: DVec3, hi: DVec3, bevel: f64, stuff: Stuff, most: f64) {
    let nx = ((hi.x - lo.x) / most).ceil().max(1.0) as usize;
    let nz = ((hi.z - lo.z) / most).ceil().max(1.0) as usize;
    let (dx, dz) = ((hi.x - lo.x) / nx as f64, (hi.z - lo.z) / nz as f64);
    for i in 0..nx {
        for j in 0..nz {
            let a = DVec3::new(lo.x + dx * i as f64, lo.y, lo.z + dz * j as f64);
            m.block(a, DVec3::new(a.x + dx, hi.y, a.z + dz), bevel, stuff);
        }
    }
}

/// The near versions for breaking of the London, Paris and Berlin landmarks, by landmark id: every
/// part its own closed piece (`crate::take_apart`). Glazing bars of one roof slope stay one sash and
/// a course of slates one strip, which keeps the biggest under 60,000 pieces.
pub const PIECES: &[(&str, fn() -> Result<BuildingModel, String>)] = &[
    ("elizabeth_tower", || {
        near(
            crate::city_london::elizabeth_tower(&Default::default()),
            |_| false,
        )
    }),
    ("tower_bridge", || {
        near_braced(
            crate::city_tower_bridge::tower_bridge(&Default::default()),
            |s| s == Stuff::Slate,
        )
    }),
    ("crystal_palace", || {
        near_braced(
            crate::city_crystal_palace::crystal_palace(&Default::default()),
            |s| s == Stuff::PaintedWood,
        )
    }),
    ("haussmann_row", || {
        near(
            crate::city_paris::haussmann_row(&Default::default()),
            |_| false,
        )
    }),
    ("eiffel_tower", || {
        crate::city_eiffel::eiffel_tower_pieces(&Default::default()).map_err(|e| e.to_string())
    }),
    ("arc_de_triomphe", || {
        near(
            crate::city_arc::arc_de_triomphe(&Default::default()),
            |_| false,
        )
    }),
    ("brandenburg_gate", || {
        near(
            crate::city_berlin::brandenburg_gate(&Default::default()),
            |_| false,
        )
    }),
    ("reichstag", || {
        near(
            crate::city_reichstag::reichstag(&Default::default()),
            |_| false,
        )
    }),
];

/// For iron lattices: the lacing hangs on the main members (`take_apart::apart_with`).
fn near_braced(
    m: Result<BuildingModel, crate::classical::ClassicalError>,
    glued: fn(Stuff) -> bool,
) -> Result<BuildingModel, String> {
    m.map(|m| crate::take_apart::apart_with(&m, glued, 0.6))
        .map_err(|e| e.to_string())
}

fn near(
    m: Result<BuildingModel, crate::classical::ClassicalError>,
    glued: fn(Stuff) -> bool,
) -> Result<BuildingModel, String> {
    m.map(|m| crate::take_apart::apart_but(&m, glued))
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod near_versions {
    use super::*;

    #[test]
    fn every_landmark_comes_apart_into_closed_pieces() {
        for (id, build) in PIECES {
            let m = build().unwrap();
            assert!(m.pieces.len() <= 60_000, "{id}: {} pieces", m.pieces.len());
            let open = m
                .shapes
                .iter()
                .filter(|s| crate::take_apart::solid_fault(&s.lods[0].mesh).open_edges > 0)
                .count();
            assert!(
                open * 50 <= m.shapes.len(),
                "{id}: {open} of {} shapes open",
                m.shapes.len()
            );
        }
    }

    /// What the shared demolition check still finds in each near version.
    #[test]
    #[ignore = "report: cargo test --release -p foreplay-polyamour demolish_report -- --ignored --nocapture"]
    fn demolish_report() {
        for (id, build) in PIECES {
            let m = build().unwrap();
            match crate::demolish::demolishable(&m) {
                Ok(_) => println!("{id}: demolishable"),
                Err(e) => println!("{id}:\n    {}", e.replace('\n', "\n    ")),
            }
            for i in crate::demolish::Findings::of(&m).lumps {
                let p = &m.pieces[i as usize];
                let s = &m.shapes[p.shape as usize];
                println!(
                    "    lump {i}: {:?} {:?} at {:?}",
                    s.stuff,
                    s.hi - s.lo,
                    [p.m[0][3], p.m[1][3], p.m[2][3]]
                );
            }
        }
    }
}
