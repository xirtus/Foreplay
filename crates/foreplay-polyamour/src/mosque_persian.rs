// SPDX-License-Identifier: MPL-2.0
//! The Shah Mosque (Imam Mosque) in Isfahan, inside and out (`foreplay-polyamour::mosque_persian`).
//!
//! Licensed under `MPL-2.0`.
//!
//! The middle of the great dome is the origin, the court lies towards +Z and the prayer wall towards
//! -Z, the floor is Y = 0. Four iwans look into the court between two storeys of arches. Behind the
//! southern one stands the domed prayer hall between two halls of eight small domes; behind the
//! northern one a round-domed vestibule turns the way by 45 degrees to the portal on the square.
//!
//! Published measures: dome 25 m wide inside, inner shell 38 m and outer shell 52 m high, portal
//! 27.5 m with minarets of 33.5 m, block of about 100 x 130 m (en.wikipedia.org/wiki/Imam_Mosque),
//! court about 50 x 67 m (archnet.org/sites/1622). The minarets are taken as shafts that start on
//! the shoulders of the portal. Heights in between are our own reading of the building. Ornament is
//! our own; the only word written is "Allah", in square Kufic.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{sweep, tube};
use crate::mosque_kit::*;
use crate::mosque_ottoman::{
    around, eave, facing, frame_line, gate_line, plan_rect, plan_ring, round_cornice, with_tint,
};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShahMosqueSpec {
    /// Inner width of the great dome.
    pub dome: f64,
    /// Crown of the inner and of the outer shell over the floor.
    pub height: [f64; 2],
    /// Court, across and deep.
    pub court: DVec2,
    /// Height of the portal, and length of its minarets.
    pub portal: [f64; 2],
    /// Width of the whole block.
    pub width: f64,
    /// Turn of the portal against the mosque, in degrees.
    pub turn: f64,
}

impl Default for ShahMosqueSpec {
    fn default() -> Self {
        Self {
            dome: 25.0,
            height: [38.0, 52.0],
            court: v2(50.0, 67.0),
            portal: [27.5, 33.5],
            width: 100.0,
            turn: 45.0,
        }
    }
}

const HEAD: Head = Head::SAFAVID;
const TILE: Stuff = Stuff::GlazedTile;

struct Build {
    m: BuildingModel,
    /// Scales against the real building, across and up.
    u: f64,
    k: f64,
    /// Radius of the inner dome, and where the court begins.
    r: f64,
    z0: f64,
    /// Roof of the two-storey ranges.
    roof: f64,
}

/// A frame of tiled bands with an arch in it.
#[derive(Clone, Copy)]
struct Gate {
    w: f64,
    h: f64,
    span: f64,
    spring: f64,
    thick: f64,
    /// Ornament of the spandrels.
    field: f32,
}

pub fn shah_mosque(s: &ShahMosqueSpec) -> Result<BuildingModel, String> {
    let (u, k) = (s.dome / 25.0, s.height[1] / 52.0);
    let ok = s.dome > 8.0
        && s.height[0] > 24.6 * k + 0.6 * s.dome * 0.5
        && s.height[0] < s.height[1]
        && s.court.min_element() > 30.0 * u
        && s.portal[0] > 15.0 * k
        && s.portal[1] > 10.0 * k
        && s.width > s.court.x + 24.0 * u;
    if !ok {
        return Err("a mosque of these sizes cannot stand".into());
    }
    let r = s.dome * 0.5;
    let mut b = Build {
        m: BuildingModel {
            bears: true,
            ..Default::default()
        },
        u,
        k,
        r,
        z0: r + 14.0 * u,
        roof: 12.6 * k,
    };
    b.chamber(s);
    b.dome(s);
    b.court(s);
    b.halls(s);
    b.entrance(s);
    let h = v2(s.width * 0.5, 0.0);
    b.m.storeys.push(Storey {
        outline: plan_rect(v2(-h.x, -r - 5.0 * u), v2(h.x, b.z0 + s.court.y + 14.0 * u)),
        holes: vec![plan_rect(
            v2(-s.court.x * 0.5, b.z0),
            v2(s.court.x * 0.5, b.z0 + s.court.y),
        )],
        elevation: 0.0,
        height: b.roof,
    });
    crate::mosque_kit::unload_skins(&mut b.m);
    Ok(b.m)
}

/// Honey-coloured alabaster at the foot of the walls.
const HONEY: f32 = 2.0;

/// Flat field of tiles, `d` proud of the face.
fn field(m: &mut BuildingModel, f: &Face, line: &[DVec2], tint: f32, d: f64, mid: DVec2) {
    with_tint(m, tint, |m| {
        f.put(m, pierced(line, &[], -0.05, d, mid), TILE)
    });
}
/// Raised border of tiles along a line, inside of a path that runs clockwise.
fn border(
    m: &mut BuildingModel,
    f: &Face,
    path: &[DVec2],
    w: f64,
    d: f64,
    tint: f32,
    closed: bool,
) {
    with_tint(m, tint, |m| {
        f.put(m, moulding(path, &band(w, d), closed), TILE)
    });
}
/// Panel with a border round it.
fn panel(m: &mut BuildingModel, f: &Face, lo: DVec2, hi: DVec2, tint: f32, edge: f32, w: f64) {
    let line = rect(lo, hi);
    field(m, f, &line, tint, 0.03, (lo + hi) * 0.5);
    let path: Vec<DVec2> = line.into_iter().rev().collect();
    border(m, &f.moved(0.0, 0.0, 0.03), &path, w, 0.05, edge, true);
}
/// Twisted rope of turquoise along a line on a face.
fn turquoise(m: &mut BuildingModel, f: &Face, line: &[DVec2], r: f64) {
    let p: Vec<DVec3> = line.iter().map(|p| f.point(p.x, p.y, r * 0.35)).collect();
    with_tint(m, glaze::PLAIN, |m| m.once(rope(&p, r, r * 6.5), TILE));
}
fn arch_line(span: f64, spring: f64, foot: f64) -> Vec<DVec2> {
    let mut p = vec![v2(span * 0.5, foot)];
    p.extend(HEAD.line(span, spring, 40));
    p.push(v2(-span * 0.5, foot));
    p.dedup_by(|a, b| a.distance(*b) < 1e-6);
    p
}

fn gate(m: &mut BuildingModel, f: &Face, g: &Gate) {
    let side = (g.w - g.span) * 0.5;
    // the wall in brick, its face in tiles
    f.put(
        m,
        pierced(
            &gate_line(g.w, g.h, g.span, g.spring, HEAD),
            &[],
            -g.thick,
            -0.10,
            DVec2::ZERO,
        ),
        Stuff::Brick,
    );
    with_tint(m, g.field, |m| {
        f.put(
            m,
            pierced(
                &gate_line(g.w, g.h, g.span, g.spring, HEAD),
                &[],
                -0.10,
                0.0,
                v2(0.0, g.spring),
            ),
            TILE,
        )
    });
    let mut e = 0.0;
    for (share, d, tint) in [
        (0.07, 0.10, glaze::BEADS),
        (0.40, 0.05, glaze::VINE),
        (0.07, 0.10, glaze::BEADS),
        (0.24, 0.04, glaze::VINE),
        (0.06, 0.08, glaze::BEADS),
    ] {
        let w = share * side;
        border(
            m,
            f,
            &frame_line(g.w, g.h, e),
            w * 0.985,
            d * (side / 3.0).clamp(0.4, 1.4),
            tint,
            false,
        );
        e += w;
    }
    // writing along the top, on a raised strip
    let (y, half) = (g.h - 0.07 * side, g.w * 0.5 - 0.47 * side);
    border(
        m,
        &f.moved(0.0, 0.0, 0.05 * (side / 3.0).clamp(0.4, 1.4)),
        &[v2(-half, y), v2(half, y)],
        0.394 * side,
        0.04,
        glaze::KUFIC,
        false,
    );
    lining(
        m,
        f,
        &arch_line(g.span, g.spring, 0.0),
        g.thick.min(0.5),
        glaze::STARS,
    );
    turquoise(m, f, &frame_line(g.w, g.h, 0.0), side * 0.035);
    let rope_r = side * 0.075;
    turquoise(m, f, &arch_line(g.span + rope_r, g.spring, 0.0), rope_r);
    if g.field == glaze::SCROLL_LIGHT {
        return;
    }
    // marble at the foot
    let foot = (g.spring * 0.19).min(2.3);
    for sx in [-1.0, 1.0] {
        let x = sx * (g.w + g.span) * 0.25;
        with_tint(m, HONEY, |m| {
            f.put(
                m,
                moved_slab(x, side * 1.01, foot, side * 0.05),
                Stuff::Marble,
            )
        });
    }
}
fn moved_slab(x: f64, w: f64, h: f64, d: f64) -> PieceMesh {
    pierced(
        &rect(v2(x - w * 0.5, 0.0), v2(x + w * 0.5, h)),
        &[],
        -0.05,
        0.12 + d * 0.3,
        v2(x, 0.0),
    )
}

/// Lining of an arch, `deep` into the wall behind the face.
fn lining(m: &mut BuildingModel, f: &Face, line: &[DVec2], deep: f64, tint: f32) {
    let k = line.len() - 1;
    let mut run = vec![0.0];
    line.windows(2)
        .for_each(|w| run.push(run[run.len() - 1] + w[0].distance(w[1])));
    let at = |x: f64, v: f64| {
        let i = ((x * k as f64).floor() as usize).min(k - 1);
        let p = line[i].lerp(line[i + 1], x * k as f64 - i as f64);
        // a little within the opening, so that it covers the wall
        f.point(
            p.x * 0.992,
            line[0].y + (p.y - line[0].y) * 0.996,
            -deep * v,
        )
    };
    let g = sheet(
        &at,
        k,
        1,
        &|x, v| {
            (
                v2(run[((x * k as f64).round() as usize).min(k)], v * deep),
                0.0,
            )
        },
        false,
    );
    let mid = f.point(
        0.0,
        line[0].y + (line[k / 2].y - line[0].y) * 0.5,
        -deep * 0.5,
    );
    with_tint(m, tint, |m| m.once(facing(g, mid), TILE));
}

/// Hollow behind an arch: tiled walls in bands, muqarnas above.
fn hollow(
    m: &mut BuildingModel,
    f: &Face,
    span: f64,
    spring: f64,
    deep: f64,
    tiers: u32,
    cells: u32,
) {
    let a = span * 0.5;
    let sq = |x: f64| x.signum() * x.abs().powf(0.72);
    let plan = |t: f64| v2(-a * sq((PI * t).cos()), -deep * sq((PI * t).sin()));
    let n = 32;
    let mut run = vec![0.0];
    for i in 0..n {
        let d = plan(f64::from(i) / f64::from(n)).distance(plan(f64::from(i + 1) / f64::from(n)));
        run.push(run[i as usize] + d);
    }
    let along =
        |t: f64| run[((t * f64::from(n)).round() as usize).min(n as usize)] - run[n as usize] * 0.5;
    let to = f.point(0.0, spring * 0.5, 0.0);
    let mut layer = |y0: f64, y1: f64, stuff: Stuff, tint: f32, edge: bool, out: f64| {
        let h = y1 - y0;
        let at = |t: f64, v: f64| {
            let p = plan(t);
            f.point(p.x * (1.0 - out / a), y0 + h * v, p.y * (1.0 - out / deep))
        };
        let g = sheet(
            &at,
            n as usize,
            1,
            &|t, v| {
                if edge {
                    (v2(along(t), (0.5 - v) * h), h * 0.5)
                } else {
                    (v2(along(t), y0 + h * v), 0.0)
                }
            },
            false,
        );
        with_tint(m, tint, |m| m.once(facing(g, to), stuff));
    };
    let s = (spring / 9.0).clamp(0.30, 1.3);
    let dado = (spring * 0.19).min(2.3);
    layer(0.0, dado, Stuff::Marble, HONEY, false, 0.04);
    layer(dado, dado + 0.5 * s, TILE, glaze::VINE, true, 0.02);
    let top = spring - 1.9 * s;
    layer(
        dado + 0.5 * s,
        top,
        TILE,
        if spring > 7.0 {
            glaze::TWELVE
        } else {
            glaze::STARS
        },
        false,
        0.0,
    );
    layer(top, top + 0.4 * s, TILE, glaze::BEADS, true, 0.03);
    layer(
        top + 0.4 * s,
        spring - 0.4 * s,
        TILE,
        glaze::KUFIC,
        true,
        0.02,
    );
    layer(
        spring - 0.4 * s,
        spring + 0.02,
        TILE,
        glaze::VINE,
        true,
        0.03,
    );
    half_vault(
        m,
        &f.moved(0.0, spring, 0.0),
        &HalfVault {
            span,
            deep,
            head: HEAD,
            tiers,
            cells,
            tint: glaze::CELL,
            stuff: TILE,
        },
    );
}

/// Doorway in the back of a hollow, or a blind one: panelled wood under a carved lattice.
fn door(m: &mut BuildingModel, f: &Face, w: f64, h: f64) {
    let sp = h - HEAD.rise(w);
    let t = w * 0.14;
    let mut o = gate_line(w + 2.0 * t, h + 2.2 * t, w, sp, HEAD);
    o.dedup_by(|a, b| a.distance(*b) < 1e-6);
    with_tint(m, glaze::SCROLL, |m| {
        f.put(m, pierced(&o, &[], -0.2, 0.10, v2(0.0, sp)), TILE)
    });
    border(
        m,
        &f.moved(0.0, 0.0, 0.10),
        &frame_line(w + 2.0 * t, h + 2.2 * t, 0.0),
        t * 0.6,
        0.05,
        glaze::VINE,
        false,
    );
    turquoise(
        m,
        &f.moved(0.0, 0.0, 0.10),
        &arch_line(w, sp, 0.0),
        t * 0.22,
    );
    // leaves with raised fields
    let line = HEAD.opening(w, sp, 20);
    f.put(
        m,
        pierced(&line, &[], -0.12, -0.02, DVec2::ZERO),
        Stuff::Timber,
    );
    for sx in [-1.0, 1.0] {
        for (y0, y1) in [(0.06, 0.40), (0.44, 0.60), (0.64, 0.97)] {
            let g = pierced(
                &rect(
                    v2(sx * w * 0.25 - w * 0.19, sp * y0),
                    v2(sx * w * 0.25 + w * 0.19, sp * y1),
                ),
                &[],
                -0.03,
                0.03,
                DVec2::ZERO,
            );
            f.put(m, g, Stuff::Timber);
        }
    }
    f.moved(0.0, sp * 0.5, 0.0)
        .put(m, turned_flat(w * 0.05), Stuff::Bronze);
}
fn turned_flat(r: f64) -> PieceMesh {
    let ring: Vec<DVec2> = (0..20)
        .map(|i| DVec2::from_angle(TAU * f64::from(i) / 20.0) * r)
        .collect();
    pierced(&ring, &[], -0.02, 0.06, DVec2::ZERO)
}

/// Band of tiles round the inside or outside of a round wall, with the uv of a border.
fn ring_band(r: f64, y: [f64; 2], inside: bool, edge: bool, a: [f64; 2]) -> PieceMesh {
    let h = y[1] - y[0];
    let s = if inside { -1.0 } else { 1.0 };
    let at = |x: f64, v: f64| around(a[0] + (a[1] - a[0]) * x) * r + DVec3::Y * (y[0] + h * v);
    let n = (64.0 * (a[1] - a[0]) / TAU).ceil() as usize;
    let g = sheet(
        &at,
        n,
        1,
        &|x, v| {
            let t = s * (a[0] + (a[1] - a[0]) * x) * r;
            if edge {
                (v2(t, (0.5 - v) * h), h * 0.5)
            } else {
                (v2(t, y[0] + h * v), 0.0)
            }
        },
        false,
    );
    let mid = (a[0] + a[1]) * 0.5;
    let full = a[1] - a[0] > PI;
    // outward or inward, judged by the first corner
    let v = &g.vertices[0];
    let o = around(a[0]);
    let outward = o.dot(DVec3::from(v.normal.map(f64::from))) > 0.0;
    if outward != inside {
        return g;
    }
    if full {
        turned_over(g)
    } else {
        facing(
            g,
            around(mid) * if inside { 0.0 } else { r * 9.0 } + DVec3::Y * y[0],
        )
    }
}
fn turned_over(mut g: PieceMesh) -> PieceMesh {
    g.vertices
        .iter_mut()
        .for_each(|v| v.normal = v.normal.map(|x| -x));
    g.indices
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .for_each(|t| t.swap(1, 2));
    g
}

/// Round tower in glazed brick with a gallery on muqarnas under a small roof.
fn minaret(m: &mut BuildingModel, at: DVec3, h: f64, r: f64) {
    let g = h * 0.80;
    let ch = r * 1.9;
    let full = [0.0, TAU];
    let tile = |m: &mut BuildingModel, r: f64, y0: f64, y1: f64, tint: f32, edge: bool| {
        with_tint(m, tint, |m| {
            let id = m.shape(ring_band(r, [y0, y1], false, edge, full), TILE);
            m.stand(id, at, 0.0);
        });
    };
    let b = r * 0.62;
    tile(m, r, 0.0, g - ch - 3.0 * b, glaze::ZIGZAG, false);
    tile(
        m,
        r * 1.03,
        g - ch - 3.0 * b,
        g - ch - b,
        glaze::KUFIC,
        true,
    );
    tile(
        m,
        r * 1.05,
        g - ch - b,
        g - ch - 0.6 * b,
        glaze::BEADS,
        true,
    );
    tile(m, r, g - ch - 0.6 * b, g - ch + 0.1, glaze::ZIGZAG, false);
    let wide = r * 1.75;
    with_tint(m, glaze::CELL, |m| {
        corbel(
            m,
            at + DVec3::Y * (g - ch),
            &Corbel {
                r0: r * 1.02,
                r1: wide,
                h: ch,
                tiers: 5,
                n: 18,
            },
            TILE,
        )
    });
    // floor, posts, rail and a flat roof of wood
    let ring = plan_ring(DVec3::ZERO, wide * 1.04, 24, 0.0);
    Face::floor(at + DVec3::Y * g, DVec3::NEG_Z).put(
        m,
        pierced(&ring, &[], 0.0, 0.22, DVec2::ZERO),
        Stuff::Timber,
    );
    let tall = h * 0.085;
    let n = 12u32;
    let step = TAU / f64::from(n);
    let rail = m.shape(
        lattice(
            2.0 * wide * (step * 0.5).tan() * 0.93,
            tall * 0.42,
            r * 0.17,
            r * 0.05,
            0.06,
        ),
        Stuff::Timber,
    );
    for i in 0..n {
        let o = around(step * f64::from(i));
        Face::wall(at + o * wide * 0.97 + DVec3::Y * (g + 0.22), o).set(m, rail);
        let p = at + around(step * (f64::from(i) + 0.5)) * wide * 0.98 + DVec3::Y * (g + 0.2);
        m.once(tube(&[p, p + DVec3::Y * tall], r * 0.045, 6), Stuff::Timber);
    }
    let y = g + tall + 0.2;
    Face::floor(at + DVec3::Y * y, DVec3::NEG_Z).put(
        m,
        pierced(
            &plan_ring(DVec3::ZERO, wide * 1.16, 24, 0.0),
            &[],
            0.0,
            0.16,
            DVec2::ZERO,
        ),
        Stuff::Timber,
    );
    with_tint(m, glaze::BEADS, |m| {
        let id = m.shape(
            ring_band(wide * 1.17, [y + 0.02, y + 0.42 * r], false, true, full),
            TILE,
        );
        m.stand(id, at, 0.0);
    });
    Face::floor(at + DVec3::Y * (y + 0.3 * r), DVec3::NEG_Z).put(
        m,
        pierced(
            &plan_ring(DVec3::ZERO, wide * 1.16, 24, 0.0),
            &[],
            0.0,
            0.08,
            DVec2::ZERO,
        ),
        Stuff::Brick,
    );
    // thinner shaft and its cap
    let (r2, top) = (r * 0.62, h * 0.955);
    tile(m, r2, g, top, glaze::ZIGZAG, false);
    tile(m, r2 * 1.07, top - r2 * 0.9, top, glaze::KUFIC, true);
    let line = DomeLine::Bulb {
        r: r2 * 1.12,
        foot: r2 * 1.02,
        rise: (h - top) * 0.80,
    };
    with_tint(m, glaze::PLAIN, |m| {
        let id = m.shape(shell(&line, full, 0.0, 0, false, [32, 16]), TILE);
        m.stand(id, at + DVec3::Y * top, 0.0);
    });
    finial(
        m,
        at + DVec3::Y * (top + line.height() - 0.05),
        (h - top) * 0.20 + 0.05,
        0.0,
    );
}

/// The mosque in under 60,000 closed pieces, for a building that is going to be hit.
pub fn shah_mosque_pieces(s: &ShahMosqueSpec) -> Result<BuildingModel, String> {
    Ok(crate::take_apart::cut(
        &shah_mosque(s)?,
        &crate::take_apart::Blocks::coarse(),
    ))
}

impl Build {
    /// Tiled square under the dome with its eight arches.
    fn chamber(&mut self, s: &ShahMosqueSpec) {
        let (u, k, r) = (self.u, self.k, self.r);
        let low = 12.0 * k;
        let t = 4.0 * u;
        let (span, spring) = (7.6 * u, 5.4 * k);
        for (i, out) in [DVec3::NEG_Z, DVec3::Z, DVec3::X, DVec3::NEG_X]
            .into_iter()
            .enumerate()
        {
            // seen from the hall
            let f = Face::wall(out * r, -out);
            if i == 0 {
                self.m.once(
                    crate::building_trim::soft_box(
                        v3(-r - t, 0.0, -r - t),
                        v3(r + t, low, -r - 1.7 * u),
                        0.05,
                    ),
                    Stuff::Brick,
                );
                let g = Gate {
                    w: 7.6 * u,
                    h: 10.6 * k,
                    span: 3.7 * u,
                    spring: 4.3 * k,
                    thick: 0.4,
                    field: glaze::SCROLL,
                };
                gate(&mut self.m, &f.moved(0.0, 0.0, 0.25), &g);
                hollow(
                    &mut self.m,
                    &f.moved(0.0, 0.0, 0.25),
                    g.span,
                    g.spring,
                    1.8 * u,
                    8,
                    15,
                );
                let hole = [
                    v2(-r, 0.0),
                    v2(-3.7 * u, 0.0),
                    v2(-3.7 * u, 10.5 * k),
                    v2(3.7 * u, 10.5 * k),
                    v2(3.7 * u, 0.0),
                    v2(r, 0.0),
                    v2(r, low),
                    v2(-r, low),
                ];
                self.m
                    .once(pierced_on(&f, &hole, -1.8 * u, -0.05), Stuff::Brick);
            } else {
                let (w, sp) = if i == 1 {
                    (10.5 * u, 5.0 * k)
                } else {
                    (span, spring)
                };
                let o = gate_line(2.0 * r, low, w, sp, HEAD);
                f.put(
                    &mut self.m,
                    pierced(&o, &[], -t, -0.05, DVec2::ZERO),
                    Stuff::Brick,
                );
                turquoise(&mut self.m, &f, &arch_line(w + 0.2, sp, 0.0), 0.16 * u);
                // lining of the way through
                let line = arch_line(w, sp, 0.0);
                lining(&mut self.m, &f, &line, t, glaze::STARS);
            }
            let w = if i == 0 {
                7.7 * u
            } else if i == 1 {
                10.7 * u
            } else {
                span + 0.2
            };
            let e = (2.0 * r - w) * 0.5;
            for sx in [-1.0, 1.0] {
                let mid = sx * (w + e) * 0.5;
                let g = f.moved(mid, 0.0, 0.0);
                with_tint(&mut self.m, HONEY, |m| {
                    m.once(
                        pierced_on(
                            &g,
                            &rect(v2(-e * 0.5, 0.0), v2(e * 0.5, 1.9 * k)),
                            -0.05,
                            0.06,
                        ),
                        Stuff::Marble,
                    )
                });
                let n = (e / (2.6 * u)).round().max(1.0);
                let pw = e / n;
                for j in 0..n as i32 {
                    let x = (f64::from(j) + 0.5) * pw - e * 0.5;
                    let g = g.moved(x, 0.0, 0.0);
                    panel(
                        &mut self.m,
                        &g,
                        v2(-pw * 0.5 + 0.05, 1.95 * k),
                        v2(pw * 0.5 - 0.05, 6.4 * k),
                        glaze::SCROLL,
                        glaze::VINE,
                        0.30 * u,
                    );
                    panel(
                        &mut self.m,
                        &g,
                        v2(-pw * 0.5 + 0.05, 6.5 * k),
                        v2(pw * 0.5 - 0.05, 10.55 * k),
                        if j % 2 == 0 {
                            glaze::TWELVE
                        } else {
                            glaze::STARS
                        },
                        glaze::VINE,
                        0.30 * u,
                    );
                }
            }
            // over the arch, and a band of writing round the hall
            if i > 0 {
                let sp = if i == 1 { 5.0 * k } else { spring };
                let crown = sp + HEAD.rise(w);
                if crown < 10.4 * k {
                    let mut o = arch_line(w + 0.3, sp, sp)
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>();
                    o.extend([
                        v2(w * 0.5 + 0.15, 10.55 * k),
                        v2(-w * 0.5 - 0.15, 10.55 * k),
                    ]);
                    field(&mut self.m, &f, &o, glaze::SCROLL, 0.03, v2(0.0, sp));
                }
            }
            border(
                &mut self.m,
                &f,
                &[v2(-r, low - 0.06), v2(r, low - 0.06)],
                1.28 * k,
                0.10,
                glaze::KUFIC,
                false,
            );
        }
        // eight arches: windows on the straight sides, muqarnas hoods over the corners
        let top = 20.6 * k;
        let side = 2.0 * r * (PI / 8.0).tan();
        for i in 0..8 {
            let a = PI * 0.25 * f64::from(i);
            let f = Face::wall(around(a) * r + DVec3::Y * low, -around(a));
            let span = side * 0.80;
            let spring = top - low - HEAD.rise(span) - 0.9 * k;
            let g = Gate {
                w: side,
                h: top - low,
                span,
                spring,
                thick: 0.5,
                field: glaze::SCROLL_LIGHT,
            };
            gate(&mut self.m, &f, &g);
            if i % 2 == 1 {
                half_vault(
                    &mut self.m,
                    &f.moved(0.0, spring, 0.0),
                    &HalfVault {
                        span,
                        deep: 4.2 * u,
                        head: HEAD,
                        tiers: 8,
                        cells: 17,
                        tint: glaze::CELL,
                        stuff: TILE,
                    },
                );
                // the corner below the hood
                let deep = r * (2f64.sqrt() - 1.0);
                for q in [-1.0, 1.0] {
                    let at =
                        |x: f64, v: f64| f.point(q * side * 0.5 * (1.0 - x), spring * v, -deep * x);
                    let g = sheet(
                        &at,
                        6,
                        1,
                        &|x, v| (v2(x * deep * 1.41, v * spring), 0.0),
                        false,
                    );
                    with_tint(&mut self.m, glaze::STARS, |m| {
                        m.once(facing(g, f.point(0.0, spring * 0.5, 1.0)), TILE)
                    });
                }
                self.m.once(
                    pierced_on(
                        &Face::floor(f.point(0.0, 0.0, 0.0), -around(a)),
                        &[v2(-side * 0.5, 0.0), v2(0.0, -deep), v2(side * 0.5, 0.0)],
                        -0.1,
                        0.0,
                    ),
                    Stuff::Marble,
                );
                let under = Face {
                    at: f.at - DVec3::Y * 0.1,
                    along: f.along,
                    up: f.out(),
                };
                with_tint(&mut self.m, glaze::TWELVE, |m| {
                    under.put(
                        m,
                        pierced(
                            &[v2(-side * 0.5, 0.0), v2(0.0, -deep), v2(side * 0.5, 0.0)],
                            &[],
                            -0.05,
                            0.03,
                            DVec2::ZERO,
                        ),
                        TILE,
                    )
                });
            } else {
                // two storeys of lattice windows
                let b = f.moved(0.0, 0.0, -0.9 * u);
                let line = HEAD.opening(span + 0.1, spring, 30);
                let win = HEAD.opening(2.1 * u, 2.6 * k, 16);
                let holes = [
                    moved(&win, v2(0.0, 1.0 * k)),
                    moved(&win, v2(-2.7 * u, 0.9 * k)),
                    moved(&win, v2(2.7 * u, 0.9 * k)),
                ];
                with_tint(&mut self.m, glaze::SCROLL, |m| {
                    b.put(m, pierced(&line, &holes, -0.4, 0.0, v2(0.0, spring)), TILE)
                });
                for (x, y) in [(0.0, 1.0), (-2.7, 0.9), (2.7, 0.9)] {
                    let c = b.moved(x * u, y * k, 0.0);
                    turquoise(&mut self.m, &c, &arch_line(2.1 * u, 2.6 * k, 0.0), 0.07 * u);
                    self.grille(&c.moved(0.0, 0.0, -0.25), 2.1 * u, 2.6 * k);
                }
                let line = arch_line(span, spring, 0.0);
                lining(&mut self.m, &f, &line, 0.9 * u, glaze::STARS);
                let sill = Face::floor(f.at, f.out());
                self.m.once(
                    pierced_on(
                        &sill,
                        &rect(
                            v2(-span * 0.5 - 0.02, -0.95 * u),
                            v2(span * 0.5 + 0.02, 0.06),
                        ),
                        -0.05,
                        0.05,
                    ),
                    Stuff::Marble,
                );
            }
        }
        // plate from eight sides to the round, then writing, windows and the painted shell
        let oct: Vec<DVec2> = plan_ring(DVec3::ZERO, (r + 0.6) / (PI / 8.0).cos(), 8, PI / 8.0);
        let round = plan_ring(DVec3::ZERO, r - 0.25, 64, 0.0);
        with_tint(&mut self.m, glaze::TWELVE, |m| {
            m.once(
                pierced_holes(
                    &Face::floor(DVec3::Y * top, DVec3::NEG_Z),
                    &oct,
                    &[round],
                    0.0,
                    0.3,
                ),
                TILE,
            )
        });
        let full = [0.0, TAU];
        for (y0, y1, rr, tint, edge) in [
            (top, top + 0.35 * k, r - 0.12, glaze::BEADS, true),
            (top + 0.35 * k, top + 1.75 * k, r - 0.05, glaze::KUFIC, true),
            (top + 1.75 * k, top + 2.05 * k, r - 0.12, glaze::BEADS, true),
        ] {
            with_tint(&mut self.m, tint, |m| {
                m.once(ring_band(rr, [y0, y1], true, edge, full), TILE)
            });
        }
        let (y0, y1) = (top + 2.05 * k, 25.0 * k);
        let n = 16u32;
        let step = TAU / f64::from(n);
        let w = 2.0 * (r + 0.9 * u) * (step * 0.5).tan();
        let (ww, sp) = (1.7 * u, 1.05 * k);
        let mut bay = Copies::new(|m| {
            let f = Face::wall(DVec3::NEG_Z * (r + 0.02), DVec3::Z);
            let o = moved(&HEAD.opening(ww, sp, 14), v2(0.0, 0.25 * k));
            with_tint(m, glaze::SCROLL, |m| {
                f.put(
                    m,
                    pierced(
                        &rect(v2(-w * 0.5, 0.0), v2(w * 0.5, y1 - y0)),
                        std::slice::from_ref(&o),
                        -0.9 * u,
                        0.0,
                        DVec2::ZERO,
                    ),
                    TILE,
                )
            });
            turquoise(
                m,
                &f.moved(0.0, 0.25 * k, 0.0),
                &arch_line(ww, sp, 0.0),
                0.07 * u,
            );
        });
        for i in 0..n {
            let a = step * f64::from(i);
            bay.put(&mut self.m, DVec3::Y * y0, a);
            let f = Face::wall(
                around(a) * (r + 0.4) + DVec3::Y * (y0 + 0.25 * k),
                -around(a),
            );
            self.grille(&f, ww, sp);
        }
        let line = DomeLine::Round {
            r: r + 0.02,
            rise: s.height[0] - y1,
        };
        with_tint(&mut self.m, glaze::SUNBURST, |m| {
            let id = m.shape(
                shell(&line, [-0.003, PI * 0.25 + 0.003], 0.0, 32, true, [16, 40]),
                TILE,
            );
            for i in 0..8 {
                m.stand(id, DVec3::Y * y1, PI * 0.25 * f64::from(i));
            }
        });
        // stone floor
        let c = 1.25 * u;
        let n = (r / c).ceil() as i32;
        for i in -n..n {
            for j in -n..(n + (14.0 * u / c) as i32) {
                let p = v3((f64::from(i) + 0.5) * c, 0.0, (f64::from(j) + 0.5) * c);
                self.m.block(
                    p + v3(-c * 0.5 + 0.004, -0.4, -c * 0.5 + 0.004),
                    p + v3(c * 0.5 - 0.004, 0.0, c * 0.5 - 0.004),
                    0.01,
                    Stuff::Paving,
                );
            }
        }
    }

    /// Lattice of glazed clay in a window, with light behind it.
    fn grille(&mut self, f: &Face, w: f64, spring: f64) {
        let line = HEAD.opening(w, spring, 14);
        let g = crate::mosque_ottoman::pane(&line, true, v2(0.0, spring * 0.5));
        with_tint(&mut self.m, 3.0, |m| f.put(m, g, Stuff::StainedGlass));
        with_tint(&mut self.m, 5.0, |m| {
            f.moved(0.0, 0.0, -0.3).put(
                m,
                crate::mosque_ottoman::pane(&line, false, v2(0.0, spring * 0.5)),
                Stuff::StainedGlass,
            )
        });
    }

    /// Block round the hall, drum and the swelling outer shell.
    fn dome(&mut self, s: &ShahMosqueSpec) {
        let (u, k, r) = (self.u, self.k, self.r);
        let e = r + 4.0 * u;
        let shoulder = 21.5 * k;
        let chamfer = |e: f64, c: f64| {
            vec![
                v2(-e, -e + c),
                v2(-e + c, -e),
                v2(e - c, -e),
                v2(e, -e + c),
                v2(e, e - c),
                v2(e - c, e),
                v2(-e + c, e),
                v2(-e, e - c),
            ]
        };
        let hole = plan_ring(DVec3::ZERO, r + 0.95 * u, 48, 0.0);
        let plan = chamfer(e, 5.6 * u);
        // sides, straight and slanted, each with a pointed panel in glazed brick
        for i in 0..8 {
            let (p, q) = (plan[i], plan[(i + 1) % 8]);
            let mid = (p + q) * 0.5;
            let w = p.distance(q);
            let d = q - p;
            // in plan (x, -z), counter-clockwise: outside lies to the right
            let out = v3(d.y, 0.0, d.x).normalize();
            // only the prayer wall shows down to the ground
            let y0 = if i == 5 { 0.0 } else { self.roof - 0.4 };
            let f = Face::wall(v3(mid.x, y0, -mid.y), out);
            let h = shoulder - y0;
            f.put(
                &mut self.m,
                pierced(
                    &rect(v2(-w * 0.5 - 0.03, 0.0), v2(w * 0.5 + 0.03, h)),
                    &[],
                    -0.8 * u,
                    0.0,
                    DVec2::ZERO,
                ),
                Stuff::Brick,
            );
            let n = (w / (6.0 * u)).round().max(1.0);
            let pw = w / n;
            for j in 0..n as i32 {
                let g = f.moved((f64::from(j) + 0.5) * pw - w * 0.5, h - 8.6 * k, 0.0);
                let o = HEAD.opening(pw * 0.66, 3.6 * k, 20);
                field(&mut self.m, &g, &o, glaze::BRICKS, 0.03, DVec2::ZERO);
                turquoise(
                    &mut self.m,
                    &g,
                    &arch_line(pw * 0.66, 3.6 * k, 0.0),
                    0.09 * u,
                );
            }
            border(
                &mut self.m,
                &f,
                &[v2(-w * 0.5, h - 0.05), v2(w * 0.5, h - 0.05)],
                0.8 * k,
                0.08,
                glaze::VINE,
                false,
            );
        }
        self.m.once(
            pierced_holes(
                &Face::floor(DVec3::Y * shoulder, DVec3::NEG_Z),
                &plan,
                &[hole],
                0.0,
                0.2,
            ),
            Stuff::Brick,
        );
        // drum: blind arches and windows between bands of writing
        let ro = r + 1.55 * u;
        let (d0, d1) = (shoulder, 31.2 * k);
        let full = [0.0, TAU];
        let bands = [
            (0.0, 0.9, glaze::VINE, true, 0.10),
            (0.9, 6.0, glaze::STARS, false, 0.0),
            (6.0, 6.3, glaze::BEADS, true, 0.12),
            (6.3, 8.5, glaze::KUFIC, true, 0.05),
            (8.5, 8.8, glaze::BEADS, true, 0.12),
            (8.8, (d1 - d0) / k, glaze::VINE, true, 0.04),
        ];
        for (a, b, tint, edge, d) in bands {
            with_tint(&mut self.m, tint, |m| {
                m.once(
                    ring_band(ro + d, [d0 + a * k, d0 + b * k], false, edge, full),
                    TILE,
                )
            });
        }
        // the brick wall behind the tiles
        for inside in [true, false] {
            self.m.once(
                ring_band(ro - 0.08, [d0 - 0.1, d1 + 0.05], inside, false, full),
                Stuff::Brick,
            );
        }
        let n = 16u32;
        for i in 0..n {
            let a = TAU * f64::from(i) / f64::from(n);
            let f = Face::wall(
                around(a) * (ro - 0.05) + DVec3::Y * (d0 + 1.2 * k),
                around(a),
            );
            let (w, sp) = (3.3 * u, 2.5 * k);
            let o = HEAD.opening(w, sp, 20);
            field(
                &mut self.m,
                &f,
                &o,
                if i % 2 == 0 {
                    glaze::SCROLL
                } else {
                    glaze::SCROLL_LIGHT
                },
                0.16,
                v2(0.0, sp),
            );
            turquoise(
                &mut self.m,
                &f.moved(0.0, 0.0, 0.14),
                &arch_line(w, sp, 0.0),
                0.11 * u,
            );
            if i % 2 == 0 {
                let line = HEAD.opening(1.5 * u, 1.9 * k, 14);
                let g = f.moved(0.0, 0.6 * k, 0.18);
                with_tint(&mut self.m, 5.0, |m| {
                    g.put(
                        m,
                        crate::mosque_ottoman::pane(&line, true, v2(0.0, k)),
                        Stuff::StainedGlass,
                    )
                });
                turquoise(&mut self.m, &g, &arch_line(1.5 * u, 1.9 * k, 0.0), 0.06 * u);
            }
        }
        let line = DomeLine::Bulb {
            r: ro * 1.06,
            foot: ro * 0.985,
            rise: s.height[1] - d1,
        };
        // floor between the shells: keeps daylight out of the joint
        let (wide, open) = (
            plan_ring(DVec3::ZERO, ro + 0.1, 64, 0.0),
            plan_ring(DVec3::ZERO, r + 0.3, 64, 0.0),
        );
        self.m.once(
            pierced_holes(
                &Face::floor(DVec3::Y * (d1 - 0.2), DVec3::NEG_Z),
                &wide,
                &[open],
                0.0,
                0.3,
            ),
            Stuff::Brick,
        );
        // muqarnas lip under the shell
        round_ring(&mut self.m, ro, d1 - 0.05, 0.35 * u, 0.5 * k);
        with_tint(&mut self.m, glaze::DOME, |m| {
            let id = m.shape(
                shell(&line, [-0.003, PI * 0.25 + 0.003], 0.0, 16, false, [20, 56]),
                TILE,
            );
            for i in 0..8 {
                m.stand(id, DVec3::Y * d1, PI * 0.25 * f64::from(i));
            }
        });
        finial(&mut self.m, DVec3::Y * (s.height[1] - 0.1), 4.0 * k, 0.0);
    }

    /// Arch towards the court (`f` at its foot, looking into the court) with its hollow and block.
    fn iwan(
        &mut self,
        f: &Face,
        w: f64,
        h: f64,
        span: f64,
        spring: f64,
        deep: f64,
        way: Option<f64>,
    ) {
        let (u, k) = (self.u, self.k);
        gate(
            &mut self.m,
            f,
            &Gate {
                w,
                h,
                span,
                spring,
                thick: 1.3 * u,
                field: glaze::SCROLL,
            },
        );
        let crown = spring + HEAD.rise(span);
        if let Some(way) = way {
            // open to the hall behind: walls, a pointed vault and the back wall round the arch
            let line = arch_line(span, spring, 0.0);
            lining(&mut self.m, f, &line, deep, glaze::STARS);
            let s = f.moved(0.0, 0.0, -deep);
            for sx in [-1.0, 1.0] {
                let g = Face::wall(f.point(sx * span * 0.5, 0.0, -deep * 0.5), f.along * -sx);
                with_tint(&mut self.m, HONEY, |m| {
                    m.once(
                        pierced_on(
                            &g,
                            &rect(v2(-deep * 0.5, 0.0), v2(deep * 0.5, 2.0 * k)),
                            -0.05,
                            0.06,
                        ),
                        Stuff::Marble,
                    )
                });
                for j in 0..3 {
                    let pw = deep / 3.0;
                    let g = g.moved((f64::from(j) - 1.0) * pw, 0.0, 0.0);
                    panel(
                        &mut self.m,
                        &g,
                        v2(-pw * 0.47, 2.1 * k),
                        v2(pw * 0.47, spring - 1.9 * k),
                        if j == 1 { glaze::TWELVE } else { glaze::SCROLL },
                        glaze::VINE,
                        0.36 * u,
                    );
                }
                border(
                    &mut self.m,
                    &g,
                    &[v2(-deep * 0.5, spring), v2(deep * 0.5, spring)],
                    1.6 * k,
                    0.09,
                    glaze::KUFIC,
                    false,
                );
            }
            let sp = 5.0 * k;
            let mut o = vec![v2(-span * 0.5, 0.0), v2(-way * 0.5, 0.0)];
            o.extend(HEAD.line(way, sp, 36).iter().rev());
            o.extend([v2(way * 0.5, 0.0), v2(span * 0.5, 0.0)]);
            o.extend(HEAD.line(span, spring, 36));
            o.dedup_by(|a, b| a.distance(*b) < 1e-6);
            with_tint(&mut self.m, glaze::SCROLL, |m| {
                s.put(m, pierced(&o, &[], -0.4, 0.0, v2(0.0, spring)), TILE)
            });
            turquoise(&mut self.m, &s, &arch_line(way + 0.2, sp, 0.0), 0.2 * u);
            border(
                &mut self.m,
                &s,
                &[v2(-span * 0.5, spring), v2(span * 0.5, spring)],
                1.6 * k,
                0.09,
                glaze::KUFIC,
                false,
            );
            // three blind windows over the way
            for x in [-1.0, 0.0, 1.0] {
                let g = s.moved(x * span * 0.24, spring + 0.9 * k, 0.0);
                self.grille(&g.moved(0.0, 0.0, 0.03), 2.0 * u, 2.0 * k);
                turquoise(&mut self.m, &g, &arch_line(2.0 * u, 2.0 * k, 0.0), 0.08 * u);
            }
        } else {
            hollow(&mut self.m, f, span, spring, deep, 8, 17);
            let floor = Face::floor(f.at, f.out());
            self.m.once(
                pierced_on(
                    &floor,
                    &rect(
                        v2(-span * 0.5 - 0.1, -deep - 0.1),
                        v2(span * 0.5 + 0.1, 0.05),
                    ),
                    -0.3,
                    0.06,
                ),
                Stuff::Marble,
            );
            door(
                &mut self.m,
                &f.moved(0.0, 0.0, -deep + 0.10),
                2.6 * u,
                4.4 * k,
            );
        }
        // block behind the frame, in brick
        let y0 = self.roof - 0.5;
        let hw = span * 0.5 + 1.6 * u;
        let top = (crown + 1.6 * k).min(h - 0.8 * k);
        for sx in [-1.0, 1.0] {
            let g = Face::wall(f.point(sx * hw, 0.0, -deep * 0.5 - 0.9 * u), f.along * sx);
            let d = deep * 0.5 + 0.7 * u;
            self.m.once(
                pierced_on(
                    &g,
                    &rect(v2(-d, if way.is_some() { 0.0 } else { y0 }), v2(d, top)),
                    -0.7 * u,
                    0.0,
                ),
                Stuff::Brick,
            );
        }
        let b = Face::wall(f.point(0.0, y0, -deep - 1.3 * u), -f.out());
        if way.is_none() {
            self.m.once(
                pierced_on(&b, &rect(v2(-hw, 0.0), v2(hw, top - y0)), -0.6 * u, 0.0),
                Stuff::Brick,
            );
        } else {
            self.m.once(
                pierced_on(
                    &b,
                    &rect(v2(-hw, 11.0 * k - y0), v2(hw, top - y0)),
                    -0.6 * u,
                    0.0,
                ),
                Stuff::Brick,
            );
        }
        let lid = Face::floor(f.at + DVec3::Y * top, f.out());
        self.m.once(
            pierced_on(
                &lid,
                &rect(v2(-hw - 0.2, -deep - 1.5 * u), v2(hw + 0.2, -1.2 * u)),
                0.0,
                0.25,
            ),
            Stuff::Brick,
        );
        // crest
        let p = [f.point(-w * 0.5, h, 0.0), f.point(w * 0.5, h, 0.0)];
        with_tint(&mut self.m, glaze::PLAIN, |m| {
            m.once(sweep(&eave(0.28 * u, 0.4 * k), &p, DVec3::Y, false), TILE)
        });
        self.m.once(
            pierced_on(
                &f.moved(0.0, h, 0.0),
                &rect(v2(-w * 0.5, 0.0), v2(w * 0.5, 0.35 * k)),
                -1.3 * u,
                0.0,
            ),
            Stuff::Brick,
        );
    }

    /// Two storeys of arches, one bay at the origin looking along +Z.
    fn range_bay(m: &mut BuildingModel, w: f64, h: f64, u: f64, k: f64) {
        let f = Face::wall(DVec3::ZERO, DVec3::Z);
        let half = h * 0.5;
        let span = w - 1.5 * u;
        let spring = half - 0.95 * k - HEAD.rise(span);
        let rail = 0.55 * k;
        for y in [0.0, half] {
            let f = f.moved(0.0, y, 0.0);
            let o = gate_line(w, half, span, spring, HEAD);
            f.put(
                m,
                pierced(&o, &[], -0.9 * u, -0.08, DVec2::ZERO),
                Stuff::Brick,
            );
            with_tint(m, glaze::SCROLL, |m| {
                f.put(m, pierced(&o, &[], -0.08, 0.0, v2(0.0, spring)), TILE)
            });
            border(
                m,
                &f,
                &frame_line(w, half, 0.03),
                0.10 * u,
                0.06,
                glaze::BEADS,
                false,
            );
            border(
                m,
                &f,
                &frame_line(w, half, 0.03 + 0.10 * u),
                0.36 * u,
                0.04,
                glaze::VINE,
                false,
            );
            turquoise(m, &f, &arch_line(span + 0.08, spring, 0.0), 0.085 * u);
            if y == 0.0 {
                hollow(m, &f, span, spring, 2.3 * u, 4, 7);
            }
            let b = f.moved(0.0, 0.0, -2.3 * u + 0.12);
            if y == 0.0 {
                door(m, &b, 1.25 * u, 2.6 * k);
                for sx in [-1.0, 1.0] {
                    with_tint(m, HONEY, |m| {
                        f.put(
                            m,
                            moved_slab(sx * (w + span) * 0.25, (w - span) * 0.5, 1.3 * k, 0.0),
                            Stuff::Marble,
                        )
                    });
                }
            } else {
                // open niche with a flat tiled back
                lining(
                    m,
                    &f,
                    &arch_line(span, spring, 0.0),
                    2.3 * u,
                    glaze::SCROLL_LIGHT,
                );
                field(
                    m,
                    &b,
                    &HEAD.opening(span + 0.1, spring, 24),
                    glaze::SCROLL,
                    0.0,
                    v2(0.0, spring),
                );
                border(
                    m,
                    &b,
                    &[
                        v2(-span * 0.5, spring - 0.3 * k),
                        v2(span * 0.5, spring - 0.3 * k),
                    ],
                    0.5 * k,
                    0.05,
                    glaze::KUFIC,
                    false,
                );
                panel(
                    m,
                    &b,
                    v2(-span * 0.30, 0.2),
                    v2(span * 0.30, spring - 0.75 * k),
                    glaze::TWELVE,
                    glaze::VINE,
                    0.22 * u,
                );
                let id = m.shape(
                    lattice(span, rail * 1.5, 0.22 * u, 0.06, 0.07),
                    Stuff::Timber,
                );
                f.moved(0.0, 0.0, -0.2).set(m, id);
            }
            // floor of the storey
            m.block(
                v3(-w * 0.5, y - 0.14, -2.5 * u),
                v3(w * 0.5, y + 0.01, -0.02),
                0.01,
                Stuff::Paving,
            );
        }
    }

    fn court(&mut self, s: &ShahMosqueSpec) {
        let (u, k, z0) = (self.u, self.k, self.z0);
        let (cx, z1) = (s.court.x * 0.5, z0 + s.court.y);
        let mid = (z0 + z1) * 0.5;
        // the four iwans
        let big = 21.0 * u;
        self.iwan(
            &Face::wall(v3(0.0, 0.0, z0), DVec3::Z),
            big,
            29.5 * k,
            14.2 * u,
            14.0 * k,
            10.0 * u - 0.05,
            Some(10.5 * u),
        );
        self.iwan(
            &Face::wall(v3(0.0, 0.0, z1), DVec3::NEG_Z),
            17.0 * u,
            20.5 * k,
            11.0 * u,
            9.6 * k,
            7.5 * u,
            None,
        );
        for sx in [1.0, -1.0] {
            self.iwan(
                &Face::wall(v3(sx * cx, 0.0, mid), v3(-sx, 0.0, 0.0)),
                19.0 * u,
                23.0 * k,
                12.6 * u,
                11.0 * k,
                8.5 * u,
                None,
            );
        }
        // wooden pavilion for the call to prayer on the western iwan
        let c = v3(cx + 4.2 * u, 0.0, mid);
        let (y, e, tall) = (22.6 * k, 2.1 * u, 2.9 * k);
        self.m.block(
            c + v3(-e, y - 3.6 * k, -e),
            c + v3(e, y, e),
            0.03,
            Stuff::Brick,
        );
        for i in 0..8 {
            let p = c + around(TAU * (f64::from(i) + 0.5) / 8.0) * e * 0.98 + DVec3::Y * y;
            self.m
                .once(tube(&[p, p + DVec3::Y * tall], 0.09 * u, 8), Stuff::Timber);
        }
        let step = TAU / 8.0;
        let rail = self.m.shape(
            lattice(
                2.0 * e * 0.9 * (step * 0.5).tan(),
                0.9 * k,
                0.2 * u,
                0.05,
                0.05,
            ),
            Stuff::Timber,
        );
        for i in 0..8 {
            let o = around(step * f64::from(i));
            Face::wall(c + o * e * 0.90 + DVec3::Y * y, o).set(&mut self.m, rail);
        }
        let hat = [
            v2(0.0, 0.0),
            v2(1.42 * e, -0.10 * k),
            v2(1.42 * e, 0.10 * k),
            v2(0.62 * e, 1.05 * k),
            v2(0.10 * e, 2.5 * k),
            v2(0.0, 2.55 * k),
        ];
        with_tint(&mut self.m, glaze::PLAIN, |m| {
            let id = turned_shape(m, &hat, 8, TILE);
            m.stand(id, c + DVec3::Y * (y + tall), 0.0);
        });
        finial(
            &mut self.m,
            c + DVec3::Y * (y + tall + 2.45 * k),
            1.0 * k,
            0.0,
        );

        let h = self.roof;
        // ranges between them: middle, looking direction, width
        let mut runs = Vec::new();
        for sx in [1.0, -1.0] {
            for (z, dir, w) in [(z0, DVec3::Z, big), (z1, DVec3::NEG_Z, 17.0 * u)] {
                let len = cx - w * 0.5;
                runs.push((v3(sx * (w * 0.5 + len * 0.5), 0.0, z), dir, len));
            }
            let len = (s.court.y - 19.0 * u) * 0.5;
            for q in [1.0, -1.0] {
                runs.push((
                    v3(sx * cx, 0.0, mid + q * (9.5 * u + len * 0.5)),
                    v3(-sx, 0.0, 0.0),
                    len,
                ));
            }
        }
        for (p, dir, len) in runs {
            let n = (len / (4.9 * u)).round().max(1.0);
            let w = len / n;
            let mut bay = Copies::new(|m| Self::range_bay(m, w, h, u, k));
            let f = Face::wall(p, dir);
            for i in 0..n as i32 {
                bay.on(
                    &mut self.m,
                    &f.moved((f64::from(i) + 0.5) * w - len * 0.5, 0.0, 0.0),
                );
            }
            let g = f.moved(0.0, h, 0.0);
            border(
                &mut self.m,
                &g,
                &[v2(-len * 0.5, 0.9 * k), v2(len * 0.5, 0.9 * k)],
                0.9 * k,
                0.05,
                glaze::VINE,
                false,
            );
            self.m.once(
                pierced_on(
                    &g,
                    &rect(v2(-len * 0.5, 0.0), v2(len * 0.5, 0.9 * k)),
                    -0.6 * u,
                    0.0,
                ),
                Stuff::Brick,
            );
            let q = [
                g.point(-len * 0.5, 0.9 * k, 0.0),
                g.point(len * 0.5, 0.9 * k, 0.0),
            ];
            with_tint(&mut self.m, glaze::PLAIN, |m| {
                m.once(sweep(&eave(0.22 * u, 0.3 * k), &q, DVec3::Y, false), TILE)
            });
            self.m.once(
                pierced_on(
                    &g,
                    &rect(v2(-len * 0.5, 0.9 * k), v2(len * 0.5, 1.2 * k)),
                    -0.6 * u,
                    0.0,
                ),
                Stuff::Brick,
            );
        }
        // the pair of minarets behind the frame of the great iwan
        for sx in [1.0, -1.0] {
            minaret(
                &mut self.m,
                v3(sx * (big * 0.5 + 0.55 * u), 0.0, z0 - 2.6 * u),
                48.0 * k,
                1.75 * u,
            );
        }
        // paving, and the pool
        let (nx, nz) = (
            (s.court.x / (1.6 * u)).round(),
            (s.court.y / (1.2 * u)).round(),
        );
        let (w, d) = (s.court.x / nx, s.court.y / nz);
        let (px, pz) = (8.4 * u, 6.2 * u);
        for i in 0..nx as i32 {
            for j in 0..nz as i32 {
                let c = v3(
                    (f64::from(i) + 0.5) * w - cx,
                    0.0,
                    z0 + (f64::from(j) + 0.5) * d,
                );
                if c.x.abs() < px && (c.z - mid).abs() < pz {
                    continue;
                }
                let y = -0.02 - 0.005 * f64::from((i * 7 + j * 13) % 5);
                self.m.block(
                    c + v3(-w * 0.5 + 0.004, -0.5, -d * 0.5 + 0.004),
                    c + v3(w * 0.5 - 0.004, y, d * 0.5 - 0.004),
                    0.012,
                    Stuff::Paving,
                );
            }
        }
        self.m
            .block(v3(-cx, -0.5, z0), v3(cx, -0.055, z1), 0.01, Stuff::Paving);
        let c = v3(0.0, 0.0, mid);
        let e = 1.4 * u;
        let rim = [
            v2(-0.45, -0.6),
            v2(0.05, -0.6),
            v2(0.05, 0.14),
            v2(0.0, 0.20),
            v2(-0.32, 0.20),
            v2(-0.36, 0.14),
            v2(-0.45, 0.12),
        ];
        let line: Vec<DVec3> = plan_rect(v2(-px - e, mid - pz - e), v2(px + e, mid + pz + e))
            .iter()
            .map(|p| v3(p.x, 0.0, -p.y))
            .collect();
        self.m
            .once(sweep(&rim, &line, DVec3::Y, true), Stuff::Marble);
        self.m.block(
            c + v3(-px - e + 0.3, -0.6, -pz - e + 0.3),
            c + v3(px + e - 0.3, 0.08, pz + e - 0.3),
            0.01,
            Stuff::Water,
        );
    }

    /// Winter halls, side halls, roofs and outer walls.
    fn halls(&mut self, s: &ShahMosqueSpec) {
        let (u, k, r, z0) = (self.u, self.k, self.r, self.z0);
        let (cx, z1, hw) = (s.court.x * 0.5, z0 + s.court.y, s.width * 0.5);
        let mid = (z0 + z1) * 0.5;
        let (back, front) = (-r - 4.0 * u, z1 + 14.0 * u);
        let inner = r + 4.0 * u;
        let ceil = 9.2 * k;
        let (nx, nz) = (4u32, 2u32);
        let (w, d) = (
            (hw - 1.2 * u - inner) / f64::from(nx),
            (r + r) / f64::from(nz),
        );
        let rad = w.min(d) * 0.5 - 0.7 * u;
        let mut bay = Copies::new(|m| {
            let ring = plan_ring(DVec3::ZERO, rad, 32, 0.0);
            let f = Face::floor(DVec3::Y * ceil, DVec3::NEG_Z);
            with_tint(m, glaze::STARS, |m| {
                f.put(
                    m,
                    pierced(
                        &rect(v2(-w * 0.5, -d * 0.5), v2(w * 0.5, d * 0.5)),
                        &[ring],
                        0.0,
                        0.3,
                        DVec2::ZERO,
                    ),
                    TILE,
                )
            });
            let line = DomeLine::Round {
                r: rad + 0.02,
                rise: (self.roof - ceil - 0.6).min(rad * 0.95),
            };
            with_tint(m, glaze::SUNBURST, |m| {
                m.once(
                    at_height(
                        shell(&line, [0.0, TAU], 0.0, 16, true, [32, 16]),
                        ceil + 0.2,
                    ),
                    TILE,
                )
            });
            let line = DomeLine::Round {
                r: rad + 0.7 * u,
                rise: rad * 0.72,
            };
            m.once(
                at_height(
                    shell(&line, [0.0, TAU], 0.0, 0, false, [32, 12]),
                    self.roof - 0.02,
                ),
                Stuff::Brick,
            );
            // four arches that meet over the columns
            for (out, w, d) in [
                (DVec3::Z, w, d),
                (DVec3::NEG_Z, w, d),
                (DVec3::X, d, w),
                (DVec3::NEG_X, d, w),
            ] {
                let f = Face::wall(out * (d * 0.5 - 0.45 * u), -out);
                let (span, sp) = (w - 1.2 * u, 4.3 * k);
                let mut o = vec![v2(-w * 0.5, sp)];
                o.extend(HEAD.line(span, sp, 24).iter().rev());
                o.extend([v2(w * 0.5, sp), v2(w * 0.5, ceil), v2(-w * 0.5, ceil)]);
                with_tint(m, glaze::SCROLL_LIGHT, |m| {
                    f.put(m, pierced(&o, &[], -0.45 * u, 0.0, v2(0.0, sp)), TILE)
                });
                turquoise(m, &f, &HEAD.line(span + 0.1, sp, 24), 0.07 * u);
            }
        });
        let mut post = Copies::new(|m| {
            column(
                m,
                &ColumnSpec {
                    h: 4.3 * k,
                    r: 0.40 * u,
                    block: 0.60 * u,
                    tint: 1.0,
                },
            )
        });
        for sx in [1.0, -1.0] {
            for i in 0..nx {
                for j in 0..nz {
                    let x = inner + w * (f64::from(i) + 0.5);
                    let z = -r + d * (f64::from(j) + 0.5);
                    bay.put(&mut self.m, v3(sx * x, 0.0, z), 0.0);
                    if i > 0 {
                        for q in 0..=1 {
                            if j == 0 || q == 1 {
                                post.put(
                                    &mut self.m,
                                    v3(
                                        sx * (inner + w * f64::from(i)),
                                        0.0,
                                        -r + d * f64::from(j + q),
                                    ),
                                    0.0,
                                );
                            }
                        }
                    }
                }
            }
            self.m.block(
                v3((sx * inner).min(sx * hw), -0.4, -r - 0.2),
                v3((sx * inner).max(sx * hw), -0.01, r + 0.2),
                0.02,
                Stuff::Paving,
            );
            // floor under the great arch
            self.m.block(
                v3((sx * r).min(sx * inner), -0.4, -4.2 * u),
                v3((sx * r).max(sx * inner), -0.004, 4.2 * u),
                0.02,
                Stuff::Paving,
            );
            // walls of the hall towards the court
            let (a, b) = ((sx * inner).min(sx * hw), (sx * inner).max(sx * hw));
            for z in [r + 0.5 * u, -r - 0.5 * u] {
                self.m.block(
                    v3(a, 0.0, z - 0.5 * u),
                    v3(b, ceil + 0.3, z + 0.5 * u),
                    0.05,
                    Stuff::Brick,
                );
            }
            let mut wall = Copies::new(|m| {
                let g = Face::wall(DVec3::ZERO, DVec3::Z);
                m.once(
                    pierced_on(
                        &g,
                        &rect(v2(-w * 0.5, 0.0), v2(w * 0.5, 1.6 * k)),
                        -0.05,
                        0.08,
                    ),
                    Stuff::Marble,
                );
                panel(
                    m,
                    &g,
                    v2(-w * 0.49, 1.65 * k),
                    v2(w * 0.49, 4.5 * k),
                    glaze::TWELVE,
                    glaze::VINE,
                    0.32 * u,
                );
                panel(
                    m,
                    &g,
                    v2(-w * 0.49, 4.55 * k),
                    v2(w * 0.49, ceil),
                    glaze::SCROLL,
                    glaze::VINE,
                    0.32 * u,
                );
            });
            for i in 0..nx {
                let x = sx * (inner + w * (f64::from(i) + 0.5));
                for (z, look) in [(r - 0.02, DVec3::NEG_Z), (-r + 0.02, DVec3::Z)] {
                    wall.on(&mut self.m, &Face::wall(v3(x, 0.0, z), look));
                }
            }
            for j in 0..3 {
                let z = (f64::from(j) - 1.0) * (2.0 * r - w) * 0.5;
                wall.on(
                    &mut self.m,
                    &Face::wall(v3(sx * (hw - 1.15 * u), 0.0, z), DVec3::X * -sx),
                );
            }
            // domed hall behind the side iwan
            let c = v3(sx * (cx + 15.5 * u), 0.0, mid);
            self.turquoise_dome(c, 6.2 * u, self.roof, 5.4 * k);
        }
        // roofs: one plate, open over the court, the great hall and the high parts
        let holes = [
            {
                // the court with the four iwans; in plan the depth runs against Z
                let (cx, m) = (cx + 0.02, -mid);
                let (a, b, c) = (7.1 * u, 5.6 * u, 6.4 * u);
                let (da, db, dc) = (10.6 * u, 7.6 * u, 8.6 * u);
                vec![
                    v2(-cx, -z1),
                    v2(-b, -z1),
                    v2(-b, -z1 - db),
                    v2(b, -z1 - db),
                    v2(b, -z1),
                    v2(cx, -z1),
                    v2(cx, m - c),
                    v2(cx + dc, m - c),
                    v2(cx + dc, m + c),
                    v2(cx, m + c),
                    v2(cx, -z0),
                    v2(a, -z0),
                    v2(a, -z0 + da),
                    v2(-a, -z0 + da),
                    v2(-a, -z0),
                    v2(-cx, -z0),
                    v2(-cx, m + c),
                    v2(-cx - dc, m + c),
                    v2(-cx - dc, m - c),
                    v2(-cx, m - c),
                ]
            },
            rect(v2(-r, -r), v2(r, r)),
        ];
        let line = rect(v2(-hw, -front), v2(hw, -back));
        self.m.once(
            pierced_holes(
                &Face::floor(DVec3::Y * (self.roof - 0.35), DVec3::NEG_Z),
                &line,
                &holes,
                0.0,
                0.35,
            ),
            Stuff::Brick,
        );
        // low brick domes over the halls beside the court, each with a glazed eye
        let step = 6.2 * u;
        let mut low = Copies::new(|m| {
            let (r, y) = (2.65 * u, 0.55 * k);
            m.once(
                ring_band(r + 0.12, [0.0, y], false, false, [0.0, TAU]),
                Stuff::Brick,
            );
            with_tint(m, glaze::BEADS, |m| {
                m.once(
                    ring_band(r + 0.14, [y - 0.16, y], false, true, [0.0, TAU]),
                    TILE,
                )
            });
            m.once(
                at_height(
                    shell(
                        &DomeLine::Round {
                            r: r + 0.12,
                            rise: 1.45 * u,
                        },
                        [0.0, TAU],
                        0.0,
                        0,
                        false,
                        [32, 10],
                    ),
                    y,
                ),
                Stuff::Brick,
            );
            let eye = [
                (0.0, 0.0),
                (0.42, 0.0),
                (0.42, 0.22),
                (0.34, 0.34),
                (0.0, 0.40),
            ]
            .map(|(x, h)| v2(x * u, h * u));
            let id = with_tint(m, glaze::PLAIN, |m| turned_shape(m, &eye, 20, TILE));
            m.stand(id, DVec3::Y * (y + 1.38 * u), 0.0);
        });
        let (nx, nz) = (
            ((hw - cx - 2.4 * u) / step).floor() as i32,
            ((front - z0 + 11.0 * u) / step).floor() as i32,
        );
        for sx in [1.0, -1.0] {
            for i in 0..nx {
                for j in 0..nz {
                    let x = hw - 1.0 * u - step * (f64::from(i) + 0.5);
                    let z = front - 1.2 * u - step * (f64::from(j) + 0.5);
                    let by_iwan = (z - mid).abs() < 10.4 * u && x < cx + 25.0 * u;
                    if !by_iwan && z > r + 1.5 * u + step * 0.5 {
                        low.put(&mut self.m, v3(sx * x, self.roof, z), 0.0);
                    }
                }
            }
        }
        // outer walls with flat pointed panels
        for (p, out, len) in [
            (v3(0.0, 0.0, back), DVec3::NEG_Z, 2.0 * hw),
            (v3(hw, 0.0, (back + front) * 0.5), DVec3::X, front - back),
            (
                v3(-hw, 0.0, (back + front) * 0.5),
                DVec3::NEG_X,
                front - back,
            ),
            (v3(0.0, 0.0, front), DVec3::Z, 2.0 * hw),
        ] {
            let f = Face::wall(p, out);
            let n = (len / (6.5 * u)).round();
            let w = len / n;
            let (aw, sp) = (w * 0.68, 6.2 * k);
            let top = self.roof + 1.2 * k;
            let o = moved(&HEAD.opening(aw, sp, 18), v2(0.0, 1.2 * k));
            let mut bay = Copies::new(|m| {
                let g = Face::wall(DVec3::ZERO, DVec3::Z);
                g.put(
                    m,
                    pierced(
                        &rect(v2(-w * 0.5, -0.8), v2(w * 0.5, top)),
                        std::slice::from_ref(&o),
                        -0.6 * u,
                        0.0,
                        DVec2::ZERO,
                    ),
                    Stuff::Brick,
                );
                with_tint(m, glaze::BRICKS, |m| {
                    g.moved(0.0, 0.0, -0.35 * u).put(
                        m,
                        pierced(&o, &[], -0.2, 0.0, DVec2::ZERO),
                        TILE,
                    )
                });
                let line = [v2(-w * 0.5, top - 0.15 * k), v2(w * 0.5, top - 0.15 * k)];
                border(m, &g, &line, 0.75 * k, 0.05, glaze::VINE, false);
                let q = [g.point(-w * 0.5, top, 0.0), g.point(w * 0.5, top, 0.0)];
                with_tint(m, glaze::PLAIN, |m| {
                    m.once(sweep(&eave(0.14 * u, 0.2 * k), &q, DVec3::Y, false), TILE)
                });
                m.once(
                    pierced_on(
                        &g,
                        &rect(v2(-w * 0.5, top), v2(w * 0.5, top + 0.18 * k)),
                        -0.6 * u,
                        0.0,
                    ),
                    Stuff::Brick,
                );
                turquoise(
                    m,
                    &g.moved(0.0, 1.2 * k, 0.0),
                    &arch_line(aw, sp, 0.0),
                    0.06 * u,
                );
            });
            for i in 0..n as i32 {
                bay.on(
                    &mut self.m,
                    &f.moved((f64::from(i) + 0.5) * w - len * 0.5, 0.0, 0.0),
                );
            }
        }
    }

    /// Small dome of plain turquoise on a round wall.
    fn turquoise_dome(&mut self, c: DVec3, r: f64, y: f64, high: f64) {
        let k = self.k;
        let full = [0.0, TAU];
        let mut put = |g: PieceMesh, tint: f32| {
            with_tint(&mut self.m, tint, |m| {
                let id = m.shape(g, TILE);
                m.stand(id, c, 0.0);
            });
        };
        put(
            ring_band(r, [y - 0.2, y + high * 0.45], false, false, full),
            glaze::ZIGZAG,
        );
        put(
            ring_band(
                r * 1.01,
                [y + high * 0.45, y + high * 0.80],
                false,
                true,
                full,
            ),
            glaze::KUFIC,
        );
        put(
            ring_band(r * 1.02, [y + high * 0.80, y + high], false, true, full),
            glaze::VINE,
        );
        let line = DomeLine::Bulb {
            r: r * 1.03,
            foot: r,
            rise: r * 1.28,
        };
        put(
            at_height(shell(&line, full, 0.0, 12, false, [64, 32]), y + high),
            glaze::DOME,
        );
        finial(
            &mut self.m,
            c + DVec3::Y * (y + high + r * 1.28 - 0.05),
            1.8 * k,
            0.0,
        );
    }

    /// Vestibule and the portal on the square, turned against the mosque.
    fn entrance(&mut self, s: &ShahMosqueSpec) {
        let (u, k) = (self.u, self.k);
        let z1 = self.z0 + s.court.y;
        let front = z1 + 14.0 * u;
        let a = s.turn.to_radians();
        let out = around(a);
        // the portal stands clear of the corner of the turned block
        let c = v3(0.0, 0.0, front + 13.0 * u);
        let h = s.portal[0];
        let f = Face::wall(c + out * 9.0 * u, out);
        let (w, span, deep) = (20.5 * u, 12.6 * u, 7.4 * u);
        let spring = h - HEAD.rise(span) - 4.6 * k;
        gate(
            &mut self.m,
            &f,
            &Gate {
                w,
                h,
                span,
                spring,
                thick: 1.4 * u,
                field: glaze::SCROLL,
            },
        );
        hollow(&mut self.m, &f, span, spring, deep, 9, 21);
        door(
            &mut self.m,
            &f.moved(0.0, 0.0, -deep + 0.1),
            3.6 * u,
            6.0 * k,
        );
        // vases of carved marble at the feet of the ropes
        let p = [
            (0.0, 0.0),
            (0.55, 0.0),
            (0.58, 0.25),
            (0.30, 0.45),
            (0.62, 0.95),
            (0.66, 1.25),
            (0.40, 1.6),
            (0.30, 1.72),
            (0.0, 1.73),
        ]
        .map(|(x, y)| v2(x * u, y * k));
        let id = turned_shape(&mut self.m, &p, 28, Stuff::Marble);
        for sx in [-1.0, 1.0] {
            self.m
                .stand(id, f.point(sx * (span * 0.5 + 0.1), 0.0, 0.1), 0.0);
        }
        let p = [f.point(-w * 0.5, h, 0.0), f.point(w * 0.5, h, 0.0)];
        with_tint(&mut self.m, glaze::PLAIN, |m| {
            m.once(sweep(&eave(0.3 * u, 0.45 * k), &p, DVec3::Y, false), TILE)
        });
        // block behind: sides, back and lid
        let d = deep + 2.0 * u;
        let hw = w * 0.5 - 0.02;
        for sx in [-1.0, 1.0] {
            let g = Face::wall(f.point(sx * hw, 0.0, -d * 0.5 - 0.05), f.along * sx);
            self.m.once(
                pierced_on(&g, &rect(v2(-d * 0.5, 0.0), v2(d * 0.5, h)), -0.8 * u, 0.0),
                Stuff::Brick,
            );
            for j in 0..2 {
                let x = (f64::from(j) - 0.5) * d * 0.48;
                for (y, top) in [(2.0, 11.5), (13.0, 23.5)] {
                    panel(
                        &mut self.m,
                        &g.moved(x, 0.0, 0.0),
                        v2(-d * 0.21, y * h / 27.5),
                        v2(d * 0.21, top * h / 27.5),
                        glaze::BRICKS,
                        glaze::VINE,
                        0.35 * u,
                    );
                }
            }
        }
        let g = Face::wall(f.point(0.0, 0.0, -d), -out);
        self.m.once(
            pierced_on(&g, &rect(v2(-hw, 0.0), v2(hw, h)), -0.8 * u, 0.0),
            Stuff::Brick,
        );
        self.m.once(
            pierced_on(
                &Face::floor(f.at + DVec3::Y * (h - 0.8), out),
                &rect(v2(-hw + 0.1, -d + 0.1), v2(hw - 0.1, -1.3 * u)),
                0.0,
                0.3,
            ),
            Stuff::Brick,
        );
        // the shafts start on the shoulders of the portal
        let foot = h - 13.0 * k;
        for sx in [-1.0, 1.0] {
            minaret(
                &mut self.m,
                f.point(sx * (w * 0.5 - 1.8 * u), foot, -2.9 * u),
                s.portal[1],
                1.35 * u,
            );
        }
        // wings towards the square, two storeys of arches bent forward
        let mut bay = Copies::new(|m| Self::range_bay(m, 4.8 * u, 11.4 * k, u, k));
        for sx in [-1.0, 1.0] {
            let turn = around(a - sx * 0.62);
            let start = f.point(sx * w * 0.5, 0.0, -0.4);
            let along = DVec3::Y.cross(turn) * sx;
            for i in 0..4 {
                let p = start + along * 4.8 * u * (f64::from(i) + 0.5);
                bay.on(&mut self.m, &Face::wall(p, turn));
            }
            let len = 4.8 * u * 4.0;
            let g = Face::wall(start + along * len * 0.5, turn);
            self.m.once(
                pierced_on(
                    &g,
                    &rect(v2(-len * 0.5, 0.0), v2(len * 0.5, 12.2 * k)),
                    -3.2 * u,
                    -2.5 * u,
                ),
                Stuff::Brick,
            );
            let y = 11.4 * k;
            border(
                &mut self.m,
                &g,
                &[v2(-len * 0.5, y + 0.8 * k), v2(len * 0.5, y + 0.8 * k)],
                0.8 * k,
                0.04,
                glaze::VINE,
                false,
            );
            self.m.once(
                pierced_on(
                    &g,
                    &rect(v2(-len * 0.5, y), v2(len * 0.5, y + 0.8 * k)),
                    -3.2 * u,
                    0.0,
                ),
                Stuff::Brick,
            );
            // the end wall
            let e = Face::wall(
                g.point(sx * (len * 0.5 - 0.02), 0.0, -1.6 * u),
                g.along * sx,
            );
            self.m.once(
                pierced_on(
                    &e,
                    &rect(v2(-1.6 * u, 0.0), v2(1.6 * u, 12.2 * k)),
                    -0.5 * u,
                    0.0,
                ),
                Stuff::Brick,
            );
            let o = HEAD.opening(1.9 * u, 6.4 * k, 18);
            field(
                &mut self.m,
                &e.moved(0.0, 1.6 * k, 0.0),
                &o,
                glaze::BRICKS,
                0.04,
                DVec2::ZERO,
            );
            turquoise(
                &mut self.m,
                &e.moved(0.0, 1.6 * k, 0.0),
                &arch_line(1.9 * u, 6.4 * k, 0.0),
                0.08 * u,
            );
        }
        // vestibule: a round hall that turns the way
        let v = v3(0.0, 0.0, front + 3.0 * u);
        self.m.once(
            crate::building_trim::soft_box(
                v + v3(-9.0 * u, 0.0, -4.0 * u),
                v + v3(4.5 * u, self.roof, 5.5 * u),
                0.05,
            ),
            Stuff::Brick,
        );
        self.turquoise_dome(v3(0.0, 0.0, front - 3.5 * u), 5.2 * u, self.roof, 3.0 * k);
    }
}

fn pierced_on(f: &Face, line: &[DVec2], z0: f64, z1: f64) -> PieceMesh {
    pierced_holes(f, line, &[], z0, z1)
}
/// Slab on a face, given in the model's own frame.
fn pierced_holes(f: &Face, line: &[DVec2], holes: &[Vec<DVec2>], z0: f64, z1: f64) -> PieceMesh {
    let mut g = pierced(line, holes, z0, z1, DVec2::ZERO);
    let t = f.turn();
    for v in &mut g.vertices {
        v.pos = (f.at + t * DVec3::from(v.pos.map(f64::from)))
            .as_vec3()
            .to_array();
        v.normal = (t * DVec3::from(v.normal.map(f64::from)))
            .as_vec3()
            .to_array();
    }
    g
}
fn at_height(mut g: PieceMesh, y: f64) -> PieceMesh {
    g.vertices.iter_mut().for_each(|v| v.pos[1] += y as f32);
    g
}
fn round_ring(m: &mut BuildingModel, r: f64, y: f64, out: f64, h: f64) {
    with_tint(m, glaze::PLAIN, |m| {
        round_cornice(m, &plan_ring(DVec3::ZERO, r, 72, 0.0), y, out, h, TILE)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shah_mosque_has_its_measures() {
        let s = ShahMosqueSpec::default();
        let m = shah_mosque(&s).unwrap();
        println!(
            "shah mosque: {} pieces, {} shapes, {} triangles",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0)
        );
        assert!(m.pieces.len() < 40_000);
        let (lo, hi) = m.bounds().unwrap();
        // finial over the outer shell, 52 m
        assert!((hi.y - 56.0).abs() < 1.0, "{hi}");
        assert!(lo.y > -2.0, "{lo}");
        // block of the mosque about 100 m wide and 130 m long, without its turned portal
        assert!((-lo.x - 50.0).abs() < 1.0, "{lo}");
        let long = s.court.y + 2.0 * s.dome + 9.5;
        assert!((long - 130.0).abs() < 130.0 * 0.05, "{long}");
        // crown of the inner shell
        let inner = m
            .boxes()
            .iter()
            .filter(|b| b.stuff == TILE && b.center.x.abs() < 13.0 && b.center.z.abs() < 13.0)
            .map(|b| b.center.y + b.half.y)
            .filter(|y| *y < 45.0)
            .fold(0.0, f64::max);
        assert!((inner - 38.0).abs() < 38.0 * 0.02, "{inner}");
    }

    #[test]
    fn shah_mosque_can_change_size() {
        let d = ShahMosqueSpec::default();
        for k in [0.6, 1.4] {
            let s = ShahMosqueSpec {
                dome: d.dome * k,
                height: d.height.map(|h| h * k),
                court: d.court * k,
                portal: d.portal.map(|h| h * k),
                width: d.width * k,
                turn: d.turn,
            };
            let m = shah_mosque(&s).unwrap();
            assert!(m.pieces.len() < 60_000, "{}", m.pieces.len());
            assert_eq!(m, shah_mosque(&s).unwrap());
        }
        assert!(shah_mosque(&ShahMosqueSpec { dome: 4.0, ..d }).is_err());
    }
}
