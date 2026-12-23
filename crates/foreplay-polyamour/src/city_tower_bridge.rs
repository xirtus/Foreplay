// SPDX-License-Identifier: MPL-2.0
//! London: Tower Bridge, 1886-1894, by Horace Jones and John Wolfe Barry
//! (`foreplay-polyamour::city_tower_bridge`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published sizes. English Wikipedia, "Tower Bridge": two towers 213 ft (65 m) high; a central
//! opening of 200 ft (61 m) between the towers, closed by two bascules; two side spans of 270 ft
//! (82 m) each, hung from curved suspension chains; high-level walkways 143 ft (44 m) above high
//! water; 60 ft between the parapets of the fixed spans and 49 ft across the opening; each river
//! pier 185 ft by 70 ft by the Act of 1885; 29 ft of headroom under the closed bascules; the steel
//! frame clad in Cornish granite and Portland stone; painted blue and white today. Archiseek,
//! "1886 - Building the Tower Bridge, London" (after the engineering press of the time): granite
//! courses of the piers 2 to 2.5 ft; masonry of the piers up to 4 ft above high water; the first
//! landing of the towers 60 ft above the piers, the next two each 28 ft higher, leading to the
//! footways; footways cantilevered 55 ft from each tower carrying a 120 ft suspended span; each
//! bascule four girders 13.5 ft apart, projecting 100 ft and reaching 62 ft 6 in back behind the
//! pivot; river between the abutments 880 ft; chains in two links, a long one from the main tower
//! summit down to the roadway and a short one up to the abutment tower.
//!
//! Estimated from photographs and these figures: the plan of the towers (21.2 m along the bridge,
//! filling the pier's 70 ft, by 26.4 m across), the height of the roadway (10.4 m over high water,
//! from the 29 ft headroom and the depth of the bascule girders), the stage heights between the
//! landings, the window rhythm, the roofs and turrets, the depth of the walkway and chain lattices,
//! the plan and height of the abutment towers, and where the chains meet the deck.
//!
//! The bridge runs along X with its middle at the origin; the river flows along Z; Y = 0 is
//! Trinity high water. Stone walls are laid block by block, steelwork is riveted lattice and plate
//! girders, one field or segment per piece, the way the smiths assembled them. Slates of the roofs
//! are laid in courses, one course of a roof face per piece, since nobody sees them up close.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_openings::{OpeningHead, opening_outline};
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::{frame_ring, join, lathe, plate, soft_box, tube};
use crate::city_street::{v2, v3};
use crate::classical::{ClassicalError, check_size};
use crate::classical_wall::{AshlarSpec, Blocks, Face, Hole, ashlar};
use crate::iron_glass::{Part, Rolled, bar, lattice_field, part, put, rivets};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI};

/// One foot in metres.
pub const FT: f64 = 0.3048;

/// Sizes in metres; angles in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TowerBridgeSpec {
    /// Clear opening between the two main towers.
    pub span: f64,
    /// Each side span, from a main tower to an abutment tower.
    pub side_span: f64,
    /// High water to the top of the finials of the main towers.
    pub height: f64,
    /// High water to the floor of the high-level walkways.
    pub walkway: f64,
    /// High water to the road.
    pub road: f64,
    /// Plan of a main tower over its corner turrets: along the bridge, across it.
    pub tower: [f64; 2],
    /// Plan of a river pier: along the bridge, along the river (with its cutwaters).
    pub pier: [f64; 2],
    /// Between the parapets: of the bascules and of the fixed spans.
    pub width: [f64; 2],
    /// How far the bascules are raised; 0 is closed.
    pub lift: f64,
}

impl Default for TowerBridgeSpec {
    fn default() -> Self {
        Self {
            span: 200.0 * FT,
            side_span: 270.0 * FT,
            height: 65.0,
            walkway: 143.0 * FT,
            road: 10.4,
            tower: [21.2, 26.4],
            pier: [70.0 * FT, 185.0 * FT],
            width: [49.0 * FT, 60.0 * FT],
            lift: 0.0,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Small tools, shared with the Crystal Palace
// ---------------------------------------------------------------------------------------------

/// Turns and moves a mesh.
pub(crate) fn xf(mut m: PieceMesh, turn: DMat3, at: DVec3) -> PieceMesh {
    for v in &mut m.vertices {
        v.pos = (turn * DVec3::from(v.pos.map(f64::from)) + at)
            .as_vec3()
            .to_array();
        v.normal = (turn * DVec3::from(v.normal.map(f64::from)))
            .normalize_or_zero()
            .as_vec3()
            .to_array();
    }
    m
}

/// Box from `lo` to `hi` in the frame (`ax`, `ay`, their cross) at `o`.
pub(crate) fn obox(o: DVec3, ax: DVec3, ay: DVec3, lo: DVec3, hi: DVec3, bevel: f64) -> PieceMesh {
    let ax = ax.normalize_or(DVec3::X);
    let ay = (ay - ax * ay.dot(ax)).normalize_or(DVec3::Y);
    xf(
        soft_box(lo, hi, bevel),
        DMat3::from_cols(ax, ay, ax.cross(ay)),
        o,
    )
}

/// Three detail levels from one maker.
pub(crate) fn levels(make: impl Fn(u32) -> PieceMesh, px: [f32; 2]) -> Vec<PieceLod> {
    vec![
        PieceLod {
            mesh: make(0),
            min_px: px[0],
        },
        PieceLod {
            mesh: make(1),
            min_px: px[1],
        },
        PieceLod {
            mesh: make(2),
            min_px: 0.0,
        },
    ]
}

/// Courses of slates on a sloped face between the eave `bl`-`br` and the top `tl`-`tr` (equal
/// for a triangle). Slates `width` wide, laid at `gauge`, every second course broken half a slate.
/// Returns one mesh per course.
pub(crate) fn slate_courses(
    bl: DVec3,
    br: DVec3,
    tl: DVec3,
    tr: DVec3,
    width: f64,
    gauge: f64,
) -> Vec<PieceMesh> {
    let up_len = ((bl + br) * 0.5).distance((tl + tr) * 0.5);
    let rows = (up_len / gauge).ceil().max(1.0) as usize;
    let mut out = Vec::new();
    for r in 0..rows {
        let t = r as f64 / rows as f64;
        let (l, rr) = (bl.lerp(tl, t), br.lerp(tr, t));
        let across = rr - l;
        let w = across.length();
        if w < 0.05 {
            continue;
        }
        let ax = across / w;
        let up = ((tl + tr) * 0.5 - (bl + br) * 0.5).normalize_or(DVec3::Y);
        let n = ((w / width).round().max(1.0)) as usize;
        let sw = w / n as f64;
        let shift = if r % 2 == 1 { sw * 0.5 } else { 0.0 };
        let len = (gauge * 2.2).min(up_len * (1.0 - t) + 0.05);
        let mut row = PieceMesh::default();
        for i in 0..=n {
            let a = (i as f64 * sw - shift).max(0.0);
            let b = ((i as f64 + 1.0) * sw - shift).min(w);
            if b - a < 0.04 {
                continue;
            }
            join(
                &mut row,
                &obox(
                    l,
                    ax,
                    up,
                    v3(a + 0.003, 0.0, 0.0),
                    v3(b - 0.003, len, 0.011),
                    0.003,
                ),
            );
        }
        // each course lies on the one below
        let n_out = ax.cross(up);
        let lift = if n_out.y >= 0.0 { n_out } else { -n_out } * 0.008 * (r % 2) as f64;
        out.push(xf(row, DMat3::IDENTITY, lift));
    }
    out
}

/// Pointed opening in a wall face: returns the hole to leave in the ashlar, and places the
/// moulded stone surround, the two spandrel stones that square the hole off above the springing,
/// a sill and, when `glass`, a mullion and the glazing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lancet(
    m: &mut BuildingModel,
    face: &Face,
    u: f64,
    y0: f64,
    w: f64,
    h: f64,
    wall: f64,
    stone: Stuff,
    glass: bool,
) -> Hole {
    let b = m.bears;
    m.bears = false;
    let (fw, rise) = (0.2, 0.62);
    let (ww, hh) = (w + 2.0 * fw, h + fw);
    let o = opening_outline(0.0, 0.0, ww, hh, OpeningHead::Pointed { rise }, 16);
    let fr = m.shape(frame_ring(&o, fw, -0.08, 0.12, 0.06), stone);
    face.put(m, fr, u, y0, 0.0);
    // spandrels: the corners of the hole above the curve
    let n2 = (o.len() - 2) / 2;
    for side in [1.0, -1.0] {
        let mut p: Vec<DVec2> = o[2..=2 + n2].iter().map(|q| v2(q.x * side, q.y)).collect();
        p.push(v2(ww * 0.5 * side, hh));
        let area: f64 = p
            .iter()
            .zip(p.iter().cycle().skip(1))
            .map(|(a, b)| a.x * b.y - b.x * a.y)
            .sum();
        if area < 0.0 {
            p.reverse();
        }
        let sp = m.shape(plate(&p, -wall, 0.0, 0.004), stone);
        face.put(m, sp, u, y0, 0.0);
    }
    let sill = m.shape(
        soft_box(
            v3(-ww * 0.5 - 0.08, -0.16, -wall),
            v3(ww * 0.5 + 0.08, 0.0, 0.16),
            0.02,
        ),
        stone,
    );
    face.put(m, sill, u, y0, 0.0);
    if glass {
        let inner: Vec<DVec2> = opening_outline(
            0.0,
            0.0,
            w,
            h,
            OpeningHead::Pointed {
                rise: rise * ww / w,
            },
            16,
        );
        let g = m.shape(plate(&inner, -0.32, -0.3, 0.002), Stuff::Glass);
        face.put(m, g, u, y0 + fw * 0.5, 0.0);
        if w > 1.1 {
            let mut mul = soft_box(v3(-0.06, 0.0, -0.3), v3(0.06, h * 0.72, -0.12), 0.01);
            // a Y of tracery from the head of the mullion
            for s in [-1.0, 1.0] {
                join(
                    &mut mul,
                    &tube(
                        &[v3(0.0, h * 0.72, -0.2), v3(s * w * 0.36, h * 0.9, -0.2)],
                        0.05,
                        5,
                    ),
                );
            }
            let id = m.shape(mul, stone);
            face.put(m, id, u, y0 + fw * 0.5, 0.0);
        }
    }
    m.bears = b;
    Hole {
        u: [u - ww * 0.5, u + ww * 0.5],
        y: [y0, y0 + hh],
    }
}

/// Stones of a band along a face from `u[0]` to `u[1]`, `h` high, standing `out` proud, about
/// `len` long each, leaving out the stretches in `skip`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn band(
    m: &mut BuildingModel,
    face: &Face,
    u: [f64; 2],
    y: f64,
    h: f64,
    out: f64,
    len: f64,
    stuff: Stuff,
    skip: &[[f64; 2]],
) {
    let mut runs = vec![u];
    for s in skip {
        runs = runs
            .into_iter()
            .flat_map(|r| {
                if s[1] <= r[0] || s[0] >= r[1] {
                    vec![r]
                } else {
                    [[r[0], s[0]], [s[1], r[1]]]
                        .into_iter()
                        .filter(|q| q[1] - q[0] > 0.05)
                        .collect()
                }
            })
            .collect();
    }
    let b = m.bears;
    m.bears = false;
    for r in runs {
        let n = ((r[1] - r[0]) / len).round().max(1.0);
        let l = (r[1] - r[0]) / n;
        let id = m.shape(
            soft_box(
                v3(-l * 0.5 + 0.002, 0.0, -0.3),
                v3(l * 0.5 - 0.002, h, out),
                0.02,
            ),
            stuff,
        );
        for i in 0..n as usize {
            face.put(m, id, r[0] + l * (i as f64 + 0.5), y, 0.0);
        }
    }
    m.bears = b;
}

/// Moves pieces `from..` by turning them about `pivot`.
pub(crate) fn turn_pieces(m: &mut BuildingModel, from: usize, pivot: DVec3, r: DMat3) {
    for p in &mut m.pieces[from..] {
        let col = |k: usize| DVec3::from([0, 1, 2].map(|i| f64::from(p.m[i][k])));
        let c = [
            r * col(0),
            r * col(1),
            r * col(2),
            r * (col(3) - pivot) + pivot,
        ];
        p.m = [0, 1, 2].map(|i| c.map(|v| v[i] as f32));
    }
}

/// Octagonal ring of radius `r` (to the corners) from `y = 0` to `h`, with flat faces towards the
/// axes, `t` thick.
fn octagon_ring(r: f64, h: f64, t: f64) -> PieceMesh {
    let p = [
        v2(r - t, 0.0),
        v2(r, 0.0),
        v2(r, h),
        v2(r - t, h),
        v2(r - t, 0.0),
    ];
    xf(
        lathe(&p, DVec3::ZERO, 8),
        DMat3::from_rotation_y(PI / 8.0),
        DVec3::ZERO,
    )
}

/// Corner `i` of an octagon of radius `r` matching [`octagon_ring`].
fn octagon_corner(r: f64, i: usize) -> DVec3 {
    let a = PI / 8.0 + PI * 0.25 * i as f64;
    v3(a.cos() * r, 0.0, a.sin() * r)
}

/// The four faces of a body `hx` by `hz` round `c`: +Z, +X, -Z, -X, each with its half width.
fn faces(c: DVec3, hx: f64, hz: f64) -> [(Face, f64); 4] {
    [
        (DVec3::Z, hz, hx),
        (DVec3::X, hx, hz),
        (DVec3::NEG_Z, hz, hx),
        (DVec3::NEG_X, hx, hz),
    ]
    .map(|(out, d, half)| {
        (
            Face::Flat {
                origin: c + out * d,
                out,
            },
            half,
        )
    })
}

// ---------------------------------------------------------------------------------------------
// The towers
// ---------------------------------------------------------------------------------------------

/// Heights and plan of one tower; all heights over high water.
#[derive(Clone, Debug)]
struct TowerDims {
    hx: f64,
    hz: f64,
    /// Radius of the corner turrets, to their corners.
    rt: f64,
    base: f64,
    road: f64,
    /// Lines of the landings, where a string course runs round.
    stages: Vec<f64>,
    eave: f64,
    /// Ridge of the roof and top of the gilt finial.
    ridge: f64,
    top: f64,
    turret: f64,
    turret_top: f64,
    /// Road arch: width and height; footway arches beside it: width, height, middle.
    arch: [f64; 2],
    foot_arch: Option<[f64; 3]>,
    /// Pointed windows per face: (u, bottom, width, height); faces +Z, +X, -Z, -X.
    windows: [Vec<[f64; 4]>; 4],
    /// Doors at walkway level on the faces along X: (u, bottom, width, height).
    doors: Vec<[f64; 4]>,
}

fn tower(m: &mut BuildingModel, b: &mut Blocks, c: DVec3, d: &TowerDims) {
    let wall = 0.9;
    let granite = AshlarSpec {
        thick: wall,
        course: 0.69,
        length: 1.5,
        edge: 0.035,
        stuff: Stuff::Granite,
    };
    let portland = AshlarSpec {
        thick: wall,
        course: 0.6,
        length: 1.35,
        edge: 0.012,
        stuff: Stuff::Limestone,
    };
    let st = Stuff::Limestone;
    m.bears = true;
    m.tint = 1.0;
    let fs = faces(c, d.hx, d.hz);
    // ---- walls: granite to the road, Portland stone above ----
    for (i, (f, half)) in fs.iter().enumerate() {
        let e = if i % 2 == 0 { *half } else { half - wall };
        let mut holes = Vec::new();
        if i % 2 == 1 {
            holes.push(Hole {
                u: [-d.arch[0] * 0.5, d.arch[0] * 0.5],
                y: [d.road, d.road + d.arch[1]],
            });
            if let Some([w, h, at]) = d.foot_arch {
                for s in [-1.0, 1.0] {
                    holes.push(Hole {
                        u: [s * at - w * 0.5, s * at + w * 0.5],
                        y: [d.road, d.road + h],
                    });
                }
            }
            for dr in &d.doors {
                holes.push(Hole {
                    u: [dr[0] - dr[2] * 0.5, dr[0] + dr[2] * 0.5],
                    y: [dr[1], dr[1] + dr[3]],
                });
            }
        }
        for wdw in &d.windows[i] {
            holes.push(lancet(m, f, wdw[0], wdw[1], wdw[2], wdw[3], wall, st, true));
        }
        // the base is battered in a little: a plinth course stands proud
        ashlar(m, b, f, [-e, e], [d.base, d.road], &[], &granite);
        ashlar(m, b, f, [-e, e], [d.road, d.eave], &holes, &portland);
        let span = [-*half - 0.2, *half + 0.2];
        band(
            m,
            f,
            span,
            d.road - 0.75,
            0.75,
            0.22,
            1.6,
            Stuff::Granite,
            &[],
        );
        let mut skip: Vec<[f64; 2]> = Vec::new();
        if i % 2 == 1 {
            skip.push([-d.arch[0] * 0.5 - 1.0, d.arch[0] * 0.5 + 1.0]);
            if let Some([w, _, at]) = d.foot_arch {
                for s in [-1.0, 1.0] {
                    skip.push([s * at - w * 0.5 - 0.3, s * at + w * 0.5 + 0.3]);
                }
            }
        }
        for &y in &d.stages {
            let cut: Vec<[f64; 2]> = skip
                .iter()
                .copied()
                .filter(|_| y < d.road + d.arch[1] + 1.2)
                .collect();
            let doors: Vec<[f64; 2]> = d
                .doors
                .iter()
                .filter(|dr| y > dr[1] - 0.5 && y < dr[1] + dr[3])
                .map(|dr| [dr[0] - dr[2] * 0.5 - 0.1, dr[0] + dr[2] * 0.5 + 0.1])
                .collect();
            let all: Vec<[f64; 2]> = cut.into_iter().chain(doors).collect();
            band(m, f, span, y - 0.32, 0.32, 0.16, 1.6, st, &all);
        }
        // cornice on corbels, and a parapet of blocks with a moulded coping
        band(
            m,
            f,
            [-*half - 0.4, *half + 0.4],
            d.eave - 0.5,
            0.5,
            0.42,
            1.6,
            st,
            &[],
        );
        let corbel = m.shape(
            soft_box(v3(-0.18, 0.0, -0.3), v3(0.18, 0.55, 0.3), 0.02),
            st,
        );
        let nc = ((2.0 * half) / 1.1).round() as usize;
        m.bears = false;
        for k in 0..=nc {
            f.put(
                m,
                corbel,
                -half + 2.0 * half * k as f64 / nc as f64,
                d.eave - 1.05,
                0.0,
            );
        }
        m.bears = true;
        ashlar(
            m,
            b,
            &shift_face(f, 0.25),
            [-half - 0.15, half + 0.15],
            [d.eave, d.eave + 1.0],
            &[],
            &AshlarSpec {
                thick: 0.45,
                course: 0.5,
                length: 1.4,
                edge: 0.012,
                stuff: st,
            },
        );
        band(
            m,
            &shift_face(f, 0.25),
            [-half - 0.25, half + 0.25],
            d.eave + 1.0,
            0.22,
            0.1,
            1.6,
            st,
            &[],
        );
        // the arches through the tower
        if i % 2 == 1 {
            arch_ring(m, f, 0.0, d.road, d.arch[0], d.arch[1], wall, st);
            if let Some([w, h, at]) = d.foot_arch {
                for s in [-1.0, 1.0] {
                    arch_ring(m, f, s * at, d.road, w, h, wall, st);
                }
            }
            for dr in &d.doors {
                arch_ring(m, f, dr[0], dr[1], dr[2], dr[3], wall, st);
            }
        }
    }
    // the passage under the arch: side walls and a stone ceiling, a paved floor
    for s in [-1.0, 1.0] {
        let f = Face::Flat {
            origin: c + v3(0.0, 0.0, s * d.arch[0] * 0.5),
            out: v3(0.0, 0.0, -s),
        };
        let e = d.hx - wall;
        ashlar(
            m,
            b,
            &f,
            [-e, e],
            [d.road, d.road + d.arch[1] * 0.55],
            &[],
            &portland,
        );
    }
    let top = d.road + d.arch[1] * 0.55;
    crate::city_street::bays(
        m,
        c + v3(-d.hx + wall, top, -d.arch[0] * 0.5),
        c + v3(d.hx - wall, d.road + d.arch[1] + 0.4, d.arch[0] * 0.5),
        0.0,
        Stuff::Dark,
        6.0,
    );
    // dark inside: the tower has floors and stairs we do not model
    m.bears = false;
    let (ix, iz) = (d.hx - wall, d.hz - wall);
    crate::city_street::bays(
        m,
        c + v3(-ix, d.base, -iz),
        c + v3(ix, d.road - 0.4, iz),
        0.0,
        Stuff::Dark,
        6.0,
    );
    crate::city_street::bays(
        m,
        c + v3(-ix, d.road + d.arch[1] + 0.4, -iz),
        c + v3(ix, d.eave + 0.2, iz),
        0.0,
        Stuff::Dark,
        6.0,
    );
    for s in [-1.0, 1.0] {
        let (a, bb) = (s * (d.arch[0] * 0.5 + 0.9), s * iz);
        m.block(
            c + v3(-ix, d.road, a.min(bb)),
            c + v3(ix, d.road + d.arch[1] + 0.4, a.max(bb)),
            0.0,
            Stuff::Dark,
        );
    }
    m.bears = true;

    // ---- the four corner turrets ----
    let course = 0.6;
    let granite_ring = m.shape(octagon_ring(d.rt, 0.69, 0.8), Stuff::Granite);
    let collar = m.shape(
        xf(
            lathe(
                &[
                    v2(d.rt - 0.2, 0.0),
                    v2(d.rt + 0.18, 0.0),
                    v2(d.rt + 0.18, 0.2),
                    v2(d.rt + 0.05, 0.34),
                    v2(d.rt - 0.2, 0.34),
                ],
                DVec3::ZERO,
                8,
            ),
            DMat3::from_rotation_y(PI / 8.0),
            DVec3::ZERO,
        ),
        st,
    );
    let slit = opening_outline(0.0, 0.0, 0.42, 1.5, OpeningHead::Pointed { rise: 0.9 }, 8);
    let slit_glass = m.shape(plate(&slit, -0.02, 0.0, 0.002), Stuff::Glass);
    let slit_frame = m.shape(frame_ring(&slit, 0.12, -0.02, 0.07, 0.03), st);
    let apothem = d.rt * (PI / 8.0).cos();
    for (sx, sz) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        let tc = c + v3(sx * d.hx, 0.0, sz * d.hz);
        let mut y = d.base;
        while y < d.road - 0.1 {
            m.stand(granite_ring, tc + v3(0.0, y, 0.0), 0.0);
            y += 0.69;
        }
        let n = ((d.turret - y) / course).round().max(1.0) as usize;
        let ch = (d.turret - y) / n as f64;
        let ring = m.shape(octagon_ring(d.rt, ch, 0.8), st);
        for i in 0..n {
            m.stand(ring, tc + v3(0.0, y + ch * i as f64, 0.0), 0.0);
        }
        // collars at the stages, slit windows in the three outer faces
        m.bears = false;
        for &yy in d.stages.iter().chain([d.road, d.eave].iter()) {
            m.stand(collar, tc + v3(0.0, yy - 0.34, 0.0), 0.0);
        }
        let out_dirs = [
            v3(sx, 0.0, 0.0),
            v3(0.0, 0.0, sz),
            v3(sx, 0.0, sz).normalize(),
        ];
        let mut ys: Vec<f64> = d.stages.to_vec();
        ys.push(d.eave);
        let mut prev = d.road;
        for &yy in &ys {
            let wy = prev + (yy - prev) * 0.35;
            for o in out_dirs {
                let p = tc + o * apothem + v3(0.0, wy, 0.0);
                let yaw = o.x.atan2(o.z);
                m.stand(slit_glass, p, yaw);
                m.stand(slit_frame, p, yaw);
            }
            prev = yy;
        }
        // the open stage on top: a corbelled band, a little arcade, the spire
        m.bears = true;
        let y = d.turret;
        let flare = m.shape(
            xf(
                lathe(
                    &[
                        v2(d.rt - 0.3, 0.0),
                        v2(d.rt, 0.0),
                        v2(d.rt + 0.35, 0.45),
                        v2(d.rt + 0.35, 0.75),
                        v2(d.rt - 0.3, 0.75),
                    ],
                    DVec3::ZERO,
                    8,
                ),
                DMat3::from_rotation_y(PI / 8.0),
                DVec3::ZERO,
            ),
            st,
        );
        m.stand(flare, tc + v3(0.0, y, 0.0), 0.0);
        let stage = d.turret_top - y - 0.75 - 0.4;
        for k in 0..8 {
            // eight short shafts with pointed heads between the corners
            let a = octagon_corner(d.rt * 0.92, k);
            let pier = m.shape(soft_box(v3(-0.2, 0.0, -0.2), v3(0.2, stage, 0.2), 0.02), st);
            m.stand(pier, tc + a + v3(0.0, y + 0.75, 0.0), 0.0);
        }
        let cap = m.shape(octagon_ring(d.rt + 0.2, 0.4, d.rt + 0.2), st);
        m.stand(cap, tc + v3(0.0, d.turret_top - 0.4, 0.0), 0.0);
        let core = m.shape(octagon_ring(d.rt * 0.6, stage, d.rt * 0.6), Stuff::Dark);
        m.stand(core, tc + v3(0.0, y + 0.75, 0.0), 0.0);
        // spire of slates on eight faces, a lead roll on each hip, a gilt finial
        m.bears = false;
        let spire_top = d.turret_top + (d.top - d.turret_top) * 0.8;
        let apex = tc + v3(0.0, spire_top, 0.0);
        for k in 0..8 {
            let p0 = tc + octagon_corner(d.rt + 0.12, k) + v3(0.0, d.turret_top, 0.0);
            let p1 = tc + octagon_corner(d.rt + 0.12, (k + 1) % 8) + v3(0.0, d.turret_top, 0.0);
            let mut facet = PieceMesh::default();
            for row in slate_courses(p1, p0, apex, apex, 0.32, 0.2) {
                join(&mut facet, &row);
            }
            m.once(facet, Stuff::Slate);
            m.once(tube(&[p0, apex], 0.05, 5), Stuff::Lead);
        }
        let fin = [
            v2(0.22, 0.0),
            v2(0.12, 0.3),
            v2(0.1, 0.6),
            v2(0.26, 0.8),
            v2(0.1, 1.05),
            v2(0.05, 1.6),
            v2(0.0, 1.65),
        ];
        let fid = m.shape(lathe(&fin, DVec3::ZERO, 10), Stuff::Gilt);
        let k = (d.top - spire_top) / 1.65;
        m.place(
            fid,
            apex - v3(0.0, 0.1, 0.0),
            DMat3::IDENTITY,
            v3(k.min(1.2), k, k.min(1.2)),
        );
        m.bears = true;
    }

    // ---- the roof: slated, hipped, with dormers and a lead fleche ----
    m.bears = false;
    let (a, bz) = (d.hx - 0.4, d.hz - 0.4);
    let rz = (bz - a).max(0.0);
    let y0 = d.eave + 0.6;
    let yr = d.ridge;
    let e = |x: f64, z: f64, y: f64| c + v3(x, y, z);
    let slopes = [
        (e(a, -bz, y0), e(a, bz, y0), e(0.0, -rz, yr), e(0.0, rz, yr)),
        (
            e(-a, bz, y0),
            e(-a, -bz, y0),
            e(0.0, rz, yr),
            e(0.0, -rz, yr),
        ),
        (e(a, bz, y0), e(-a, bz, y0), e(0.0, rz, yr), e(0.0, rz, yr)),
        (
            e(-a, -bz, y0),
            e(a, -bz, y0),
            e(0.0, -rz, yr),
            e(0.0, -rz, yr),
        ),
    ];
    for (bl, br, tl, tr) in slopes {
        for row in slate_courses(bl, br, tl, tr, 0.42, 0.24) {
            m.once(row, Stuff::Slate);
        }
    }
    for (sx, sz) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        m.once(
            tube(
                &[e(sx * a, sz * bz, y0 + 0.05), e(0.0, sz * rz, yr + 0.05)],
                0.07,
                6,
            ),
            Stuff::Lead,
        );
    }
    if rz > 0.01 {
        m.once(
            tube(&[e(0.0, -rz, yr + 0.05), e(0.0, rz, yr + 0.05)], 0.09, 6),
            Stuff::Lead,
        );
    }
    // a dormer in the middle of each roof face: a stone gable with a pointed light
    let dh = (yr - y0) * 0.42;
    for (out, half_run) in [
        (DVec3::X, a),
        (DVec3::NEG_X, a),
        (DVec3::Z, a),
        (DVec3::NEG_Z, a),
    ] {
        let foot = c + out * (half_run - 0.2) + v3(0.0, y0 - 0.1, 0.0);
        let f = Face::Flat { origin: foot, out };
        let gw = 2.4;
        let g = [
            v2(-gw * 0.5, 0.0),
            v2(gw * 0.5, 0.0),
            v2(gw * 0.5, dh),
            v2(0.0, dh + 1.5),
            v2(-gw * 0.5, dh),
        ];
        let gid = m.shape(plate(&g, -0.35, 0.0, 0.02), st);
        f.put(m, gid, 0.0, 0.0, 0.0);
        let o = opening_outline(
            0.0,
            0.0,
            1.0,
            dh * 0.85,
            OpeningHead::Pointed { rise: 0.8 },
            12,
        );
        let gl = m.shape(plate(&o, 0.0, 0.03, 0.002), Stuff::Glass);
        f.put(m, gl, 0.0, 0.5, 0.0);
        let fr = m.shape(frame_ring(&o, 0.14, 0.0, 0.1, 0.03), st);
        f.put(m, fr, 0.0, 0.5, 0.0);
        // cheeks and a little lead roof back into the main slope
        let back = dh / (yr - y0) * half_run + 0.6;
        for s in [-1.0, 1.0] {
            let (p, _) = f.at(s * gw * 0.5, 0.0, 0.0);
            let rim = p - out * back;
            let ax = (rim - p).normalize();
            let up = (v3(0.0, dh + 1.5, 0.0) + f.at(0.0, 0.0, 0.0).0 - p).normalize();
            m.once(
                obox(
                    p,
                    ax,
                    up,
                    v3(0.0, 0.0, -0.02),
                    v3(back, (gw * 0.5f64).hypot(1.5), 0.02),
                    0.005,
                ),
                Stuff::Lead,
            );
        }
        let fin = m.shape(
            lathe(
                &[v2(0.1, 0.0), v2(0.05, 0.5), v2(0.15, 0.65), v2(0.0, 1.0)],
                DVec3::ZERO,
                8,
            ),
            Stuff::Gilt,
        );
        let (p, _) = f.at(0.0, dh + 1.5, -0.18);
        m.stand(fin, p, 0.0);
    }
    // the fleche on the ridge: a lead drum, a spirelet and the gilt finial
    let fl = [
        v2(0.75, 0.0),
        v2(0.75, 0.9),
        v2(0.95, 1.05),
        v2(0.6, 1.3),
        v2(0.42, (d.top - yr) * 0.55),
        v2(0.0, (d.top - yr) * 0.8),
    ];
    let fid = m.shape(lathe(&fl, DVec3::ZERO, 8), Stuff::Lead);
    m.stand(fid, c + v3(0.0, yr - 0.2, 0.0), PI / 8.0);
    let gilt = [
        v2(0.16, 0.0),
        v2(0.1, 0.3),
        v2(0.3, 0.55),
        v2(0.32, 0.75),
        v2(0.12, 0.95),
        v2(0.05, 1.5),
        v2(0.18, 1.6),
        v2(0.0, 1.75),
    ];
    let gid = m.shape(lathe(&gilt, DVec3::ZERO, 10), Stuff::Gilt);
    let k = (d.top - (yr + (d.top - yr) * 0.8 - 0.4)) / 1.75;
    m.place(
        gid,
        c + v3(0.0, yr + (d.top - yr) * 0.8 - 0.4, 0.0),
        DMat3::IDENTITY,
        v3(k.min(1.3), k, k.min(1.3)),
    );
    m.bears = true;
}

/// A face moved out by `d`.
fn shift_face(f: &Face, d: f64) -> Face {
    match *f {
        Face::Flat { origin, out } => Face::Flat {
            origin: origin + out * d,
            out,
        },
        other => other,
    }
}

/// Voussoirs of a pointed arch over a hole `w` by `h` (springing where the curve starts), with
/// the two stones that square off the hole above the curve.
#[allow(clippy::too_many_arguments)]
fn arch_ring(
    m: &mut BuildingModel,
    f: &Face,
    u: f64,
    y0: f64,
    w: f64,
    h: f64,
    wall: f64,
    st: Stuff,
) {
    let o = opening_outline(0.0, 0.0, w, h, OpeningHead::Pointed { rise: 0.6 }, 24);
    let n2 = (o.len() - 2) / 2;
    let ring = (w * 0.07).clamp(0.35, 1.0);
    let right: Vec<DVec2> = o[2..=2 + n2].to_vec();
    let left: Vec<DVec2> = right.iter().map(|q| v2(-q.x, q.y)).collect();
    // stones: a band `ring` wide round the curve, set into the spandrels
    for pts in [&right, &left] {
        for i in 0..pts.len() - 1 {
            let (a, b) = (pts[i], pts[i + 1]);
            let t = (b - a).normalize_or(DVec2::Y);
            let nrm = v2(-t.y, t.x);
            let nrm = if nrm.dot(v2(0.0, h) - (a + b) * 0.5) < 0.0 {
                nrm
            } else {
                -nrm
            };
            let mut q = vec![a, b, b + nrm * ring, a + nrm * ring];
            let area: f64 = q
                .iter()
                .zip(q.iter().cycle().skip(1))
                .map(|(p, r)| p.x * r.y - r.x * p.y)
                .sum();
            if area < 0.0 {
                q.reverse();
            }
            let id = m.shape(plate(&q, -wall, 0.1, 0.012), st);
            f.put(m, id, u, y0, 0.0);
        }
    }
    // fill above the voussoirs up to the top of the hole
    let b = m.bears;
    m.bears = true;
    for side in [1.0, -1.0] {
        let mut p: Vec<DVec2> = o[2..=2 + n2].iter().map(|q| v2(q.x * side, q.y)).collect();
        p.push(v2(w * 0.5 * side, h));
        let area: f64 = p
            .iter()
            .zip(p.iter().cycle().skip(1))
            .map(|(a, b)| a.x * b.y - b.x * a.y)
            .sum();
        if area < 0.0 {
            p.reverse();
        }
        let id = m.shape(plate(&p, -wall, -0.002, 0.004), st);
        f.put(m, id, u, y0, 0.0);
    }
    m.bears = b;
}

// ---------------------------------------------------------------------------------------------
// The river piers
// ---------------------------------------------------------------------------------------------

/// Granite pier with a pointed cutwater at both ends, from below the water to its top.
fn pier(m: &mut BuildingModel, b: &mut Blocks, c: DVec3, hx: f64, hz: f64, top: f64) {
    let cut = hx * 0.75;
    let pts = [
        v2(hx, -(hz - cut)),
        v2(hx, hz - cut),
        v2(0.0, hz),
        v2(-hx, hz - cut),
        v2(-hx, -(hz - cut)),
        v2(0.0, -hz),
    ];
    let spec = AshlarSpec {
        thick: 1.0,
        course: 0.69,
        length: 1.6,
        edge: 0.03,
        stuff: Stuff::Granite,
    };
    m.bears = true;
    m.tint = 1.0;
    for i in 0..6 {
        let (p, q) = (pts[i], pts[(i + 1) % 6]);
        let mid = (p + q) * 0.5;
        let d = (q - p).normalize();
        // outward: plan points are (x, z), counter-clockwise seen from above with z down
        let out = v3(d.y, 0.0, -d.x);
        let out = if out.dot(v3(mid.x, 0.0, mid.y)) < 0.0 {
            -out
        } else {
            out
        };
        let f = Face::Flat {
            origin: c + v3(mid.x, 0.0, mid.y),
            out,
        };
        let half = p.distance(q) * 0.5;
        ashlar(m, b, &f, [-half, half], [-3.0, top], &[], &spec);
        // coping: big flat stones with a weathered edge
        band(
            m,
            &f,
            [-half - 0.3, half + 0.3],
            top,
            0.35,
            0.25,
            2.0,
            Stuff::Granite,
            &[],
        );
    }
    m.bears = false;
    // the top of the pier, paved in granite slabs round the tower
    let n = (2.0 * hz / 2.4).round() as usize;
    for j in 0..n {
        let z0 = -hz + 2.0 * hz * j as f64 / n as f64;
        let z1 = z0 + 2.0 * hz / n as f64;
        let zm = (z0 + z1) * 0.5;
        let w = if zm.abs() > hz - cut {
            hx * (hz - zm.abs()) / cut
        } else {
            hx
        };
        if w < 0.5 {
            continue;
        }
        m.block(
            c + v3(-w + 0.6, top, z0 + 0.003),
            c + v3(w - 0.6, top + 0.3, z1 - 0.003),
            0.02,
            Stuff::Granite,
        );
    }
    m.block(
        c + v3(-hx + 1.0, -3.0, -hz + cut * 0.5),
        c + v3(hx - 1.0, top, hz - cut * 0.5),
        0.0,
        Stuff::Dark,
    );
    m.bears = true;
}

// ---------------------------------------------------------------------------------------------
// Steelwork
// ---------------------------------------------------------------------------------------------

/// Plate girder segment in the XY plane from `x0` to `x1`, its top at `top`, its bottom falling
/// from `b0` to `b1`; web `t` thick, flanges `fw` wide. Angles, stiffeners and rivets on the finer
/// levels.
#[allow(clippy::too_many_arguments)]
fn web_segment(
    x0: f64,
    x1: f64,
    top: f64,
    b0: f64,
    b1: f64,
    t: f64,
    fw: f64,
    level: u32,
) -> PieceMesh {
    let web = [v2(x0, b0), v2(x1, b1), v2(x1, top), v2(x0, top)];
    let mut m = plate(&web, -t * 0.5, t * 0.5, t * 0.2);
    let ft = (fw * 0.06).max(0.02);
    join(
        &mut m,
        &bar(
            Rolled::Flat(fw, ft),
            v3(x0, top - ft * 0.5, 0.0),
            v3(x1, top - ft * 0.5, 0.0),
            DVec3::Y,
        ),
    );
    let lo = |x: f64| b0 + (b1 - b0) * (x - x0) / (x1 - x0);
    let down = v2(x1 - x0, b1 - b0).normalize().perp();
    let down = if down.y > 0.0 { -down } else { down };
    join(
        &mut m,
        &bar(
            Rolled::Flat(fw, ft),
            v3(x0, b0, 0.0) + down.extend(0.0) * ft * 0.5,
            v3(x1, b1, 0.0) + down.extend(0.0) * ft * 0.5,
            -down.extend(0.0),
        ),
    );
    if level < 2 {
        // stiffeners: angles up the web, both faces
        let n = ((x1 - x0) / 1.25).round().max(1.0) as usize;
        for i in 0..=n {
            let x = x0 + (x1 - x0) * i as f64 / n as f64;
            for s in [-1.0, 1.0] {
                join(
                    &mut m,
                    &soft_box(
                        v3(x - 0.05, lo(x) + ft, s * t * 0.5),
                        v3(x + 0.05, top - ft, s * (t * 0.5 + 0.1)),
                        0.004,
                    ),
                );
            }
        }
        if level == 0 {
            for s in [-1.0, 1.0] {
                let z = s * (t * 0.5 + 0.01);
                rivets(
                    &mut m,
                    v3(x0, top - 0.1, z),
                    v3(x1, top - 0.1, z),
                    v3(0.0, 0.0, s),
                    0.11,
                    0.012,
                );
                rivets(
                    &mut m,
                    v3(x0, b0 + 0.1, z),
                    v3(x1, b1 + 0.1, z),
                    v3(0.0, 0.0, s),
                    0.11,
                    0.012,
                );
            }
        }
    }
    m
}

/// Lattice railing panel along X from 0 to `len`, `h` high: rails, a post, crossed flats.
fn lattice_rail(len: f64, h: f64, level: u32) -> PieceMesh {
    let mut m = soft_box(v3(0.0, h - 0.08, -0.05), v3(len, h, 0.05), 0.01);
    join(
        &mut m,
        &soft_box(v3(0.0, 0.0, -0.04), v3(len, 0.1, 0.04), 0.01),
    );
    join(
        &mut m,
        &soft_box(v3(0.0, 0.0, -0.06), v3(0.12, h, 0.06), 0.01),
    );
    if level < 2 {
        let n = (len / (h * 0.6)).round().max(1.0) as usize;
        for i in 0..n {
            let (a, b) = (len * i as f64 / n as f64, len * (i + 1) as f64 / n as f64);
            join(
                &mut m,
                &bar(
                    Rolled::Flat(0.06, 0.012),
                    v3(a, 0.1, 0.0),
                    v3(b, h - 0.08, 0.0),
                    DVec3::Z,
                ),
            );
            join(
                &mut m,
                &bar(
                    Rolled::Flat(0.06, 0.012),
                    v3(a, h - 0.08, 0.0),
                    v3(b, 0.1, 0.0),
                    DVec3::Z,
                ),
            );
        }
    }
    m
}

/// Lattice field as a part in the plane `z`, painted `tint`.
fn field(m: &mut BuildingModel, q: [DVec2; 4], w: f64, last: bool, z: f64) -> u32 {
    let p: Part = part(
        m,
        levels(|l| lattice_field(q, w, [true, last], l), [150.0, 34.0]),
        Stuff::PaintedSteel,
    );
    put(m, p, v3(0.0, 0.0, z), DMat3::IDENTITY)
}

/// One bascule leaf, pivot at `px`, nose towards `dir` (-1 or 1). Returns nothing; the pieces
/// are turned up by `lift` about the pivot.
fn bascule(m: &mut BuildingModel, s: &TowerBridgeSpec, px: f64, dir: f64, kx: f64) {
    let first = m.pieces.len();
    let len = s.span * 0.5 - 0.02;
    let tail = len * 0.625;
    let top = s.road - 0.35;
    let depth = |x: f64| -> f64 {
        // x measured from the pivot towards the nose
        if x <= 0.0 {
            4.3 * kx
        } else {
            1.0 * kx + 3.3 * kx * (1.0 - x / len).powf(1.6)
        }
    };
    let girders = [-1.5, -0.5, 0.5, 1.5].map(|g| g * 13.5 * FT * kx);
    let segs = ((len + tail) / 3.8).round().max(4.0) as usize;
    let xs: Vec<f64> = (0..=segs)
        .map(|i| -tail + (len + tail) * i as f64 / segs as f64)
        .collect();
    let world = |x: f64| px + dir * x;
    m.bears = true;
    m.tint = 0.0;
    for w in xs.windows(2) {
        let (a, b) = (world(w[0]), world(w[1]));
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let (d0, d1) = if a < b {
            (depth(w[0]), depth(w[1]))
        } else {
            (depth(w[1]), depth(w[0]))
        };
        let p = part(
            m,
            levels(
                |l| web_segment(lo, hi, top, top - d0, top - d1, 0.025, 0.55, l),
                [160.0, 40.0],
            ),
            Stuff::PaintedSteel,
        );
        for &z in &girders {
            put(m, p, v3(0.0, 0.0, z), DMat3::IDENTITY);
        }
    }
    // cross girders under the deck at every joint, the deck, footways and parapets
    let half = s.width[0] * 0.5;
    let foot = half - 12.0 * FT * kx * 0.7;
    for (i, &x) in xs.iter().enumerate() {
        let xw = world(x);
        for g in girders.windows(2) {
            let l = g[1] - g[0] - 0.03;
            let p = part(
                m,
                levels(
                    |lv| {
                        xf(
                            crate::iron_glass::plate_girder(l, 0.8 * kx, 0.3, lv),
                            DMat3::from_rotation_y(-FRAC_PI_2),
                            DVec3::ZERO,
                        )
                    },
                    [120.0, 30.0],
                ),
                Stuff::PaintedSteel,
            );
            put(m, p, v3(xw, top, g[0] + 0.015), DMat3::IDENTITY);
        }
        if i + 1 == xs.len() {
            continue;
        }
        let xn = world(xs[i + 1]);
        let (lo, hi) = (xw.min(xn), xw.max(xn));
        m.bears = false;
        if x >= -0.01 {
            m.block(
                v3(lo + 0.004, top, -foot),
                v3(hi - 0.004, s.road, foot),
                0.01,
                Stuff::Paving,
            );
            for sz in [-1.0, 1.0] {
                let (z0, z1) = (sz * foot, sz * half);
                m.block(
                    v3(lo + 0.004, top, z0.min(z1)),
                    v3(hi - 0.004, s.road + 0.18, z0.max(z1)),
                    0.02,
                    Stuff::Paving,
                );
                let r = part(
                    m,
                    levels(|l| lattice_rail(hi - lo, 1.15, l), [90.0, 25.0]),
                    Stuff::PaintedSteel,
                );
                put(
                    m,
                    r,
                    v3(lo, s.road + 0.18, sz * (half - 0.06)),
                    DMat3::IDENTITY,
                );
            }
            // the outer girders carry a fascia over the ends of the cross girders
        }
        m.bears = true;
    }
    // counterweight box of the tail: lead and iron in a steel case
    m.bears = false;
    let (a, b) = (world(-tail), world(-tail + 6.0 * kx));
    m.block(
        v3(a.min(b), top - 4.6 * kx, girders[0]),
        v3(a.max(b), top - 0.2, girders[3]),
        0.03,
        Stuff::Lead,
    );
    m.bears = true;
    if s.lift.abs() > 1e-9 {
        let pivot = v3(px, s.road - (5.0 + 7.0 / 12.0) * FT * kx, 0.0);
        turn_pieces(m, first, pivot, DMat3::from_rotation_z(-dir * s.lift));
    }
}

/// Walkway girder of lattice fields from `x0` to `x1` in the plane `z`; the bottom chord drops
/// towards both towers, where the cantilevers are deepest.
fn walkway(
    m: &mut BuildingModel,
    x: [f64; 2],
    top: f64,
    bottom: f64,
    drop: f64,
    reach: f64,
    z: f64,
) {
    let n = ((x[1] - x[0]) / 4.35).round().max(4.0) as usize;
    let bot = |xx: f64| {
        let e = (xx - x[0]).min(x[1] - xx);
        if e < reach {
            bottom - drop * (1.0 - e / reach).powi(2)
        } else {
            bottom
        }
    };
    for i in 0..n {
        let (a, b) = (
            x[0] + (x[1] - x[0]) * i as f64 / n as f64,
            x[0] + (x[1] - x[0]) * (i + 1) as f64 / n as f64,
        );
        let q = [v2(a, top), v2(b, top), v2(b, bot(b)), v2(a, bot(a))];
        field(m, q, 0.42, i + 1 == n, z);
    }
}

/// Builds Tower Bridge.
pub fn tower_bridge(s: &TowerBridgeSpec) -> Result<BuildingModel, ClassicalError> {
    check_size("span", s.span, 30.0, 110.0)?;
    check_size("side span", s.side_span, s.span * 0.8, s.span * 2.2)?;
    check_size("height", s.height, s.span * 0.6, s.span * 1.6)?;
    check_size("road", s.road, 5.0, s.height * 0.25)?;
    check_size(
        "walkway",
        s.walkway,
        s.road + s.height * 0.35,
        s.height - 12.0 * s.height / 65.0,
    )?;
    check_size("tower length", s.tower[0], s.span * 0.2, s.span * 0.5)?;
    check_size(
        "tower width",
        s.tower[1],
        s.width[1] * 1.1,
        s.width[1] * 2.0,
    )?;
    check_size(
        "pier length",
        s.pier[0],
        s.tower[0] * 0.95,
        s.tower[0] * 1.5,
    )?;
    check_size("pier width", s.pier[1], s.tower[1] * 1.3, s.tower[1] * 3.0)?;
    check_size("bascule width", s.width[0], s.width[1] * 0.6, s.width[1])?;
    check_size("lift", s.lift, 0.0, 1.45)?;
    let k = s.height / 65.0;
    let kx = s.span / (200.0 * FT);
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut b = Blocks::default();
    let tw = s.tower[0];
    let tc = s.span * 0.5 + tw * 0.5;
    let base = 4.0 * FT * k;
    let rt = 2.6 * kx;
    let (hx, hz) = (tw * 0.5 - rt, s.tower[1] * 0.5 - rt);
    let zw = s.width[0] * 0.5 - 1.25 * kx;
    let wk = s.walkway;
    // ---- landings: 60 ft over the piers, then two more 28 ft apart, then the walkways ----
    let l1 = base + 60.0 * FT * k;
    let stages = vec![l1, l1 + 28.0 * FT * k, l1 + 56.0 * FT * k, wk];
    let eave = wk + 8.6 * k;
    let main = || -> TowerDims {
        let arch = [s.width[0] * 1.0, 13.5 * k];
        let wz = |y0: f64, h: f64| vec![[-2.2 * kx, y0, 1.4 * kx, h], [2.2 * kx, y0, 1.4 * kx, h]];
        let mut zf = Vec::new();
        let mut prev = s.road;
        for &y in stages.iter().chain([eave].iter()) {
            let h = (y - prev) * 0.55;
            zf.extend(wz(prev + (y - prev) * 0.22, h));
            prev = y;
        }
        let mut xfw = Vec::new();
        let mut prev = stages[1];
        for &y in stages[2..].iter().chain([eave].iter()) {
            let h = (y - prev) * 0.55;
            let y0 = prev + (y - prev) * 0.22;
            if y > wk + 1.0 {
                xfw.push([0.0, y0, 1.6 * kx, h]);
            } else {
                for u in [-2.9, 0.0, 2.9] {
                    xfw.push([u * kx, y0, 1.2 * kx, h]);
                }
            }
            prev = y;
        }
        TowerDims {
            hx,
            hz,
            rt,
            base,
            road: s.road,
            stages: stages.clone(),
            eave,
            ridge: eave + 10.6 * k,
            top: s.height,
            turret: eave - 0.5 * k,
            turret_top: eave + 3.2 * k,
            arch,
            foot_arch: None,
            windows: [zf.clone(), xfw.clone(), zf, xfw],
            doors: vec![
                [-zw, wk + 0.3, 2.3 * kx, 3.1 * k],
                [zw, wk + 0.3, 2.3 * kx, 3.1 * k],
            ],
        }
    };
    for side in [-1.0, 1.0] {
        let c = v3(side * tc, 0.0, 0.0);
        pier(&mut m, &mut b, c, s.pier[0] * 0.5, s.pier[1] * 0.5, base);
        tower(&mut m, &mut b, c, &main());
    }

    // ---- the abutment towers on the banks ----
    let ac = tc + tw * 0.5 + s.side_span;
    let aw = 14.0 * kx;
    let art = 2.1 * kx;
    let ahx = aw * 0.5 - art;
    let ahz = hz;
    let a_eave = s.road + 14.2 * k;
    let anchor = a_eave - 2.6 * k;
    let abut = TowerDims {
        hx: ahx,
        hz: ahz,
        rt: art,
        base,
        road: s.road,
        stages: vec![s.road + 7.0 * k],
        eave: a_eave,
        ridge: a_eave + 6.0 * k,
        top: a_eave + 9.5 * k,
        turret: a_eave - 0.4 * k,
        turret_top: a_eave + 2.4 * k,
        arch: [35.0 * FT * kx, 9.0 * k],
        foot_arch: Some([1.9 * kx, 4.2 * k, (35.0 * FT * 0.5 + 1.75) * kx]),
        windows: [
            vec![
                [-1.6 * kx, s.road + 1.6 * k, 1.2 * kx, 4.0 * k],
                [1.6 * kx, s.road + 1.6 * k, 1.2 * kx, 4.0 * k],
                [-1.6 * kx, s.road + 8.4 * k, 1.2 * kx, 4.0 * k],
                [1.6 * kx, s.road + 8.4 * k, 1.2 * kx, 4.0 * k],
            ],
            vec![[0.0, s.road + 10.2 * k, 1.4 * kx, 2.6 * k]],
            vec![
                [-1.6 * kx, s.road + 1.6 * k, 1.2 * kx, 4.0 * k],
                [1.6 * kx, s.road + 1.6 * k, 1.2 * kx, 4.0 * k],
                [-1.6 * kx, s.road + 8.4 * k, 1.2 * kx, 4.0 * k],
                [1.6 * kx, s.road + 8.4 * k, 1.2 * kx, 4.0 * k],
            ],
            vec![[0.0, s.road + 10.2 * k, 1.4 * kx, 2.6 * k]],
        ],
        doors: vec![],
    };
    for side in [-1.0, 1.0] {
        let c = v3(side * (ac + aw * 0.5), 0.0, 0.0);
        pier(
            &mut m,
            &mut b,
            c,
            aw * 0.5 + 0.6,
            s.tower[1] * 0.5 + 2.0,
            base,
        );
        tower(&mut m, &mut b, c, &abut);
    }

    // ---- bascules ----
    for side in [-1.0, 1.0] {
        bascule(&mut m, s, side * s.span * 0.5, -side, kx);
    }
    // the fixed roadway through each tower
    m.bears = false;
    m.tint = 1.0;
    for side in [-1.0f64, 1.0] {
        for (x0, x1) in [(s.span * 0.5, s.span * 0.5 + tw), (ac, ac + aw)] {
            let (a, bb) = (side * x0, side * x1);
            m.block(
                v3(a.min(bb), s.road - 0.5, -s.width[0] * 0.5),
                v3(a.max(bb), s.road, s.width[0] * 0.5),
                0.02,
                Stuff::Paving,
            );
        }
    }
    m.bears = true;

    // ---- high-level walkways: two, each between two lattice girders ----
    m.tint = 0.0;
    let wd = 5.0 * k;
    let half_w = 1.6 * kx;
    let wx = [-s.span * 0.5, s.span * 0.5];
    let reach = 40.0 * FT * kx;
    for sz in [-1.0, 1.0] {
        for e in [-1.0, 1.0] {
            walkway(
                &mut m,
                wx,
                wk - 0.6 * k + wd,
                wk - 0.6 * k,
                2.2 * k,
                reach,
                sz * zw + e * half_w,
            );
        }
        // floor and roof between them, glazing inside the lattice
        let n = ((wx[1] - wx[0]) / 4.35).round().max(4.0) as usize;
        let step = (wx[1] - wx[0]) / n as f64;
        m.bears = false;
        m.tint = 1.0;
        for i in 0..n {
            let x0 = wx[0] + step * i as f64;
            m.block(
                v3(x0 + 0.004, wk - 0.25, sz * zw - half_w + 0.2),
                v3(x0 + step - 0.004, wk, sz * zw + half_w - 0.2),
                0.01,
                Stuff::Timber,
            );
            m.block(
                v3(x0 + 0.004, wk - 0.6 * k + wd + 0.05, sz * zw - half_w - 0.3),
                v3(
                    x0 + step - 0.004,
                    wk - 0.6 * k + wd + 0.2,
                    sz * zw + half_w + 0.3,
                ),
                0.02,
                Stuff::PaintedSteel,
            );
            for e in [-1.0, 1.0] {
                m.block(
                    v3(x0 + 0.15, wk + 0.9, sz * zw + e * (half_w - 0.35) - 0.01),
                    v3(
                        x0 + step - 0.15,
                        wk + 3.2 * k,
                        sz * zw + e * (half_w - 0.35) + 0.01,
                    ),
                    0.002,
                    Stuff::Glass,
                );
            }
        }
        let (za, zb) = (-(sz * zw - half_w + 0.2), -(sz * zw + half_w - 0.2));
        let (zlo, zhi) = (za.min(zb), za.max(zb));
        m.storeys.push(Storey {
            outline: vec![
                v2(wx[0], zlo),
                v2(wx[1], zlo),
                v2(wx[1], zhi),
                v2(wx[0], zhi),
            ],
            holes: vec![],
            elevation: wk,
            height: 3.0 * k,
        });
        m.tint = 0.0;
        m.bears = true;
    }

    // ---- side spans: suspension chains, hangers and the deck ----
    let x0 = s.span * 0.5 + tw;
    let x1 = ac;
    let xl = x0 + 0.74 * s.side_span;
    let y_top = wk - 0.4 * k;
    let y_low = s.road + 1.0 * k;
    let n_long = 14;
    let n_short = 4;
    let cl = |x: f64| -> f64 {
        let u = ((xl - x) / (xl - x0)).clamp(0.0, 1.0);
        y_low + (y_top - y_low) * u.powf(1.9)
    };
    let deep = |x: f64| -> f64 {
        let u = ((xl - x) / (xl - x0)).clamp(0.0, 1.0);
        (1.5 + 2.4 * (PI * u).sin().max(0.0).powf(0.8)) * k
    };
    let xs_long: Vec<f64> = (0..=n_long)
        .map(|i| x0 + (xl - x0) * i as f64 / n_long as f64)
        .collect();
    let xs_short: Vec<f64> = (0..=n_short)
        .map(|i| xl + (x1 - xl) * i as f64 / n_short as f64)
        .collect();
    let short_y = |x: f64| y_low + (anchor - y_low) * (x - xl) / (x1 - xl);
    let nodes: Vec<f64> = xs_long
        .iter()
        .chain(xs_short[1..].iter())
        .copied()
        .collect();
    for side in [-1.0f64, 1.0] {
        let flip = |x: f64| side * x;
        for sz in [-1.0, 1.0] {
            let z = sz * zw;
            m.tint = 0.0;
            m.bears = true;
            for (i, w) in xs_long.windows(2).enumerate() {
                let (a, bb) = (w[0], w[1]);
                let (ta, tb) = (cl(a) + deep(a) * 0.5, cl(bb) + deep(bb) * 0.5);
                let (ba, bbb) = (cl(a) - deep(a) * 0.5, cl(bb) - deep(bb) * 0.5);
                let mut q = [
                    v2(flip(a), ta),
                    v2(flip(bb), tb),
                    v2(flip(bb), bbb),
                    v2(flip(a), ba),
                ];
                if side < 0.0 {
                    q = [q[1], q[0], q[3], q[2]];
                }
                field(&mut m, q, 0.5 * k, i + 1 == n_long, z);
            }
            for (i, w) in xs_short.windows(2).enumerate() {
                let (a, bb) = (w[0], w[1]);
                let d = 1.3 * k;
                let mut q = [
                    v2(flip(a), short_y(a) + d * 0.5),
                    v2(flip(bb), short_y(bb) + d * 0.5),
                    v2(flip(bb), short_y(bb) - d * 0.5),
                    v2(flip(a), short_y(a) - d * 0.5),
                ];
                if side < 0.0 {
                    q = [q[1], q[0], q[3], q[2]];
                }
                field(&mut m, q, 0.45 * k, i + 1 == n_short, z);
            }
            // big pins where the links meet the deck and the towers, gilt caps
            m.bears = false;
            for (x, y) in [(xl, y_low), (x0, y_top), (x1, anchor)] {
                m.once(
                    tube(
                        &[v3(flip(x), y, z - 0.45), v3(flip(x), y, z + 0.45)],
                        0.38 * k,
                        12,
                    ),
                    Stuff::PaintedSteel,
                );
            }
            // hangers: white, from the bottom chord to the stiffening girder
            m.tint = 1.0;
            for &x in &xs_long[1..n_long] {
                let yb = cl(x) - deep(x) * 0.5;
                if yb > s.road + 1.6 * k {
                    m.once(
                        bar(
                            Rolled::Joist(0.26, 0.4, 0.03),
                            v3(flip(x), s.road - 0.2, z),
                            v3(flip(x), yb, z),
                            DVec3::X,
                        ),
                        Stuff::PaintedSteel,
                    );
                }
            }
            m.tint = 0.0;
            m.bears = true;
            // stiffening girder of the deck under the chain line
            for w in nodes.windows(2) {
                let (a, bb) = (flip(w[0]), flip(w[1]));
                let (lo, hi) = (a.min(bb), a.max(bb));
                let p = part(
                    &mut m,
                    levels(
                        |l| {
                            web_segment(
                                lo,
                                hi,
                                s.road - 0.35,
                                s.road - 1.9 * k,
                                s.road - 1.9 * k,
                                0.022,
                                0.5,
                                l,
                            )
                        },
                        [160.0, 40.0],
                    ),
                    Stuff::PaintedSteel,
                );
                put(&mut m, p, v3(0.0, 0.0, z), DMat3::IDENTITY);
            }
        }
        // cross girders, deck, footways outside the chains, parapets
        let half = s.width[1] * 0.5;
        for (i, &x) in nodes.iter().enumerate() {
            let xw = flip(x);
            let len = 2.0 * half - 0.4;
            m.tint = 0.0;
            m.bears = true;
            let p = part(
                &mut m,
                levels(
                    |lv| {
                        xf(
                            crate::iron_glass::plate_girder(len, 1.1 * k, 0.32, lv),
                            DMat3::from_rotation_y(-FRAC_PI_2),
                            DVec3::ZERO,
                        )
                    },
                    [120.0, 30.0],
                ),
                Stuff::PaintedSteel,
            );
            put(
                &mut m,
                p,
                v3(xw, s.road - 0.35, -half + 0.2),
                DMat3::IDENTITY,
            );
            if i + 1 == nodes.len() {
                continue;
            }
            let xn = flip(nodes[i + 1]);
            let (lo, hi) = (xw.min(xn), xw.max(xn));
            m.bears = false;
            m.tint = 1.0;
            let carriage = 35.0 * FT * 0.5 * kx;
            m.block(
                v3(lo + 0.004, s.road - 0.35, -carriage),
                v3(hi - 0.004, s.road, carriage),
                0.01,
                Stuff::Paving,
            );
            for sz in [-1.0, 1.0] {
                let (za, zb) = (sz * carriage, sz * half);
                m.block(
                    v3(lo + 0.004, s.road - 0.35, za.min(zb)),
                    v3(hi - 0.004, s.road + 0.18, za.max(zb)),
                    0.02,
                    Stuff::Paving,
                );
                m.tint = 0.0;
                let r = part(
                    &mut m,
                    levels(|l| lattice_rail(hi - lo, 1.15, l), [90.0, 25.0]),
                    Stuff::PaintedSteel,
                );
                put(
                    &mut m,
                    r,
                    v3(lo, s.road + 0.18, sz * (half - 0.06)),
                    DMat3::IDENTITY,
                );
                m.tint = 1.0;
            }
            m.bears = true;
        }
    }
    // the roadway as one storey from bank to bank
    let ends = ac + aw;
    let half = s.width[1] * 0.5;
    m.storeys.push(Storey {
        outline: vec![
            v2(-ends, -half),
            v2(ends, -half),
            v2(ends, half),
            v2(-ends, half),
        ],
        holes: vec![],
        elevation: s.road,
        height: wk - s.road,
    });
    m.tint = 0.0;
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tower_bridge_has_the_published_sizes() {
        let s = TowerBridgeSpec::default();
        let m = tower_bridge(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        // Wikipedia "Tower Bridge": towers 213 ft (65 m) high
        assert!((hi.y - 65.0).abs() < 65.0 * 0.02, "height {}", hi.y);
        // 200 ft (61 m) between the towers, 270 ft (82 m) side spans; Archiseek: 880 ft between
        // the abutments
        assert!((s.span - 61.0).abs() < 61.0 * 0.02);
        assert!((s.side_span - 82.3).abs() < 82.3 * 0.02);
        let between = 2.0 * (s.span * 0.5 + s.tower[0] + s.side_span);
        assert!(
            (between - 880.0 * FT).abs() < 880.0 * FT * 0.02,
            "abutments {between}"
        );
        assert!((s.walkway - 44.0).abs() < 44.0 * 0.02);
        // whole length over the abutment towers, a little more than the river
        assert!(hi.x - lo.x > 880.0 * FT, "length {}", hi.x - lo.x);
        // the walkway floors at 143 ft
        assert!(
            m.storeys
                .iter()
                .any(|st| (st.elevation - 143.0 * FT).abs() < 0.9)
        );
        assert!(m.pieces.len() < 40_000, "{}", m.pieces.len());
        assert!(m.pieces.len() > 10_000, "{}", m.pieces.len());
    }

    #[test]
    fn tower_bridge_other_sizes_build_and_repeat() {
        for f in [0.6, 1.4] {
            let d = TowerBridgeSpec::default();
            let s = TowerBridgeSpec {
                span: d.span * f,
                side_span: d.side_span * f,
                height: d.height * f,
                walkway: d.walkway * f,
                road: d.road * f,
                tower: [d.tower[0] * f, d.tower[1] * f],
                pier: [d.pier[0] * f, d.pier[1] * f],
                width: [d.width[0] * f, d.width[1] * f],
                lift: 0.0,
            };
            let m = tower_bridge(&s).unwrap();
            assert!(m.pieces.len() < 40_000);
        }
        let open = TowerBridgeSpec {
            lift: 1.2,
            ..Default::default()
        };
        let a = tower_bridge(&open).unwrap();
        let b = tower_bridge(&open).unwrap();
        assert_eq!(a, b);
    }
}
