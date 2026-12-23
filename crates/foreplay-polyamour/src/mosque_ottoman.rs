// SPDX-License-Identifier: MPL-2.0
//! The Süleymaniye in Istanbul, inside and out (`foreplay-polyamour::mosque_ottoman`).
//!
//! Licensed under `MPL-2.0`.
//!
//! X runs across, the forecourt lies towards +Z and the prayer wall towards -Z, the floor of the
//! hall is Y = 0. The great dome stands on four piers and four arches; half domes lean on it to
//! the front and the back, each opening into two smaller ones; to the sides the arches are closed
//! by walls full of windows over a row of columns, with five domed bays behind.
//!
//! Published measures: dome 26.5 m wide and 53 m high, hall 58.5 x 57.5 m, court about 57 x 47 m
//! with 28 domes on 24 columns, minarets of 76 m with three balconies and shorter ones with two, 32
//! windows in the drum (en.wikipedia.org/wiki/Süleymaniye_Mosque; N. Al-Mughrabi, "Suleymaniye
//! Mosque: space, construction and technical challenges", 2021). Heights in between are our own
//! reading of the building. Ornament is our own; the only word written is "Allah", in square Kufic.

use crate::building_mesh::triangulate_region;
use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::{join, shifted, sweep, tube};
use crate::landmark_set::Landmark;
use crate::mosque_kit::*;
use crate::mosque_persian::{ShahMosqueSpec, shah_mosque};
use crate::take_apart::Shell;
use bevy_math::{DVec2, DVec3};
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

pub const SET: &[Landmark] = &[
    Landmark {
        id: "suleymaniye",
        name: "Süleymaniye Mosque",
        place: "Istanbul",
        year: 1557,
        style: "Ottoman",
        build: || suleymaniye(&SuleymaniyeSpec::default()),
    },
    Landmark {
        id: "shah_mosque",
        name: "Shah Mosque",
        place: "Isfahan",
        year: 1629,
        style: "Safavid",
        build: || shah_mosque(&ShahMosqueSpec::default()),
    },
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuleymaniyeSpec {
    /// Inner width of the great dome.
    pub dome: f64,
    /// Height of its crown over the floor.
    pub height: f64,
    /// Inside of the hall, across and deep.
    pub hall: DVec2,
    /// Forecourt within its walls, across and deep.
    pub court: DVec2,
    /// Domed bays along the court, across and deep.
    pub bays: [u32; 2],
    /// Heights of the minarets beside the hall and at the far corners.
    pub minarets: [f64; 2],
}

impl Default for SuleymaniyeSpec {
    fn default() -> Self {
        Self {
            dome: 26.5,
            height: 53.0,
            hall: v2(58.5, 57.5),
            court: v2(57.0, 47.0),
            bays: [9, 7],
            minarets: [76.0, 56.0],
        }
    }
}

/// What fills an opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Fill {
    Open,
    /// Clear bottle glass in plaster inside, a carved screen outside.
    Clear,
    /// Coloured glass inside, a carved screen outside.
    Stained,
    /// Iron grille outside, dark glass inside.
    Grille,
}

/// An opening in a wall: middle of its sill, width, height of the springing line over the sill.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Hole {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub spring: f64,
    pub head: Head,
    pub fill: Fill,
}

impl Hole {
    fn fine(&self) -> usize {
        if self.w > 4.0 { 36 } else { 14 }
    }
    pub fn line(&self) -> Vec<DVec2> {
        moved(
            &self.head.opening(self.w, self.spring, self.fine()),
            v2(self.x, self.y),
        )
    }
}

/// Two leaves of a wall: stone outside, plaster or stone inside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Leaves {
    pub thick: f64,
    pub outer: (Stuff, f32),
    pub inner: (Stuff, f32),
    /// Mouldings round the openings, outside and inside.
    pub frames: [bool; 2],
}

/// Walls with windows, whose glass, screens and frames are stored once per size.
#[derive(Default)]
pub(crate) struct Walls {
    made: HashMap<([i64; 4], [bool; 2], Fill), Vec<(u32, f64, f32)>>,
}

pub(crate) fn with_tint<R>(
    m: &mut BuildingModel,
    tint: f32,
    f: impl FnOnce(&mut BuildingModel) -> R,
) -> R {
    let was = std::mem::replace(&mut m.tint, tint);
    let r = f(m);
    m.tint = was;
    r
}

/// Turns a mesh drawn on the front of a wall over to its back: z becomes -z.
pub(crate) fn behind(mut g: PieceMesh) -> PieceMesh {
    for v in &mut g.vertices {
        v.pos[2] *= -1.0;
        v.normal[2] *= -1.0;
    }
    for t in g.indices.as_chunks_mut::<3>().0 {
        t.swap(1, 2);
    }
    g
}

/// Flat pane seen from one side only, so that light from the other side passes.
pub(crate) fn pane(line: &[DVec2], front: bool, mid: DVec2) -> PieceMesh {
    let mut m = PieceMesh::default();
    for p in line {
        m.vertices.push(crate::building_pieces::PieceVertex {
            pos: p.extend(0.0).as_vec3().to_array(),
            normal: [0.0, 0.0, if front { 1.0 } else { -1.0 }],
            uv: (*p - mid).as_vec2().to_array(),
            edge: 0.0,
        });
    }
    for t in triangulate_region(&[line.to_vec()]) {
        m.indices.extend(if front { t } else { [t[0], t[2], t[1]] });
    }
    m
}

impl Walls {
    /// Builds a wall on a face that looks outwards.
    pub fn wall(
        &mut self,
        m: &mut BuildingModel,
        f: &Face,
        outline: &[DVec2],
        holes: &[Hole],
        s: &Leaves,
    ) {
        let cut: Vec<Vec<DVec2>> = holes.iter().map(Hole::line).collect();
        let split = -s.thick * 0.6;
        let bears = std::mem::replace(&mut m.bears, true);
        with_tint(m, s.outer.1, |m| {
            f.put(
                m,
                pierced(outline, &cut, split, 0.0, DVec2::ZERO),
                s.outer.0,
            )
        });
        with_tint(m, s.inner.1, |m| {
            f.put(
                m,
                pierced(outline, &cut, -s.thick, split, DVec2::ZERO),
                s.inner.0,
            )
        });
        m.bears = bears;
        for h in holes {
            self.fill(m, f, h, s);
        }
    }

    fn fill(&mut self, m: &mut BuildingModel, f: &Face, h: &Hole, s: &Leaves) {
        let rise = h.head.rise(h.w);
        let key = [h.w, h.spring, rise, s.thick].map(|x| (x * 1000.0).round() as i64);
        let parts = self.made.entry((key, s.frames, h.fill)).or_insert_with(|| {
            let mut out: Vec<(u32, f64, f32)> = Vec::new();
            let line = h.head.opening(h.w, h.spring, h.fine());
            let mid = v2(0.0, h.spring * 0.5);
            let inside = match h.fill {
                Fill::Open => None,
                Fill::Clear => Some((0.80, 0.0)),
                Fill::Stained => Some((0.80, 1.0)),
                Fill::Grille => Some((0.62, 2.0)),
            };
            if let Some((share, tint)) = inside {
                out.push((
                    m.shape(pane(&line, false, mid), Stuff::StainedGlass),
                    -s.thick * share,
                    tint,
                ));
                out.push((
                    m.shape(pane(&line, true, mid), Stuff::StainedGlass),
                    -s.thick * 0.25,
                    if h.fill == Fill::Grille { 6.0 } else { 5.0 },
                ));
            }
            if h.fill == Fill::Grille {
                let mut g = PieceMesh::default();
                let top = h.spring + rise;
                let (nx, ny) = ((h.w / 0.22).round() as i32, (top / 0.22).round() as i32);
                for i in 1..nx {
                    let x = h.w * (f64::from(i) / f64::from(nx) - 0.5);
                    join(&mut g, &tube(&[v3(x, 0.0, 0.0), v3(x, top, 0.0)], 0.014, 5));
                }
                for j in 1..ny {
                    let y = top * f64::from(j) / f64::from(ny);
                    join(
                        &mut g,
                        &tube(&[v3(-h.w * 0.5, y, 0.0), v3(h.w * 0.5, y, 0.0)], 0.014, 5),
                    );
                }
                out.push((m.shape(g, Stuff::WroughtIron), -0.12, 0.0));
            }
            let w = (h.w * 0.10).clamp(0.10, 0.34);
            let d = w * 0.42;
            let prof = [
                (0.0, 0.0),
                (0.0, 0.55),
                (0.28, 0.65),
                (0.36, 0.30),
                (0.62, 0.40),
                (0.72, 1.0),
                (0.95, 1.0),
                (1.0, 0.0),
            ]
            .map(|(x, z)| v2(x * w, z * d));
            // the moulding lies outside the opening, on the right of a line that runs clockwise
            let mut path = vec![v2(h.w * 0.5, 0.0)];
            path.extend(h.head.line(h.w, h.spring, 16));
            path.push(v2(-h.w * 0.5, 0.0));
            path.dedup_by(|a, b| a.distance(*b) < 1e-6);
            if s.frames[0] {
                out.push((
                    m.shape(moulding(&path, &prof, false), Stuff::Marble),
                    0.0,
                    0.0,
                ));
            }
            if s.frames[1] {
                out.push((
                    m.shape(behind(moulding(&path, &prof, false)), Stuff::Plaster),
                    -s.thick,
                    paint::BORDER,
                ));
            }
            out
        });
        let bears = std::mem::replace(&mut m.bears, false);
        for &(shape, z, tint) in parts.iter() {
            with_tint(m, tint, |m| f.moved(h.x, h.y, z).set(m, shape));
        }
        m.bears = bears;
    }
}

/// Profile of an eave cornice `(out, up)`, `out` wide and `h` high.
pub(crate) fn eave(out: f64, h: f64) -> Vec<DVec2> {
    let mut p = vec![
        v2(-0.05, 0.0),
        v2(out * 0.15, 0.0),
        v2(out * 0.18, h * 0.16),
    ];
    p.extend((0..=5).map(|i| {
        let t = f64::from(i) / 5.0 * FRAC_PI_2;
        v2(
            out * (0.22 + 0.55 * (1.0 - t.cos())),
            h * (0.20 + 0.42 * t.sin()),
        )
    }));
    p.extend(
        [
            (0.86, 0.64),
            (0.86, 0.72),
            (1.0, 0.76),
            (1.0, 0.96),
            (0.96, 1.0),
        ]
        .map(|(x, y)| v2(out * x, h * y)),
    );
    p.push(v2(-0.05, h));
    p
}

/// Cornice round a closed line in plan, given as (x, -z) counter-clockwise, at the height `y`.
pub(crate) fn round_cornice(
    m: &mut BuildingModel,
    plan: &[DVec2],
    y: f64,
    out: f64,
    h: f64,
    stuff: Stuff,
) {
    let path: Vec<DVec3> = plan.iter().map(|p| v3(p.x, y, -p.y)).collect();
    m.once(sweep(&eave(out, h), &path, DVec3::Y, true), stuff);
}

/// Rectangle in plan between two corners given as (x, z).
pub(crate) fn plan_rect(lo: DVec2, hi: DVec2) -> Vec<DVec2> {
    rect(v2(lo.x, -hi.y), v2(hi.x, -lo.y))
}

pub(crate) fn plan_ring(c: DVec3, r: f64, n: u32, turn: f64) -> Vec<DVec2> {
    (0..n)
        .map(|i| v2(c.x, -c.z) + DVec2::from_angle(TAU * f64::from(i) / f64::from(n) + turn) * r)
        .collect()
}

pub(crate) fn around(a: f64) -> DVec3 {
    v3(a.sin(), 0.0, a.cos())
}

/// Curved triangle that leads from an arch on a face up to a ring, seen from below.
pub(crate) fn pendentive(
    f: &Face,
    span: f64,
    spring: f64,
    head: Head,
    top: &dyn Fn(f64) -> DVec3,
) -> PieceMesh {
    let rise = head.rise(span);
    let half = span * 0.5;
    // height of the arch over a place x
    let arch = |x: f64| {
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..30 {
            let mid = (lo + hi) * 0.5;
            if head.half_at(mid * rise / half) * half > x.abs() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        spring + rise * lo
    };
    let at = |u: f64, v: f64| {
        let x = half * ((2.0 * u - 1.0) * FRAC_PI_2).sin();
        let (a, b) = (f.point(x, arch(x), 0.0), top(u));
        a.lerp(b, v) - f.out() * (b.y - a.y) * 0.08 * (PI * v).sin()
    };
    sheet(
        &at,
        24,
        10,
        &|u, v| (v2((u - 0.5) * span, v * rise), 0.0),
        false,
    )
}

struct Build {
    m: BuildingModel,
    w: Walls,
    /// Size of the blocks of brickwork inside the domes; 0 leaves them out, as nobody sees them.
    laid: f64,
}

const STONE: (Stuff, f32) = (Stuff::Limestone, 0.0);
/// Whitewashed stone inside.
const PALE: (Stuff, f32) = (Stuff::Limestone, 1.0);
const INNER: (Stuff, f32) = (Stuff::Plaster, paint::WHITE);
/// White and red stones in turn.
const ROW: [(Stuff, f32); 2] = [(Stuff::Marble, 0.0), (Stuff::Marble, 5.0)];
/// The paler pair of the court.
const PALE_ROW: [(Stuff, f32); 2] = [(Stuff::Marble, 0.0), (Stuff::Marble, 3.0)];
const SIDES: [DVec3; 4] = [DVec3::Z, DVec3::X, DVec3::NEG_Z, DVec3::NEG_X];
const CORNERS: [(f64, f64); 4] = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)];

/// Heights and scales shared by the parts.
struct Levels {
    /// Scale of heights and of widths against the real building.
    k: f64,
    u: f64,
    /// Roof of the outer walls.
    low: f64,
    /// Springing of the great arches and foot of the half domes.
    arch: f64,
    /// Foot and top of the drum.
    drum: [f64; 2],
}

fn levels(s: &SuleymaniyeSpec) -> Levels {
    let k = s.height / 53.0;
    Levels {
        k,
        u: s.dome / 26.5,
        low: 18.0 * k,
        arch: 24.5 * k,
        drum: [39.9 * k, 43.4 * k],
    }
}

pub fn suleymaniye(s: &SuleymaniyeSpec) -> Result<BuildingModel, String> {
    build(s, 0.0)
}

/// The mosque with the brick shells of its domes, ready to be taken apart by
/// [`crate::take_apart::cut`]. `size` is that of its bricks against hand-sized
/// blocks of ten.
pub fn suleymaniye_masonry(s: &SuleymaniyeSpec, size: f64) -> Result<BuildingModel, String> {
    build(s, size)
}

/// The mosque in under 60,000 closed pieces, for a building that is going to be hit.
pub fn suleymaniye_pieces(s: &SuleymaniyeSpec) -> Result<BuildingModel, String> {
    Ok(crate::take_apart::cut(
        &suleymaniye_masonry(s, 2.0)?,
        &crate::take_apart::Blocks::coarse(),
    ))
}

fn build(s: &SuleymaniyeSpec, laid: f64) -> Result<BuildingModel, String> {
    let ok = s.dome > 8.0
        && s.height > s.dome * 1.2
        && s.hall.min_element() > s.dome * 1.9
        && s.court.min_element() > 20.0
        && s.bays.iter().all(|b| (4..40).contains(b))
        && s.minarets.iter().all(|h| *h > s.height * 0.6);
    if !ok {
        return Err("a mosque of these sizes cannot stand".into());
    }
    let mut b = Build {
        m: BuildingModel {
            bears: true,
            ..Default::default()
        },
        w: Walls::default(),
        laid,
    };
    b.core(s);
    b.aisles(s);
    b.outer_walls(s);
    b.court(s);
    b.minarets(s);
    b.furnish(s);
    let h = s.hall * 0.5;
    b.m.storeys.push(Storey {
        outline: plan_rect(-h, h),
        holes: vec![],
        elevation: 0.0,
        height: s.height * 0.34,
    });
    crate::mosque_kit::unload_skins(&mut b.m);
    Ok(b.m)
}

impl Build {
    /// Brickwork between a painted dome at `at` and the lead `foot` above it.
    fn bricks(
        &mut self,
        at: DVec3,
        inner: &DomeLine,
        lead: &DomeLine,
        foot: f64,
        below: f64,
        a: [f64; 2],
    ) {
        if self.laid > 0.0 {
            with_tint(&mut self.m, 0.0, |m| {
                Shell {
                    inner,
                    lead,
                    foot,
                    below,
                    a,
                    size: self.laid,
                }
                .lay(m, at)
            });
        }
    }

    fn cornice(&mut self, plan: &[DVec2], y: f64, out: f64, h: f64, stuff: Stuff) {
        round_cornice(&mut self.m, plan, y, out, h, stuff);
    }

    /// Piers, great arches, half domes and the dome.
    fn core(&mut self, s: &SuleymaniyeSpec) {
        let l = levels(s);
        let (u, k) = (l.u, l.k);
        let r = s.dome * 0.5;
        let half = 2.6 * u; // half width of a pier
        let c = r + half - 0.55 * u;
        let span = 2.0 * (c - half);
        let head = Head::Pointed((l.drum[0] - 0.75 * k - l.arch) / (span * 0.5));
        for (sx, sz) in CORNERS {
            self.pier(v3(sx * c, 0.0, sz * c), half - 0.05, &l);
        }
        let deep = 2.0 * half;
        for out in SIDES {
            let f = Face::wall(out * (c - half), -out);
            voussoirs(
                &mut self.m,
                &f,
                span,
                l.arch,
                head,
                1.15 * u,
                [-deep * 0.55, 0.0],
                61,
                ROW,
            );
            // corners between the arch and the ring of the dome
            let ring = |x: f64| {
                let a = (x - 0.5) * FRAC_PI_2;
                (out * a.cos() + f.along * a.sin()) * r + DVec3::Y * (l.drum[0] + 0.05)
            };
            let wide = span + 2.2 * u;
            let full = Head::Pointed((l.drum[0] - 0.02 * k - l.arch) / (wide * 0.5));
            let g = pendentive(&f.moved(0.0, 0.0, -0.02), wide, l.arch, full, &ring);
            with_tint(&mut self.m, paint::STENCIL, |m| m.once(g, Stuff::Plaster));
        }
        // the narrow strips between two of them
        let wide = span + 2.2 * u;
        for (sx, sz) in CORNERS {
            let top = v3(sx, 0.0, sz) * r * 0.5f64.sqrt() + DVec3::Y * (l.drum[0] + 0.05);
            let edge = |x: f64, z: f64, out: DVec3, v: f64| {
                let a = v3(sx * x, l.arch, sz * z);
                a.lerp(top, v) - out * (top.y - a.y) * 0.08 * (PI * v).sin()
            };
            let (n, w) = (c - half + 0.02, wide * 0.5);
            let at = |x: f64, v: f64| {
                edge(w, n, v3(0.0, 0.0, -sz), v).lerp(edge(n, w, v3(-sx, 0.0, 0.0), v), x)
            };
            let g = sheet(
                &at,
                4,
                10,
                &|x, v| (v2((x - 0.5) * 2.0 * u, v * (l.drum[0] - l.arch)), 0.0),
                false,
            );
            with_tint(&mut self.m, paint::STENCIL, |m| {
                m.once(facing(g, DVec3::Y * l.arch), Stuff::Plaster)
            });
        }
        // the four round panels between the arches
        for i in 0..4 {
            let out = around(PI * 0.25 + FRAC_PI_2 * f64::from(i));
            let tilt = 0.40f64;
            let f = Face {
                at: out * (r + 1.0 * u) + DVec3::Y * (l.drum[0] - 4.4 * k),
                along: DVec3::Y.cross(-out),
                up: DVec3::Y * tilt.cos() - out * tilt.sin(),
            };
            self.medallion(&f, 2.5 * u);
        }
        self.drum(s, &l);
        for side in [1.0, -1.0] {
            self.half_dome(s, &l, side);
            self.window_wall(&l, side, span, head, c, half);
        }
        // the square block that carries the drum
        let w = r + 2.4 * u;
        let y = l.drum[0] - 1.6 * k;
        let leaf = Leaves {
            thick: 1.3 * u,
            outer: STONE,
            inner: INNER,
            frames: [false; 2],
        };
        for out in SIDES {
            // the crowns of the half domes pass under the block
            let low = if out.z.abs() > 0.5 { 0.5 * k } else { 0.0 };
            let f = Face::wall(out * w + DVec3::Y * y, out);
            self.w.wall(
                &mut self.m,
                &f,
                &rect(v2(-w, low), v2(w, 2.0 * k)),
                &[],
                &leaf,
            );
        }
        self.cornice(
            &plan_rect(v2(-w, -w), v2(w, w)),
            y + 2.0 * k,
            0.45,
            0.6,
            Stuff::Limestone,
        );
        let ring = plan_ring(DVec3::ZERO, r + 0.6 * u, 48, 0.0);
        let e = w + 0.4;
        Face::floor(DVec3::Y * (y + 2.0 * k + 0.55), DVec3::NEG_Z).put(
            &mut self.m,
            pierced(&rect(v2(-e, -e), v2(e, e)), &[ring], 0.0, 0.12, DVec2::ZERO),
            Stuff::Lead,
        );
        let q = c + half * 0.9;
        for (sx, sz) in CORNERS {
            self.turret(
                v3(sx * q, l.low, sz * q),
                2.75 * u,
                l.drum[0] + 0.6 * k - l.low,
            );
        }
    }

    /// Great pier with moulded bands, a muqarnas collar, and a hooded niche in every face.
    fn pier(&mut self, p: DVec3, core: f64, l: &Levels) {
        let (u, k) = (l.u, l.k);
        let y = l.arch - 1.5 * k;
        with_tint(&mut self.m, 1.0, |m| {
            m.block(
                p + v3(-core, 0.0, -core),
                p + v3(core, y, core),
                0.25 * u,
                Stuff::Limestone,
            )
        });
        let plan = plan_rect(v2(p.x - core, p.z - core), v2(p.x + core, p.z + core));
        for (y, o, h) in [
            (0.0, 0.22, 0.5),
            (2.6 * k, 0.20, 0.42),
            (9.4 * k, 0.20, 0.42),
        ] {
            self.cornice(&plan, y, o, h, Stuff::Marble);
        }
        for out in SIDES {
            let f = Face::wall(p + out * core, out);
            cornice(
                &mut self.m,
                &f.moved(0.0, y, 0.0),
                [-core, core],
                1.45 * k,
                0.42 * u,
                3,
                Stuff::Marble,
            );
            // a slim niche in bare stone
            let (w, sp) = (core * 0.42, 4.3 * k);
            let h = Head::Pointed(1.25);
            let o = h.opening(w, sp, 20);
            let g = f.moved(0.0, 3.5 * k, 0.0);
            let frame = rect(
                v2(-w * 0.5 - 0.30, -0.30),
                v2(w * 0.5 + 0.30, sp + h.rise(w) + 0.40),
            );
            g.put(
                &mut self.m,
                pierced(&frame, std::slice::from_ref(&o), 0.0, 0.20, v2(0.0, sp)),
                Stuff::Marble,
            );
            let path: Vec<DVec2> = frame.into_iter().rev().collect();
            g.moved(0.0, 0.0, 0.20).put(
                &mut self.m,
                moulding(&path, &band(0.14, 0.06), true),
                Stuff::Marble,
            );
        }
    }

    /// Round panel with a gilt rim: the word Allah in square Kufic.
    fn medallion(&mut self, f: &Face, r: f64) {
        let ring: Vec<DVec2> = (0..48)
            .map(|i| DVec2::from_angle(TAU * f64::from(i) / 48.0) * r)
            .collect();
        // measured in radii of the panel
        let mut g = pierced(&ring, &[], -0.06, 0.05, DVec2::ZERO);
        for v in &mut g.vertices {
            v.uv = v.uv.map(|x| x / r as f32);
            v.edge = r as f32;
        }
        with_tint(&mut self.m, glaze::ROUND, |m| {
            f.put(m, g, Stuff::GlazedTile)
        });
        let prof = [
            (-0.02, 0.0),
            (-0.02, 0.09),
            (0.03, 0.13),
            (0.07, 0.13),
            (0.10, 0.07),
            (0.13, 0.07),
            (0.14, -0.05),
        ]
        .map(|(x, z)| v2(x * r, z));
        f.put(&mut self.m, moulding(&ring, &prof, true), Stuff::Gilt);
    }

    fn drum(&mut self, s: &SuleymaniyeSpec, l: &Levels) {
        let (u, k) = (l.u, l.k);
        let r = s.dome * 0.5;
        let n = ((l.u * 8.0).round() as u32 * 4).max(12);
        let (thick, high) = (1.25 * u, l.drum[1] - l.drum[0]);
        let ro = r + thick;
        let step = TAU / f64::from(n);
        let w = 2.0 * ro * (step * 0.5).tan();
        let leaves = Leaves {
            thick,
            outer: STONE,
            inner: INNER,
            frames: [true, true],
        };
        let hole = Hole {
            x: 0.0,
            y: 0.55 * k,
            w: 1.32 * u,
            spring: 1.65 * k,
            head: Head::Pointed(1.05),
            fill: Fill::Clear,
        };
        for i in 0..n {
            let out = around(step * f64::from(i));
            let f = Face::wall(out * ro + DVec3::Y * l.drum[0], out);
            self.w.wall(
                &mut self.m,
                &f,
                &rect(v2(-w * 0.5, 0.0), v2(w * 0.5, high)),
                &[hole],
                &leaves,
            );
        }
        // a buttress over every joint, with a sloping lead cap
        let (bh, bw, bd) = (high * 0.80, 0.62 * u, 0.95 * u);
        let mut but = Copies::new(|m| {
            m.block(
                v3(-bw * 0.5, 0.0, -0.2),
                v3(bw * 0.5, bh, bd),
                0.04,
                Stuff::Limestone,
            );
            let side = [
                v2(-0.2, bh),
                v2(bd + 0.08, bh),
                v2(bd + 0.08, bh + 0.10),
                v2(-0.2, bh + 0.75 * k),
            ];
            let f = Face {
                at: DVec3::ZERO,
                along: DVec3::Z,
                up: DVec3::Y,
            };
            f.put(
                m,
                pierced(&side, &[], -bw * 0.62, bw * 0.62, DVec2::ZERO),
                Stuff::Lead,
            );
        });
        for i in 0..n {
            let a = step * (f64::from(i) + 0.5);
            but.put(
                &mut self.m,
                around(a) * (ro / (step * 0.5).cos()) + DVec3::Y * l.drum[0],
                a,
            );
        }
        self.cornice(
            &plan_ring(DVec3::ZERO, ro, n, step * 0.5),
            l.drum[1] - 0.05,
            0.42 * u,
            0.55 * k,
            Stuff::Limestone,
        );
        for (y, h) in [
            (l.drum[0] - 0.55 * k, 0.6 * k),
            (l.drum[1] - 0.10 * k, 0.5 * k),
        ] {
            self.inner_ring(DVec3::ZERO, r + 0.05, y, 0.42 * u, h, [0.0, TAU]);
        }
        let rise = s.height - l.drum[1];
        let at = DVec3::Y * l.drum[1];
        let inner = DomeLine::Round { r: r + 0.02, rise };
        self.painted_dome(at, &inner, [0.0, TAU], 32, paint::GREAT);
        let line = DomeLine::Round {
            r: ro + 0.15 * u,
            rise: rise + 0.75 * k,
        };
        self.bricks(at, &inner, &line, 0.45 * k, ro, [0.0, TAU]);
        lead_dome(&mut self.m, at + DVec3::Y * 0.45 * k, &line, [0.0, TAU], 96);
        finial(
            &mut self.m,
            at + DVec3::Y * (0.40 * k + line.height()),
            4.2 * k,
            0.0,
        );
    }

    /// Inside of a dome or half dome in painted plaster, in pieces of an eighth.
    fn painted_dome(&mut self, at: DVec3, line: &DomeLine, a: [f64; 2], gores: u32, tint: f32) {
        let parts = ((a[1] - a[0]) / (PI / 4.0)).round().max(1.0);
        let step = (a[1] - a[0]) / parts;
        let fine = if line.at(0.0).x > 6.0 {
            [16, 36]
        } else {
            [8, 16]
        };
        with_tint(&mut self.m, tint, |m| {
            let id = m.shape(
                shell(line, [0.0, step], 0.0, gores, true, fine),
                Stuff::Plaster,
            );
            for i in 0..parts as u32 {
                m.stand(id, at, a[0] + step * f64::from(i));
            }
        });
    }

    /// Moulded ring on the inside of a round wall, painted.
    fn inner_ring(&mut self, c: DVec3, r: f64, y: f64, out: f64, h: f64, a: [f64; 2]) {
        let g = inner_moulding(r, out, h, a);
        with_tint(&mut self.m, paint::BORDER, |m| {
            let id = m.shape(g, Stuff::Plaster);
            m.stand(id, c.with_y(y), 0.0);
        });
    }

    /// Half dome in front of (`side` 1) or behind the great dome, with three arches under it.
    fn half_dome(&mut self, s: &SuleymaniyeSpec, l: &Levels, side: f64) {
        let (u, k) = (l.u, l.k);
        let r = s.dome * 0.5 - 0.62 * u;
        let c = v3(0.0, 0.0, side * (s.dome * 0.5 + 1.0 * u));
        let turn = if side > 0.0 { 0.0 } else { PI };
        let a = [turn - FRAC_PI_2, turn + FRAC_PI_2];
        let (foot, win) = (l.arch, 2.9 * k);
        let rise = l.drum[0] - 1.3 * k - foot - win;
        let thick = 1.15 * u;
        let bays = 13u32;
        let step = PI / f64::from(bays);
        let ro = r + thick;
        let w = 2.0 * ro * (step * 0.5).tan();
        let leaves = Leaves {
            thick,
            outer: STONE,
            inner: INNER,
            frames: [true, true],
        };
        let hole = Hole {
            x: 0.0,
            y: 0.45 * k,
            w: 1.45 * u,
            spring: 1.25 * k,
            head: Head::Pointed(1.05),
            fill: Fill::Clear,
        };
        for i in 0..bays {
            let out = around(a[0] + step * (f64::from(i) + 0.5));
            let f = Face::wall(c + out * ro + DVec3::Y * foot, out);
            self.w.wall(
                &mut self.m,
                &f,
                &rect(v2(-w * 0.5, 0.0), v2(w * 0.5, win)),
                &[hole],
                &leaves,
            );
        }
        // the walk goes on round the foot of the half dome
        let mut part_ = Copies::new(|m| {
            walk(
                m,
                &Face::wall(DVec3::ZERO, DVec3::Z),
                2.0 * r * (step * 0.5).sin(),
                l,
            )
        });
        for i in 0..bays {
            let out = around(a[0] + step * (f64::from(i) + 0.5));
            part_.on(
                &mut self.m,
                &Face::wall(
                    c + out * r * (step * 0.5).cos() + DVec3::Y * (foot - 0.45 * k),
                    -out,
                ),
            );
        }
        // stone blocks take up its ends
        for sx in [1.0, -1.0] {
            let p = c + v3(sx * (r + 0.05 * u), foot, 0.0);
            self.m.block(
                p + v3(-0.80 * u, -1.45 * k, -0.55 * u),
                p + v3(0.80 * u, 0.22 * k, 0.55 * u),
                0.06,
                Stuff::Marble,
            );
        }
        let at = c + DVec3::Y * (foot + win);
        let inner = DomeLine::Round { r: r + 0.02, rise };
        self.painted_dome(at, &inner, a, 32, paint::HALF);
        for (y, h) in [(foot - 0.45 * k, 0.5 * k), (foot + win - 0.1 * k, 0.4 * k)] {
            self.inner_ring(c, r + 0.05, y, 0.36 * u, h, a);
        }
        let line = DomeLine::Round {
            r: ro + 0.12 * u,
            rise: rise + 0.7 * k,
        };
        self.bricks(at, &inner, &line, 0.35 * k, ro, a);
        lead_dome(&mut self.m, at + DVec3::Y * 0.35 * k, &line, a, 88);
        let path: Vec<DVec3> = (0..=bays)
            .map(|i| at + around(a[0] + step * f64::from(i)) * (ro / (step * 0.5).cos()))
            .collect();
        self.m.once(
            sweep(&eave(0.36 * u, 0.45 * k), &path, DVec3::Y, false),
            Stuff::Limestone,
        );

        // the wall between the great arch and the edge of the half dome
        let big = s.dome * 0.5 + 1.6 * u;
        let mut o = vec![v2(big, foot)];
        o.extend((0..=40).map(|i| {
            let a = PI * f64::from(i) / 40.0;
            v2(big * a.cos(), foot + (l.drum[0] - foot) * a.sin())
        }));
        o.push(v2(-r, foot));
        // a little behind the painted shell, so that its edge never shows
        o.extend((0..=96).map(|i| {
            let a = PI * (1.0 - f64::from(i) / 96.0);
            v2((r + 0.04) * a.cos(), foot + win + (rise + 0.07) * a.sin())
        }));
        o.push(v2(r, foot));
        o.dedup_by(|a, b| a.distance(*b) < 1e-6);
        let f = Face::wall(c, v3(0.0, 0.0, -side));
        with_tint(&mut self.m, paint::WHITE, |m| {
            f.put(
                m,
                pierced(&o, &[], -0.5 * u, 0.12, DVec2::ZERO),
                Stuff::Plaster,
            )
        });

        // three equal arches under the ring; the outer two open into small half domes
        let part = 28f64.to_radians();
        let chord = 2.0 * r * part.sin();
        let clear = chord - 0.9 * u;
        let head = Head::Pointed(1.04);
        let spring = foot - 0.95 * k - head.rise(clear);
        for i in [-1.0, 0.0, 1.0] {
            let t = turn + 2.0 * part * i;
            let out = around(t);
            let mid = c + out * r * part.cos();
            let f = Face::wall(mid, -out);
            voussoirs(
                &mut self.m,
                &f,
                clear,
                spring,
                head,
                0.62 * u,
                [-0.95 * u, 0.0],
                31,
                ROW,
            );
            let ring =
                |x: f64| c + around(t + part * (1.0 - 2.0 * x)) * r + DVec3::Y * (foot - 0.35 * k);
            let full = Head::Pointed((foot - 0.42 * k - spring) / (chord * 0.5));
            let g = pendentive(&f.moved(0.0, 0.0, -0.015), chord, spring, full, &ring);
            with_tint(&mut self.m, paint::STENCIL, |m| m.once(g, Stuff::Plaster));
            // masonry over the arch, and a shelf out to the round wall above
            let e = chord * 0.5 + 0.55 * u;
            let mut o = vec![v2(-e, spring - 0.9 * k), v2(-clear * 0.5, spring - 0.9 * k)];
            o.extend(head.line(clear, spring, 24).iter().rev());
            o.extend([
                v2(clear * 0.5, spring - 0.9 * k),
                v2(e, spring - 0.9 * k),
                v2(e, foot),
                v2(-e, foot),
            ]);
            f.put(
                &mut self.m,
                pierced(&o, &[], -0.95 * u, -0.03, DVec2::ZERO),
                Stuff::Limestone,
            );
            let q = r * part.cos();
            let edge = (0..=10).map(|j| {
                let a = part * 1.06 * (f64::from(j) / 5.0 - 1.0);
                v2(ro * a.sin(), ro * a.cos() - q)
            });
            let mut o: Vec<DVec2> = edge.rev().collect();
            o.extend([v2(-e, -0.4 * u), v2(e, -0.4 * u)]);
            Face::floor(mid + DVec3::Y * (foot - 0.55 * k), out).put(
                &mut self.m,
                pierced(&o, &[], 0.0, 0.5 * k, DVec2::ZERO),
                Stuff::Limestone,
            );
            if i == 0.0 {
                // the vault outside: a low lead roof on two walls
                let len = s.hall.y * 0.5 + 1.15 * u - mid.z.abs();
                let (hw, y0, y1) = (clear * 0.5 + 0.7 * u, l.low - 0.4, foot - 1.6 * k);
                let gable = [
                    v2(-hw, y0),
                    v2(-clear * 0.5 - 0.05, y0),
                    v2(-clear * 0.5 - 0.05, y1 - 0.3),
                    v2(clear * 0.5 + 0.05, y1 - 0.3),
                    v2(clear * 0.5 + 0.05, y0),
                    v2(hw, y0),
                    v2(hw, y1),
                    v2(-hw, y1),
                ];
                if y1 > spring + head.rise(clear) - 0.2 {
                    f.put(
                        &mut self.m,
                        pierced(&gable, &[], -len, -0.9 * u, DVec2::ZERO),
                        Stuff::Limestone,
                    );
                } else {
                    let mut o = vec![v2(-hw, y0), v2(-clear * 0.5, y0)];
                    o.extend(
                        head.line(clear + 0.1, spring, 24)
                            .iter()
                            .rev()
                            .map(|p| p.max(v2(f64::MIN, y0))),
                    );
                    o.extend([v2(clear * 0.5, y0), v2(hw, y0)]);
                    o.extend(
                        head.line(2.0 * hw, spring, 24)
                            .iter()
                            .map(|p| v2(p.x, (p.y + 0.35).max(y0 + 0.1))),
                    );
                    o.dedup_by(|a, b| a.distance(*b) < 1e-6);
                    f.put(
                        &mut self.m,
                        pierced(&o, &[], -len, -0.9 * u, DVec2::ZERO),
                        Stuff::Lead,
                    );
                }
                // short vault to the outer wall
                let len = s.hall.y * 0.5 - mid.z.abs();
                let line = head.line(clear, spring, 24);
                let at = |x: f64, v: f64| {
                    let q = x * (line.len() - 1) as f64;
                    let j = (q as usize).min(line.len() - 2);
                    let p = line[j].lerp(line[j + 1], q - j as f64);
                    f.point(p.x, p.y, -len * v)
                };
                let g = sheet(
                    &at,
                    24,
                    4,
                    &|x, v| (v2((x - 0.5) * clear * 1.6, v * len), 0.0),
                    false,
                );
                with_tint(&mut self.m, paint::ROSES, |m| {
                    m.once(facing(g, f.point(0.0, spring, -len * 0.5)), Stuff::Plaster)
                });
            } else {
                self.exedra(l, &f, clear * 0.5, spring, head.rise(clear));
            }
        }
        // the outer arches come down on corbels at the great piers
        for sx in [1.0, -1.0] {
            let a = 3.0 * part;
            let tip = c + v3(sx * r * a.sin(), 0.0, side * r * a.cos());
            for (y0, y1, e) in [
                (spring - 2.3 * k, spring - 1.7 * k, 0.34),
                (spring - 1.7 * k, spring - 1.1 * k, 0.46),
                (spring - 1.1 * k, foot - 0.5 * k, 0.56),
            ] {
                let (p, e) = (tip + v3(sx * 0.12 * u, 0.0, -side * 0.35 * u), e * u);
                with_tint(&mut self.m, 1.0, |m| {
                    m.block(
                        p + v3(-e, y0, -e * 1.5),
                        p + v3(e, y1, e * 1.5),
                        0.05,
                        Stuff::Limestone,
                    )
                });
            }
        }
        // end wall of the vault, with coloured windows
        let y0 = l.low - 0.6;
        let mut o = vec![v2(-clear * 0.5 - 0.3, y0), v2(clear * 0.5 + 0.3, y0)];
        o.extend(head.line(clear + 0.6, spring.max(y0 + 0.1), 24));
        let sill = l.low + 0.75 * k;
        let holes = [(0.0, 1.7, 2.3), (-2.5, 1.3, 1.1), (2.5, 1.3, 1.1)].map(|(x, w, sp)| Hole {
            x: x * u,
            y: sill,
            w: w * u,
            spring: sp * k,
            head: Head::Pointed(1.08),
            fill: Fill::Stained,
        });
        let end = Leaves {
            thick: 1.0 * u,
            outer: STONE,
            inner: INNER,
            frames: [true, true],
        };
        self.w.wall(
            &mut self.m,
            &Face::wall(
                v3(0.0, 0.0, side * (s.hall.y * 0.5 + 1.0 * u)),
                v3(0.0, 0.0, side),
            ),
            &o,
            &holes,
            &end,
        );
        // wall piers that carry the inner ends of the arches
        let ez = c.z + side * r * part.cos();
        let wall = side * s.hall.y * 0.5;
        let (z0, z1) = (ez.min(wall), ez.max(wall));
        let hw = 0.95 * u;
        let top = spring - 0.8 * k;
        for sx in [1.0, -1.0] {
            let x = sx * r * part.sin();
            with_tint(&mut self.m, 1.0, |m| {
                m.block(
                    v3(x - hw, 0.0, z0),
                    v3(x + hw, top, z1),
                    0.10,
                    Stuff::Limestone,
                );
                m.block(
                    v3(x - hw * 0.8, spring - 0.1, z0 + 0.2),
                    v3(x + hw * 0.8, foot, z1 - 0.2),
                    0.05,
                    Stuff::Limestone,
                );
            });
            let h = (z1 - z0) * 0.5;
            cornice(
                &mut self.m,
                &Face::wall(v3(x, top, ez), v3(0.0, 0.0, -side)),
                [-hw - 0.1, hw + 0.1],
                0.8 * k,
                0.28 * u,
                2,
                Stuff::Marble,
            );
            for q in [1.0, -1.0] {
                cornice(
                    &mut self.m,
                    &Face::wall(v3(x + q * hw, top, (z0 + z1) * 0.5), v3(q, 0.0, 0.0)),
                    [-h, h],
                    0.8 * k,
                    0.28 * u,
                    2,
                    Stuff::Marble,
                );
            }
        }
        // ceiling round the small half domes, cut along the lines of their arches
        let rr = chord * 0.5 - 0.45 * u;
        for sx in [1.0, -1.0] {
            let n = v2((2.0 * part).sin() * sx, (2.0 * part).cos());
            let o = v2(0.0, c.z.abs());
            let d = r * part.cos();
            let (xa, xb) = (r * part.sin() + 0.2 * u, s.dome * 0.5 + 4.8 * u);
            let box_ = rect(
                v2((sx * xa).min(sx * xb), o.y),
                v2((sx * xa).max(sx * xb), s.hall.y * 0.5),
            );
            let g = |p: DVec2| (p - o).dot(n) - d;
            let mut cut: Vec<DVec2> = Vec::new();
            for i in 0..box_.len() {
                let (p, q) = (box_[i], box_[(i + 1) % box_.len()]);
                if g(p) >= 0.0 {
                    cut.push(p);
                }
                if g(p) * g(q) < 0.0 {
                    cut.push(p.lerp(q, g(p) / (g(p) - g(q))));
                }
            }
            let side_dir = v2(n.y, -n.x);
            let arc: Vec<DVec2> = (0..=24)
                .map(|j| {
                    let t = PI * f64::from(j) / 24.0;
                    o + n * (d + rr * t.sin()) + side_dir * rr * t.cos()
                })
                .collect();
            let mut line = Vec::new();
            for i in 0..cut.len() {
                let (p, q) = (cut[i], cut[(i + 1) % cut.len()]);
                line.push(p);
                if g(p).abs() < 1e-6 && g(q).abs() < 1e-6 {
                    let near = arc[0].distance(p) < arc[24].distance(p);
                    let mut a = arc.clone();
                    if !near {
                        a.reverse();
                    }
                    line.extend(a);
                }
            }
            line.dedup_by(|a, b| a.distance(*b) < 1e-6);
            // drawn as (x, distance from the middle), laid on a floor that looks along `side`
            let line: Vec<DVec2> = line.iter().map(|p| v2(p.x * side, p.y)).collect();
            let f = Face::floor(DVec3::Y * spring, v3(0.0, 0.0, side));
            let line: Vec<DVec2> = line.iter().map(|p| v2(-p.x, p.y)).collect();
            with_tint(&mut self.m, paint::ROSES, |m| {
                f.put(
                    m,
                    pierced(&line, &[], 0.0, 0.35, DVec2::ZERO),
                    Stuff::Plaster,
                )
            });
        }
    }

    /// Small half dome behind an arch; `f` looks into the hall.
    fn exedra(&mut self, l: &Levels, f: &Face, r: f64, spring: f64, rise: f64) {
        let (u, k) = (l.u, l.k);
        let out = -f.out();
        let turn = out.x.atan2(out.z);
        let a = [turn - FRAC_PI_2, turn + FRAC_PI_2];
        let inner = DomeLine::Round { r, rise };
        self.painted_dome(f.at + DVec3::Y * spring, &inner, a, 20, paint::DOME);
        self.inner_ring(f.at, r + 0.03, spring - 0.2 * k, 0.26 * u, 0.35 * k, a);
        // outside: a low wall with windows over the roof, then lead
        let n = 7u32;
        let ro = r + 0.85 * u;
        let step = PI / f64::from(n);
        let w = 2.0 * ro * (step * 0.5).tan();
        let leaves = Leaves {
            thick: 0.5 * u,
            outer: STONE,
            inner: STONE,
            frames: [true, false],
        };
        let (foot, h) = (l.low - 0.3, 1.9 * k);
        let hole = Hole {
            x: 0.0,
            y: 0.45 * k,
            w: 0.95 * u,
            spring: 0.62 * k,
            head: Head::Pointed(1.05),
            fill: Fill::Clear,
        };
        for i in 0..n {
            let o = around(a[0] + step * (f64::from(i) + 0.5));
            let g = Face::wall(f.at + o * ro + DVec3::Y * foot, o);
            self.w.wall(
                &mut self.m,
                &g,
                &rect(v2(-w * 0.5, 0.0), v2(w * 0.5, h)),
                &[hole],
                &leaves,
            );
        }
        let top = f.at + DVec3::Y * (foot + h);
        let line = DomeLine::Round {
            r: ro + 0.2 * u,
            rise: spring + rise + 0.7 * k - top.y,
        };
        self.bricks(
            f.at + DVec3::Y * spring,
            &inner,
            &line,
            foot + h - spring,
            r + 0.33 * u,
            a,
        );
        lead_dome(&mut self.m, top, &line, a, 44);
    }

    /// Wall under a side arch: three rows of windows above, columns below, steps outside.
    fn window_wall(&mut self, l: &Levels, side: f64, span: f64, head: Head, c: f64, half: f64) {
        let (u, k) = (l.u, l.k);
        let x = side * (c - half * 0.1);
        let f = Face::wall(v3(x, 0.0, 0.0), v3(side, 0.0, 0.0));
        let base = 14.0 * k;
        let mut o = vec![v2(-span * 0.5, base), v2(span * 0.5, base)];
        o.extend(head.line(span, l.arch, 48));
        let mut holes = Vec::new();
        for (y, n, w, sp) in [
            (16.6, 9u32, 1.55, 2.2),
            (22.0, 9, 1.55, 2.2),
            (28.0, 5, 1.7, 2.6),
        ] {
            let y = y * k;
            let top = y + (sp + 1.6) * k;
            let room = if top > l.arch {
                head.half_at((top - l.arch) / (span * 0.5))
            } else {
                0.96
            };
            let pitch = span * room / f64::from(n);
            for i in 0..n {
                let x = (f64::from(i) - f64::from(n - 1) * 0.5) * pitch;
                holes.push(Hole {
                    x,
                    y,
                    w: w * u,
                    spring: sp * k,
                    head: Head::Pointed(1.08),
                    fill: Fill::Clear,
                });
            }
        }
        let leaves = Leaves {
            thick: 1.3 * u,
            outer: STONE,
            inner: INNER,
            frames: [true, true],
        };
        self.w.wall(&mut self.m, &f, &o, &holes, &leaves);
        // a walk on muqarnas along the foot of the windows
        let g = Face::wall(
            v3(x - side * 1.3 * u, base - 0.45 * k, 0.0),
            v3(-side, 0.0, 0.0),
        );
        walk(&mut self.m, &g, span, l);
        // arcade on two great columns
        let (big, post, spring, edge) = (9.4 * u, 0.65 * u, 8.9 * k, span * 0.5);
        let col = big * 0.5 + post;
        let small = edge - col - 2.0 * post;
        let arches = [
            (-(col + post + small * 0.5), small),
            (0.0, big),
            (col + post + small * 0.5, small),
        ];
        let round = Head::Pointed(1.02);
        let mut line = vec![v2(-edge, spring)];
        for (x, w) in arches {
            line.extend(moved(&round.line(w, spring, 40), v2(x, 0.0)).iter().rev());
        }
        line.extend([v2(edge, spring), v2(edge, base), v2(-edge, base)]);
        let deep = 1.25 * u;
        with_tint(&mut self.m, 1.0, |m| {
            f.put(
                m,
                pierced(&line, &[], -deep, 0.0, DVec2::ZERO),
                Stuff::Limestone,
            )
        });
        for g in [f, Face::wall(f.point(0.0, 0.0, -deep), -f.out())] {
            for (x, w) in arches {
                voussoirs(
                    &mut self.m,
                    &g.moved(x, 0.0, 0.0),
                    w,
                    spring,
                    round,
                    0.75 * u,
                    [-0.25, 0.05],
                    25,
                    ROW,
                );
            }
        }
        for (i, z) in [col, -col].into_iter().enumerate() {
            let spec = ColumnSpec {
                h: spring,
                r: 0.62 * u,
                block: 0.85 * u,
                tint: 1.0 + i as f32,
            };
            Copies::new(|m| column(m, &spec)).put(&mut self.m, f.point(z, 0.0, -deep * 0.5), 0.0);
        }
        // stepped back of the arch, outside, with lead on every step
        let out = Face::wall(v3(side * (c + half * 0.55), 0.0, 0.0), v3(side, 0.0, 0.0));
        let (n, big) = (7u32, edge + 1.9 * u);
        let (y0, crown) = (l.arch - 1.0 * k, l.drum[0] - 1.6 * k);
        let level = |i: u32| y0 + (crown - y0) * f64::from(i) / f64::from(n);
        let steps: Vec<(f64, f64, f64)> = (0..n)
            .map(|i| {
                let w = big * head.half_at(((level(i) - l.arch) / big).max(0.0)) + 0.5 * u;
                (w.max(3.0 * u), level(i), level(i + 1))
            })
            .collect();
        let right: Vec<DVec2> = steps
            .iter()
            .flat_map(|(w, a, b)| [v2(*w, *a), v2(*w, *b)])
            .collect();
        let mut ring = right.clone();
        ring.extend(right.iter().rev().map(|p| v2(-p.x, p.y)));
        ring.push(v2(-edge, y0));
        ring.extend(head.line(span, l.arch, 48).iter().rev());
        ring.push(v2(edge, y0));
        out.put(
            &mut self.m,
            pierced(&ring, &[], -half * 0.95, 0.0, DVec2::ZERO),
            Stuff::Limestone,
        );
        for (i, (w, _, b)) in steps.iter().enumerate() {
            let next = steps.get(i + 1).map_or(0.0, |s| s.0);
            for sx in [1.0, -1.0] {
                let p = [
                    out.point(sx * (next - 0.05), *b, 0.15),
                    out.point(sx * (w + 0.12), b + 0.16, -half * 1.02),
                ];
                self.m
                    .block(p[0].min(p[1]), p[0].max(p[1]), 0.04, Stuff::Lead);
            }
        }
    }

    /// Eight-sided turret with blind arches, a cornice and a small lead dome.
    fn turret(&mut self, foot: DVec3, r: f64, h: f64) {
        let n = 8u32;
        let step = TAU / f64::from(n);
        let w = 2.0 * r * (step * 0.5).tan();
        let head = Head::OTTOMAN;
        let (up, nw, sp) = (h * 0.62, w * 0.56, h * 0.16);
        let o = moved(&head.opening(nw, sp, 16), v2(0.0, up));
        let mut p = vec![v2(nw * 0.5, up)];
        p.extend(moved(&head.line(nw, sp, 16), v2(0.0, up)));
        p.push(v2(-nw * 0.5, up));
        let mut side = Copies::new(|m| {
            let f = Face::wall(DVec3::Z * r, DVec3::Z);
            f.put(
                m,
                pierced(
                    &rect(v2(-w * 0.5, 0.0), v2(w * 0.5, h)),
                    std::slice::from_ref(&o),
                    -0.35,
                    0.0,
                    DVec2::ZERO,
                ),
                Stuff::Limestone,
            );
            f.moved(0.0, 0.0, -0.30).put(
                m,
                pierced(&o, &[], -0.1, 0.0, DVec2::ZERO),
                Stuff::Limestone,
            );
            f.put(m, moulding(&p, &band(0.14, 0.07), false), Stuff::Marble);
        });
        for i in 0..n {
            side.put(&mut self.m, foot, step * f64::from(i));
        }
        for (y, o, t) in [(h * 0.50, 0.16, 0.3), (h - 0.05, 0.36, 0.55)] {
            self.cornice(
                &plan_ring(foot, r / (step * 0.5).cos(), n, step * 0.5),
                foot.y + y,
                o,
                t,
                Stuff::Limestone,
            );
        }
        let at = foot + DVec3::Y * (h + 0.45);
        let line = DomeLine::Round {
            r: r * 1.10,
            rise: r * 1.02,
        };
        self.bricks(
            at,
            &DomeLine::Round {
                r: r * 0.68,
                rise: r * 0.66,
            },
            &line,
            0.0,
            r,
            [0.0, TAU],
        );
        lead_dome(&mut self.m, at, &line, [0.0, TAU], 24);
        finial(&mut self.m, at + DVec3::Y * r, r * 0.75, 0.0);
    }

    /// Low dome on a ring of windows over a hole in a ceiling at `ceil`.
    fn small_dome(&mut self, c: DVec3, r: f64, ceil: f64, l: &Levels) {
        let (u, k) = (l.u, l.k);
        self.inner_ring(c, r + 0.05, ceil + 0.1, 0.30 * u, 0.45 * k, [0.0, TAU]);
        let n = (r / u * 2.6).round().max(8.0) as u32;
        let (step, thick, high) = (TAU / f64::from(n), 0.7 * u, 2.1 * k);
        let ro = r + thick;
        let bw = 2.0 * ro * (step * 0.5).tan();
        let leaves = Leaves {
            thick,
            outer: STONE,
            inner: INNER,
            frames: [true, false],
        };
        let hole = Hole {
            x: 0.0,
            y: 0.55 * k,
            w: 0.92 * u,
            spring: 0.72 * k,
            head: Head::Pointed(1.05),
            fill: Fill::Clear,
        };
        for i in 0..n {
            let out = around(step * f64::from(i));
            let g = Face::wall(c + out * ro + DVec3::Y * (ceil + 0.5), out);
            self.w.wall(
                &mut self.m,
                &g,
                &rect(v2(-bw * 0.5, 0.0), v2(bw * 0.5, high)),
                &[hole],
                &leaves,
            );
        }
        let at = c + DVec3::Y * (ceil + 0.5 + high);
        let rise = r * 0.80;
        let inner = DomeLine::Round { r: r + 0.02, rise };
        self.painted_dome(at, &inner, [0.0, TAU], 16, paint::DOME);
        let line = DomeLine::Round {
            r: ro + 0.12,
            rise: rise + 0.5 * k,
        };
        self.bricks(at, &inner, &line, 0.25, ro, [0.0, TAU]);
        self.cornice(
            &plan_ring(c, ro, n, step * 0.5),
            at.y - 0.05,
            0.24 * u,
            0.34 * k,
            Stuff::Limestone,
        );
        lead_dome(&mut self.m, at + DVec3::Y * 0.25, &line, [0.0, TAU], 40);
        finial(
            &mut self.m,
            at + DVec3::Y * (rise + 0.5 * k + 0.2),
            1.5 * k,
            0.0,
        );
    }

    /// Five domed bays on each side of the hall.
    fn aisles(&mut self, s: &SuleymaniyeSpec) {
        let l = levels(s);
        let (u, k) = (l.u, l.k);
        let (x0, x1) = (s.dome * 0.5 + 1.0 * u, s.hall.x * 0.5);
        let bays = aisle_bays(s);
        let ceil = l.low - 0.8 * k;
        let hx = (x1 - x0) * 0.5;
        for side in [1.0, -1.0] {
            let mid = side * (x0 + x1) * 0.5;
            for (z, w) in bays {
                let r = aisle_dome(s, w);
                let ring = plan_ring(DVec3::ZERO, r, 40, 0.0);
                let f = Face::floor(v3(mid, ceil, z), DVec3::NEG_Z);
                let g = pierced(
                    &rect(v2(-hx, -w * 0.5), v2(hx, w * 0.5)),
                    &[ring],
                    0.0,
                    0.5,
                    DVec2::ZERO,
                );
                with_tint(&mut self.m, paint::ROSES, |m| f.put(m, g, Stuff::Plaster));
                self.small_dome(v3(mid, 0.0, z), r, ceil, &l);
            }
            // arches across the aisle between the bays
            let clear = 2.0 * hx - 1.6 * u;
            let sp = 9.4 * k;
            let head = Head::Pointed(((ceil - 0.8 * k - sp) / (clear * 0.5)).min(1.1));
            let mut o = vec![v2(-hx, sp - 0.6), v2(-clear * 0.5, sp - 0.6)];
            o.extend(head.line(clear, sp, 36).iter().rev());
            o.extend([
                v2(clear * 0.5, sp - 0.6),
                v2(hx, sp - 0.6),
                v2(hx, ceil),
                v2(-hx, ceil),
            ]);
            for (z, w) in &bays[..4] {
                let z = z + w * 0.5;
                let f = Face::wall(v3(mid, 0.0, z + 0.6 * u), DVec3::Z);
                with_tint(&mut self.m, 1.0, |m| {
                    f.put(
                        m,
                        pierced(&o, &[], -1.2 * u, 0.0, DVec2::ZERO),
                        Stuff::Limestone,
                    )
                });
                for g in [f, Face::wall(v3(mid, 0.0, z - 0.6 * u), DVec3::NEG_Z)] {
                    voussoirs(
                        &mut self.m,
                        &g,
                        clear,
                        sp,
                        head,
                        0.7 * u,
                        [-0.3, 0.04],
                        33,
                        ROW,
                    );
                }
                let e = v3(mid + side * (hx - 0.4 * u), 0.0, z);
                with_tint(&mut self.m, 1.0, |m| {
                    m.block(
                        e - v3(0.4 * u, 0.0, 0.6 * u),
                        e + v3(0.4 * u, sp - 0.6, 0.6 * u),
                        0.06,
                        Stuff::Limestone,
                    )
                });
            }
        }
    }

    /// Outer walls with three rows of windows, buttresses, side galleries, roof and floor.
    fn outer_walls(&mut self, s: &SuleymaniyeSpec) {
        let l = levels(s);
        let (u, k) = (l.u, l.k);
        let t = 2.2 * u;
        let (hx, hz) = (s.hall.x * 0.5 + t, s.hall.y * 0.5 + t);
        let leaves = Leaves {
            thick: t,
            outer: STONE,
            inner: PALE,
            frames: [true, true],
        };
        for out in SIDES {
            let (w, d) = if out.x == 0.0 { (hx, hz) } else { (hz, hx) };
            let n = (2.0 * w / (4.55 * u)).round() as u32 | 1;
            let pitch = 2.0 * (w - t) / f64::from(n);
            for j in 0..n {
                let x = (f64::from(j) - f64::from(n / 2)) * pitch;
                let f = Face::wall(out * d + DVec3::Y.cross(out) * x, out);
                let a = -pitch * 0.5 - if j == 0 { t } else { 0.0 };
                let b = pitch * 0.5 + if j + 1 == n { t } else { 0.0 };
                let fill = if out == DVec3::NEG_Z {
                    Fill::Stained
                } else {
                    Fill::Clear
                };
                let mut holes = vec![
                    Hole {
                        x: 0.0,
                        y: 1.3 * k,
                        w: 1.75 * u,
                        spring: 3.1 * k,
                        head: Head::Flat,
                        fill: Fill::Grille,
                    },
                    Hole {
                        x: 0.0,
                        y: 7.3 * k,
                        w: 1.7 * u,
                        spring: 2.6 * k,
                        head: Head::Pointed(1.08),
                        fill,
                    },
                    Hole {
                        x: 0.0,
                        y: 12.6 * k,
                        w: 1.7 * u,
                        spring: 1.9 * k,
                        head: Head::Pointed(1.08),
                        fill,
                    },
                ];
                if j == n / 2 && out == DVec3::NEG_Z {
                    holes.drain(..2); // the prayer niche stands here
                } else if j.abs_diff(n / 2) == 1 && out == DVec3::NEG_Z {
                    holes.clear(); // tiles and round panels beside the niche
                } else if j == n / 2 && out == DVec3::Z {
                    holes = vec![Hole {
                        x: 0.0,
                        y: 0.0,
                        w: 2.6 * u,
                        spring: 3.9 * k,
                        head: Head::Pointed(0.35),
                        fill: Fill::Open,
                    }];
                }
                self.w.wall(
                    &mut self.m,
                    &f,
                    &rect(v2(a, -1.6), v2(b, l.low)),
                    &holes,
                    &leaves,
                );
                if holes.first().is_some_and(|h| h.fill == Fill::Grille) {
                    self.lunette(&f.moved(0.0, 4.85 * k, 0.0), 2.05 * u, false);
                    self.lunette(
                        &Face::wall(f.point(0.0, 4.85 * k, -t), -out),
                        2.05 * u,
                        true,
                    );
                }
            }
        }
        let plan = plan_rect(v2(-hx, -hz), v2(hx, hz));
        for (y, o, h) in [
            (l.low - 0.05, 0.55 * u, 0.8 * k),
            (6.3 * k, 0.14, 0.3),
            (-1.6, 0.45, 1.3),
        ] {
            self.cornice(&plan, y, o, h, Stuff::Limestone);
        }
        // lead roof of the aisles, open under the domes
        let q = s.dome * 0.5 + 1.75 * u;
        let mid = (s.dome * 0.5 + 1.0 * u + s.hall.x * 0.5) * 0.5;
        // the square under the dome, the two half domes with the smaller ones and the vaults behind
        // them make one opening
        let z0 = s.dome * 0.5 + 1.0 * u;
        let part = 28f64.to_radians();
        let r = s.dome * 0.5 - 0.62 * u;
        let clear = 2.0 * r * part.sin() - 0.9 * u;
        let reach = |a: f64| {
            let ex = {
                // far side of the circle of a small half dome, seen from the middle of the big one
                let (d, rr, t) = (r * part.cos(), clear * 0.5 + 0.4 * u, a.abs() - 2.0 * part);
                let h = d * t.sin();
                if h.abs() < rr {
                    d * t.cos() + (rr * rr - h * h).sqrt()
                } else {
                    0.0
                }
            };
            let vault = ((clear * 0.5 + 0.3 * u) / a.sin().abs().max(1e-6))
                .min((s.hall.y * 0.5 + 0.2 * u - z0) / a.cos().max(1e-6));
            (r + 0.3 * u).max(ex).max(vault)
        };
        let mut hole = Vec::new();
        for sz in [-1.0, 1.0] {
            hole.push(v2(sz * q, sz * (s.dome * 0.5 - 0.5 * u)));
            hole.extend((0..=96).map(|i| {
                let a = PI * (0.5 - f64::from(i) / 96.0);
                v2(sz * reach(a) * a.sin(), sz * (z0 + reach(a) * a.cos()))
            }));
            hole.push(v2(-sz * q, sz * (s.dome * 0.5 - 0.5 * u)));
        }
        let mut holes = vec![hole];
        for (z, w) in aisle_bays(s) {
            for sx in [1.0, -1.0] {
                holes.push(plan_ring(
                    v3(sx * mid, 0.0, z),
                    aisle_dome(s, w) + 0.3 * u,
                    24,
                    0.0,
                ));
            }
        }
        let e = v2(hx + 0.4, hz + 0.4);
        Face::floor(DVec3::Y * (l.low + 0.35), DVec3::NEG_Z).put(
            &mut self.m,
            pierced(&rect(-e, e), &holes, 0.0, 0.35, DVec2::ZERO),
            Stuff::Lead,
        );
        // the carpet: long strips, one row of places for prayer each
        let rows = (s.hall.y / 1.32).round() as u32;
        let dz = s.hall.y / f64::from(rows);
        let w = s.hall.x * 0.5;
        let strip = self.m.shape(
            pierced(
                &rect(v2(-w, 0.004), v2(w, dz - 0.004)),
                &[],
                -0.02,
                0.012,
                DVec2::ZERO,
            ),
            Stuff::Cloth,
        );
        for i in 0..rows {
            Face::floor(
                v3(0.0, 0.0, s.hall.y * 0.5 - dz * f64::from(i)),
                DVec3::NEG_Z,
            )
            .set(&mut self.m, strip);
        }
        self.m.block(
            v3(-hx, -1.6, -hz),
            v3(hx, -0.02, hz),
            0.02,
            Stuff::Limestone,
        );
        // stepped buttresses on the prayer wall
        let n = 6u32;
        for i in 0..n {
            let x = (f64::from(i) - f64::from(n - 1) * 0.5) * 2.0 * hx / f64::from(n);
            let mut o = vec![v2(0.0, -1.6), v2(3.0 * u, -1.6)];
            for j in 0..5 {
                let (d, y) = (
                    3.0 * u * (1.0 - f64::from(j) * 0.16),
                    7.0 * k + 2.1 * k * f64::from(j),
                );
                o.extend([v2(d, y), v2(d - 0.48 * u, y)]);
            }
            o.push(v2(0.0, l.low - 0.8 * k));
            let f = Face {
                at: v3(x, 0.0, -hz),
                along: DVec3::NEG_Z,
                up: DVec3::Y,
            };
            f.put(
                &mut self.m,
                pierced(&o, &[], -0.8 * u, 0.8 * u, DVec2::ZERO),
                Stuff::Limestone,
            );
        }
        for side in [1.0, -1.0] {
            self.gallery(s, &l, side, hx);
        }
        // stepped walls that lead the push of the dome down to the sides
        let q = s.dome * 0.5 + 5.0 * u;
        let c = q - 0.4 * u;
        let len = (hx - q) / 5.0;
        for (sx, sz) in CORNERS {
            for j in 0..5 {
                let j = f64::from(j);
                let (a, b) = (sx * (q + len * j), sx * (q + len * (j + 1.0)));
                let y = l.low + (13.0 - 2.55 * j) * k;
                let (lo, hi) = (
                    v3(a.min(b), l.low, sz * c - 0.8 * u),
                    v3(a.max(b), y, sz * c + 0.8 * u),
                );
                self.m.block(lo, hi, 0.04, Stuff::Limestone);
                self.m.block(
                    lo.with_y(y) - v3(0.1, 0.0, 0.12),
                    hi + v3(0.1, 0.16, 0.12),
                    0.05,
                    Stuff::Lead,
                );
            }
        }
    }

    /// Pointed panel over a window with red and white stones round it, tiled inside the hall.
    fn lunette(&mut self, f: &Face, w: f64, tile: bool) {
        let head = Head::Pointed(1.05);
        voussoirs(&mut self.m, f, w, 0.0, head, 0.30, [0.0, 0.07], 13, ROW);
        let (stuff, tint) = if tile {
            (Stuff::GlazedTile, glaze::IZNIK)
        } else {
            (Stuff::Marble, 0.0)
        };
        let g = pierced(&head.line(w, 0.0, 16), &[], 0.0, 0.025, v2(0.0, w * 0.2));
        with_tint(&mut self.m, tint, |m| f.put(m, g, stuff));
    }

    /// Two storeys of arches in front of a side wall, under a wide eave.
    fn gallery(&mut self, s: &SuleymaniyeSpec, l: &Levels, side: f64, x: f64) {
        let (u, k) = (l.u, l.k);
        let deep = 4.2 * u;
        let len = s.hall.y * 0.62;
        let n = (len / (3.6 * u)).round() as u32 | 1;
        let pitch = len / f64::from(n);
        let f = Face::wall(v3(side * (x + deep), 0.0, 0.0), v3(side, 0.0, 0.0));
        let head = Head::Pointed(1.06);
        let clear = pitch - 0.85 * u;
        let floors = [
            (-1.0 * k, 4.3 * k, 6.4 * k, 1.0),
            (6.4 * k, 2.6 * k, 11.8 * k, 4.0),
        ];
        for (j, (y0, col, y1, tint)) in floors.into_iter().enumerate() {
            let mut post = Copies::new(|m| {
                column(
                    m,
                    &ColumnSpec {
                        h: col,
                        r: 0.23 * u,
                        block: 0.36 * u,
                        tint,
                    },
                )
            });
            for i in 0..=n {
                post.put(
                    &mut self.m,
                    f.point((f64::from(i) - f64::from(n) * 0.5) * pitch, y0, -0.35 * u),
                    0.0,
                );
            }
            let mut bay = Copies::new(|m| {
                let g = Face::wall(DVec3::ZERO, DVec3::Z);
                let mut o = vec![v2(-pitch * 0.5, col)];
                o.extend(head.line(clear, col, 20).iter().rev());
                o.extend([
                    v2(pitch * 0.5, col),
                    v2(pitch * 0.5, y1 - y0),
                    v2(-pitch * 0.5, y1 - y0),
                ]);
                g.put(
                    m,
                    pierced(&o, &[], -0.7 * u, 0.0, DVec2::ZERO),
                    Stuff::Limestone,
                );
                voussoirs(m, &g, clear, col, head, 0.36 * u, [-0.2, 0.05], 17, ROW);
                if j == 1 {
                    let id = m.shape(
                        lattice(pitch - 0.5 * u, 0.95, 0.26, 0.09, 0.09),
                        Stuff::Marble,
                    );
                    m.stand(id, v3(0.0, 0.0, -0.35 * u), 0.0);
                }
            });
            for i in 0..n {
                bay.on(
                    &mut self.m,
                    &f.moved((f64::from(i) - f64::from(n - 1) * 0.5) * pitch, y0, 0.0),
                );
            }
            let (lo, hi) = (
                f.point(-len * 0.5 - 0.5, y0 - 0.25, 0.1),
                f.point(len * 0.5 + 0.5, y0, -deep),
            );
            self.m.block(lo.min(hi), lo.max(hi), 0.04, Stuff::Marble);
        }
        // eave of lead
        let (y, e) = (11.8 * k, 1.5 * u);
        let o = [
            v2(-deep, y + 0.4),
            v2(0.0, y),
            v2(e, y - 0.35),
            v2(e, y - 0.20),
            v2(0.0, y + 0.28),
            v2(-deep, y + 1.9 * k),
        ];
        let g = Face {
            at: v3(side * (x + deep), 0.0, 0.0),
            along: v3(side, 0.0, 0.0),
            up: DVec3::Y,
        };
        g.put(
            &mut self.m,
            pierced(&o, &[], -len * 0.5 - 0.9, len * 0.5 + 0.9, DVec2::ZERO),
            Stuff::Lead,
        );
        // stepped masses at both ends
        for q in [1.0, -1.0] {
            let z = q * (len * 0.5 + 1.6 * u);
            let mut y = -1.6;
            for (j, top) in [6.4, 11.0, 15.0, 19.0].into_iter().enumerate() {
                let (top, d) = (top * k, deep + 0.6 - j as f64 * 1.15 * u);
                let (a, b) = (side * x, side * (x + d));
                let (lo, hi) = (
                    v3(a.min(b), y, z - 1.25 * u),
                    v3(a.max(b), top, z + 1.25 * u),
                );
                self.m.block(lo, hi, 0.05, Stuff::Limestone);
                self.m.block(
                    lo.with_y(top) - v3(0.14, 0.0, 0.14),
                    hi + v3(0.14, 0.2, 0.14),
                    0.05,
                    Stuff::Lead,
                );
                y = top;
            }
        }
    }

    /// Forecourt: domed walks round a paved court with a fountain house.
    fn court(&mut self, s: &SuleymaniyeSpec) {
        let l = levels(s);
        let (u, k) = (l.u, l.k);
        let z0 = s.hall.y * 0.5 + 2.2 * u;
        let [nx, nz] = s.bays;
        let (dx, dz) = (s.court.x / f64::from(nx), s.court.y / f64::from(nz));
        let (hx, z1) = (s.court.x * 0.5, z0 + s.court.y);
        let at = |i: f64, j: f64| v3(-hx + dx * i, 0.0, z0 + dz * j);
        let (col, tall) = (5.9 * k, 7.9 * k);
        let head = Head::Pointed(1.04);
        let mut posts =
            [(col, 1.0), (col, 2.0), (col, 4.0), (tall, 1.0), (tall, 2.0)].map(|(h, tint)| {
                Copies::new(|m| {
                    column(
                        m,
                        &ColumnSpec {
                            h,
                            r: 0.36 * u,
                            block: 0.56 * u,
                            tint,
                        },
                    )
                })
            });
        for i in 1..nx {
            for j in 1..nz {
                if i == 1 || i == nx - 1 || j == 1 || j == nz - 1 {
                    let kind = if j == 1 {
                        3 + (i % 2) as usize
                    } else {
                        ((i + j) % 3) as usize
                    };
                    posts[kind].put(&mut self.m, at(f64::from(i), f64::from(j)), 0.0);
                }
            }
        }
        // inner arcades; the side of the mosque is taller
        let wide = 0.8 * u;
        let top_of = |col: f64| col + head.rise(dx.max(dz) - 1.05 * u) + 1.15 * k;
        let tops = [top_of(col), top_of(tall)];
        let mut bay = [(dx, 0usize), (dx, 1), (dz, 0)].map(|(w, high)| {
            let (col, top) = ([col, tall][high], tops[high]);
            Copies::new(|m| arcade_bay(m, w, col, top, wide, head, u, k))
        });
        for i in 1..nx - 1 {
            let x = f64::from(i) + 0.5;
            bay[0].on(
                &mut self.m,
                &Face::wall(at(x, f64::from(nz - 1)), DVec3::NEG_Z),
            );
            bay[1].on(&mut self.m, &Face::wall(at(x, 1.0), DVec3::Z));
        }
        for j in 1..nz - 1 {
            let z = f64::from(j) + 0.5;
            bay[2].on(&mut self.m, &Face::wall(at(1.0, z), DVec3::X));
            bay[2].on(
                &mut self.m,
                &Face::wall(at(f64::from(nx - 1), z), DVec3::NEG_X),
            );
        }
        // a dome over every bay of the walk
        let r = dx.min(dz) * 0.5 - 0.5 * u;
        let mut roof = tops.map(|top| {
            let mut b = Self {
                m: BuildingModel {
                    bears: true,
                    ..Default::default()
                },
                w: Walls::default(),
                laid: self.laid,
            };
            b.walk_dome(v2(dx, dz), r, top, u, k);
            Copies::new(|m| *m = b.m)
        });
        for i in 0..nx {
            for j in 0..nz {
                if i == 0 || i == nx - 1 || j == 0 || j == nz - 1 {
                    roof[usize::from(j == 0)].put(
                        &mut self.m,
                        at(f64::from(i) + 0.5, f64::from(j) + 0.5),
                        0.0,
                    );
                }
            }
        }
        // the bay before the door stands higher: writing under a crest of leaves
        let mid = Face::wall(
            at(f64::from(nx) * 0.5, 1.0) + v3(0.0, tops[1], wide * 0.5),
            DVec3::Z,
        );
        let (hw, high) = (dx * 0.5 + 0.25 * u, 2.3 * k);
        mid.put(
            &mut self.m,
            pierced(
                &rect(v2(-hw, 0.0), v2(hw, high)),
                &[],
                -wide,
                0.10,
                DVec2::ZERO,
            ),
            Stuff::Marble,
        );
        let g = mid.moved(0.0, 0.0, 0.10);
        with_tint(&mut self.m, glaze::KUFIC, |m| {
            g.put(
                m,
                moulding(
                    &[v2(-hw * 0.84, high * 0.5), v2(hw * 0.84, high * 0.5)],
                    &band(1.15 * k, 0.05),
                    false,
                ),
                Stuff::GlazedTile,
            )
        });
        let frame: Vec<DVec2> = rect(
            v2(-hw * 0.88, high * 0.5 - 0.72 * k),
            v2(hw * 0.88, high * 0.5 + 0.72 * k),
        )
        .into_iter()
        .rev()
        .collect();
        g.put(
            &mut self.m,
            moulding(&frame, &band(0.13, 0.09), true),
            Stuff::Gilt,
        );
        cornice(
            &mut self.m,
            &g.moved(0.0, high - 0.30 * k, 0.0),
            [-hw, hw],
            0.45 * k,
            0.30 * u,
            2,
            Stuff::Marble,
        );
        let n = 9;
        let lw = 2.0 * hw / f64::from(n);
        let leaf = Head::Pointed(1.5).opening(lw * 0.86, 0.25 * k, 12);
        for i in 0..n {
            let g = g.moved((f64::from(i) + 0.5) * lw - hw, high + 0.15 * k, 0.12 * u);
            g.put(
                &mut self.m,
                pierced(&leaf, &[], -0.22, 0.0, DVec2::ZERO),
                Stuff::Marble,
            );
        }
        self.court_walls(s, &l, tops, z0);
        // plinth and string course round the court
        let e = hx + 1.4 * u;
        for (y, o, h) in [(-1.6, 0.35, 1.25), (5.3 * k, 0.12, 0.28)] {
            let path = [
                v3(-e, y, z0),
                v3(-e, y, z1 + 1.4 * u),
                v3(e, y, z1 + 1.4 * u),
                v3(e, y, z0),
            ];
            self.m
                .once(sweep(&eave(o, h), &path, DVec3::Y, false), Stuff::Limestone);
        }
        // paving, with a step up under the domes
        let (w, d) = (dx / 3.0, dz / 3.0);
        for i in 0..nx * 3 {
            for j in 0..nz * 3 {
                let c = v3(
                    -hx + w * (f64::from(i) + 0.5),
                    0.0,
                    z0 + d * (f64::from(j) + 0.5),
                );
                let under = i < 3 || i >= nx * 3 - 3 || j < 3 || j >= nz * 3 - 3;
                // no two slabs lie quite level
                let y = if under {
                    0.02
                } else {
                    -0.16 - 0.004 * f64::from((i * 7 + j * 13) % 5)
                };
                self.m.block(
                    c + v3(-w * 0.5 + 0.004, -0.5, -d * 0.5 + 0.004),
                    c + v3(w * 0.5 - 0.004, y, d * 0.5 - 0.004),
                    0.012,
                    Stuff::Paving,
                );
            }
        }
        let t = 1.4 * u;
        self.m.block(
            v3(-hx - t, -1.6, z0),
            v3(hx + t, -0.45, z1 + t),
            0.02,
            Stuff::Limestone,
        );
        self.fountain(v3(0.0, -0.18, (z0 + z1) * 0.5), u);
        portal(
            &mut self.m,
            &Face::wall(v3(0.0, 0.0, z0), DVec3::Z),
            [8.4 * u, 15.6 * k],
            4.7 * u,
            6.8 * k,
            1.1 * u,
        );
        portal(
            &mut self.m,
            &Face::wall(v3(0.0, -1.2, z1 + t), DVec3::Z),
            [13.0 * u, 17.5 * k],
            5.4 * u,
            7.6 * k,
            2.1 * u,
        );
    }

    fn walk_dome(&mut self, d: DVec2, r: f64, top: f64, u: f64, k: f64) {
        let ceil = top - 0.35 * k;
        let h = d * 0.5;
        let ring = plan_ring(DVec3::ZERO, r, 32, 0.0);
        with_tint(&mut self.m, paint::ROSES, |m| {
            Face::floor(DVec3::Y * ceil, DVec3::NEG_Z).put(
                m,
                pierced(
                    &rect(-h, h),
                    std::slice::from_ref(&ring),
                    0.0,
                    0.3,
                    DVec2::ZERO,
                ),
                Stuff::Plaster,
            )
        });
        let inner = DomeLine::Round {
            r: r + 0.01,
            rise: r * 0.86,
        };
        self.painted_dome(DVec3::Y * (ceil + 0.3), &inner, [0.0, TAU], 16, paint::DOME);
        // lead plate, eight-sided foot, dome
        Face::floor(DVec3::Y * (top - 0.02), DVec3::NEG_Z).put(
            &mut self.m,
            pierced(&rect(-h, h), &[ring], 0.0, 0.14, DVec2::ZERO),
            Stuff::Lead,
        );
        let ro = r + 0.38 * u;
        let foot: Vec<DVec3> = plan_ring(DVec3::ZERO, ro * 1.04, 8, PI / 8.0)
            .iter()
            .map(|p| v3(p.x, top, -p.y))
            .collect();
        let prof = [
            v2(0.0, 0.0),
            v2(0.0, 0.62 * k),
            v2(0.16, 0.70 * k),
            v2(0.16, 0.84 * k),
            v2(-0.4, 0.86 * k),
        ];
        self.m
            .once(sweep(&prof, &foot, DVec3::Y, true), Stuff::Limestone);
        let at = DVec3::Y * (top + 0.8 * k);
        let line = DomeLine::Round {
            r: ro + 0.06,
            rise: ro * 0.90,
        };
        self.bricks(
            DVec3::Y * (ceil + 0.3),
            &inner,
            &line,
            at.y - ceil - 0.3,
            ro * 0.95,
            [0.0, TAU],
        );
        lead_dome(&mut self.m, at, &line, [0.0, TAU], 32);
        finial(
            &mut self.m,
            at + DVec3::Y * (line.height() - 0.05),
            1.0 * k,
            0.0,
        );
    }

    /// Outer walls of the court with two rows of windows.
    fn court_walls(&mut self, s: &SuleymaniyeSpec, l: &Levels, tops: [f64; 2], z0: f64) {
        let (u, k) = (l.u, l.k);
        let [nx, nz] = s.bays;
        let (dx, dz) = (s.court.x / f64::from(nx), s.court.y / f64::from(nz));
        let hx = s.court.x * 0.5;
        let t = 1.4 * u;
        let leaves = Leaves {
            thick: t,
            outer: STONE,
            inner: PALE,
            frames: [true, true],
        };
        // place, outward direction, width, top, gate, wall runs on at the ends
        let mut runs: Vec<(DVec3, DVec3, f64, f64, bool, [bool; 2])> = Vec::new();
        for i in 0..nx {
            let x = -hx + dx * (f64::from(i) + 0.5);
            runs.push((
                v3(x, 0.0, z0 + s.court.y + t),
                DVec3::Z,
                dx,
                tops[0],
                i == nx / 2,
                [i == 0, i + 1 == nx],
            ));
        }
        for j in 0..nz {
            let z = z0 + dz * (f64::from(j) + 0.5);
            let top = tops[usize::from(j == 0)];
            for q in [1.0, -1.0] {
                runs.push((
                    v3(q * (hx + t), 0.0, z),
                    v3(q, 0.0, 0.0),
                    dz,
                    top,
                    j == 1,
                    [false; 2],
                ));
            }
        }
        for (p, out, w, top, gate, ends) in runs {
            let f = Face::wall(p, out);
            let a = -w * 0.5 - if ends[0] { t } else { 0.0 };
            let b = w * 0.5 + if ends[1] { t } else { 0.0 };
            let holes = if gate {
                vec![Hole {
                    x: 0.0,
                    y: 0.0,
                    w: 2.6 * u,
                    spring: 3.7 * k,
                    head: Head::Pointed(0.35),
                    fill: Fill::Open,
                }]
            } else {
                vec![
                    Hole {
                        x: 0.0,
                        y: 1.2 * k,
                        w: 1.6 * u,
                        spring: 2.7 * k,
                        head: Head::Flat,
                        fill: Fill::Grille,
                    },
                    Hole {
                        x: 0.0,
                        y: 6.4 * k,
                        w: 1.3 * u,
                        spring: 1.2 * k,
                        head: Head::Pointed(1.08),
                        fill: Fill::Clear,
                    },
                ]
            };
            self.w.wall(
                &mut self.m,
                &f,
                &rect(v2(a, -1.6), v2(b, top + 0.5)),
                &holes,
                &leaves,
            );
            if !gate {
                self.lunette(&f.moved(0.0, 4.3 * k, 0.0), 1.9 * u, false);
                self.lunette(&Face::wall(f.point(0.0, 4.3 * k, -t), -out), 1.9 * u, true);
            }
            let path = [f.point(a, top + 0.45, 0.0), f.point(b, top + 0.45, 0.0)];
            self.m.once(
                sweep(&eave(0.36 * u, 0.5 * k), &path, DVec3::Y, false),
                Stuff::Limestone,
            );
        }
    }

    /// Low marble house over the fountain, with carved screens.
    fn fountain(&mut self, c: DVec3, u: f64) {
        let (hx, hz, h) = (3.0 * u, 2.0 * u, 2.7 * u);
        let m = &mut self.m;
        m.block(
            c + v3(-hx - 0.5, 0.0, -hz - 0.5),
            c + v3(hx + 0.5, 0.22, hz + 0.5),
            0.04,
            Stuff::Marble,
        );
        let c = c + DVec3::Y * 0.22;
        for out in SIDES {
            let (w, d, n) = if out.x == 0.0 {
                (hx, hz, 4)
            } else {
                (hz, hx, 3)
            };
            let f = Face::wall(c + out * d, out);
            let p = 2.0 * w / f64::from(n);
            let id = m.shape(lattice(p - 0.34, h - 0.75, 0.24, 0.10, 0.10), Stuff::Marble);
            for i in 0..n {
                let g = f.moved((f64::from(i) - f64::from(n - 1) * 0.5) * p, 0.35, -0.12);
                g.set(m, id);
                let (w, h, head) = (p - 0.72, h - 0.75, Head::Pointed(1.06));
                g.put(
                    m,
                    pierced(
                        &gate_line(p - 0.3, h, w, h - 0.22 - head.rise(w), head),
                        &[],
                        -0.02,
                        0.12,
                        DVec2::ZERO,
                    ),
                    Stuff::Marble,
                );
            }
            for i in 0..=n {
                let q = f.point((f64::from(i) - f64::from(n) * 0.5) * p, 0.0, -0.12);
                m.block(
                    q - v3(0.17, 0.0, 0.17),
                    q + v3(0.17, h - 0.4, 0.17),
                    0.04,
                    Stuff::Marble,
                );
            }
            for (a, b) in [(0.0, 0.35), (h - 0.4, h)] {
                f.put(
                    m,
                    pierced(
                        &rect(v2(-w - 0.05, a), v2(w + 0.05, b)),
                        &[],
                        -0.26,
                        0.03,
                        DVec2::ZERO,
                    ),
                    Stuff::Marble,
                );
            }
        }
        round_cornice(
            m,
            &plan_rect(v2(c.x - hx, c.z - hz), v2(c.x + hx, c.z + hz)),
            c.y + h - 0.05,
            0.42,
            0.45,
            Stuff::Marble,
        );
        m.block(
            c + v3(-hx - 0.3, h + 0.38, -hz - 0.3),
            c + v3(hx + 0.3, h + 0.48, hz + 0.3),
            0.03,
            Stuff::Lead,
        );
        m.block(
            c + v3(-hx + 0.3, 0.0, -hz + 0.3),
            c + v3(hx - 0.3, 0.9, hz - 0.3),
            0.03,
            Stuff::Water,
        );
    }

    fn minarets(&mut self, s: &SuleymaniyeSpec) {
        let u = s.dome / 26.5;
        let x = s.court.x * 0.5 + 2.4 * u;
        let z0 = s.hall.y * 0.5 + 2.2 * u;
        for sx in [1.0, -1.0] {
            minaret(
                &mut self.m,
                v3(sx * x, -1.6, z0 + 2.2 * u),
                s.minarets[0] + 1.6,
                2.15 * u,
                3,
            );
            minaret(
                &mut self.m,
                v3(sx * x, -1.6, z0 + s.court.y - 0.8 * u),
                s.minarets[1] + 1.6,
                1.95 * u,
                2,
            );
        }
    }

    /// Prayer niche with its tiles, pulpit, platform and lamps.
    fn furnish(&mut self, s: &SuleymaniyeSpec) {
        let l = levels(s);
        let (u, k) = (l.u, l.k);
        let z = -s.hall.y * 0.5;
        let f = Face::wall(v3(0.0, 0.0, z), DVec3::Z);
        let w = 5.6 * u;
        prayer_niche(&mut self.m, &f, w, 9.4 * k, 2.5 * u, 3.9 * k, 1.0 * u);
        // tiled wall on both sides: a panel in a border, a round inscription above
        let (a, b, top) = (w * 0.5 + 0.12, 4.75 * u, 12.0 * k);
        let hw = (b - a) * 0.5;
        for sx in [1.0, -1.0] {
            let g = f.moved(sx * (a + b) * 0.5, 0.0, 0.0);
            let panel = rect(v2(-hw, 0.9), v2(hw, top));
            with_tint(&mut self.m, glaze::IZNIK, |m| {
                g.put(
                    m,
                    pierced(&panel, &[], 0.0, 0.05, v2(0.0, 0.9)),
                    Stuff::GlazedTile,
                )
            });
            let line: Vec<DVec2> = panel.into_iter().rev().collect();
            with_tint(&mut self.m, glaze::IZNIK_BORDER, |m| {
                g.moved(0.0, 0.0, 0.05).put(
                    m,
                    moulding(&line, &band(0.30 * u, 0.05), true),
                    Stuff::GlazedTile,
                )
            });
            g.put(
                &mut self.m,
                pierced(
                    &rect(v2(-hw, 0.0), v2(hw, 0.9)),
                    &[],
                    0.0,
                    0.12,
                    DVec2::ZERO,
                ),
                Stuff::Marble,
            );
            self.medallion(&f.moved(sx * 3.72 * u, 13.6 * k, 0.10), 1.0 * u);
        }
        minbar(
            &mut self.m,
            v3(7.7 * u, 0.0, z + 0.7),
            1.25 * u,
            6.9 * u,
            4.9 * k,
        );
        // platform on columns by a front pier
        let c = s.dome * 0.5 - 2.6 * u;
        let p = v3(c, 0.0, c);
        let (hx, hz, hh) = (2.4 * u, 3.0 * u, 3.1 * k);
        let mut post = Copies::new(|m| {
            column(
                m,
                &ColumnSpec {
                    h: hh,
                    r: 0.13 * u,
                    block: 0.2 * u,
                    tint: 4.0,
                },
            )
        });
        for i in 0..3 {
            for j in 0..4 {
                let at = v3(
                    (f64::from(i) - 1.0) * (hx - 0.3),
                    0.0,
                    (f64::from(j) - 1.5) / 1.5 * (hz - 0.3),
                );
                post.put(&mut self.m, p + at, 0.0);
            }
        }
        self.m.block(
            p + v3(-hx, hh, -hz),
            p + v3(hx, hh + 0.28, hz),
            0.04,
            Stuff::Marble,
        );
        for out in SIDES {
            let (w, d) = if out.x == 0.0 { (hx, hz) } else { (hz, hx) };
            let id = self.m.shape(
                lattice(2.0 * w - 0.1, 0.75, 0.24, 0.08, 0.07),
                Stuff::Marble,
            );
            Face::wall(p + out * (d - 0.06) + DVec3::Y * (hh + 0.28), out).set(&mut self.m, id);
        }
        // rings of oil lamps on long chains
        let y = 4.0 * k;
        let mut one = Copies::new(lamp);
        let mid = (s.dome * 0.5 + 1.0 * u + s.hall.x * 0.5) * 0.5;
        let mut rings = vec![
            (DVec3::Y * y, 7.6 * u, s.height - 4.2 * k),
            (DVec3::Y * (y + 0.5), 4.6 * u, s.height - 1.6 * k),
            (v3(0.0, y, 20.5 * u), 2.6 * u, l.arch),
            (v3(0.0, y, -20.5 * u), 2.6 * u, l.arch),
        ];
        for sx in [1.0, -1.0] {
            rings.extend([0, 2, 4].map(|i| (v3(sx * mid, y, aisle_bays(s)[i].0), 2.4 * u, l.low)));
        }
        for (c, r, from) in rings {
            lamp_ring(&mut self.m, &mut one, c, r, from);
        }
    }
}

/// Middle and width of the five domed bays beside the hall.
fn aisle_bays(s: &SuleymaniyeSpec) -> [(f64, f64); 5] {
    let q = s.hall.y / 57.5;
    [
        (-22.25, 13.0),
        (-10.875, 9.75),
        (0.0, 12.0),
        (10.875, 9.75),
        (22.25, 13.0),
    ]
    .map(|(z, w)| (z * q, w * q))
}

/// Radius of the dome over a bay of the width `w` beside the hall.
fn aisle_dome(s: &SuleymaniyeSpec, w: f64) -> f64 {
    let u = s.dome / 26.5;
    w.min(s.hall.x * 0.5 - s.dome * 0.5 - 1.0 * u) * 0.44 - 0.75 * u
}

/// Turns a mesh so that it looks towards a point.
pub(crate) fn facing(mut g: PieceMesh, to: DVec3) -> PieceMesh {
    let away: f64 = g
        .vertices
        .iter()
        .map(|v| (to - DVec3::from(v.pos.map(f64::from))).dot(DVec3::from(v.normal.map(f64::from))))
        .sum();
    if away < 0.0 {
        g.vertices
            .iter_mut()
            .for_each(|v| v.normal = v.normal.map(|x| -x));
        g.indices
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .for_each(|t| t.swap(1, 2));
    }
    g
}

/// Moulded ring on the inside of a round wall of the radius `r`, its foot at height 0.
pub(crate) fn inner_moulding(r: f64, out: f64, h: f64, a: [f64; 2]) -> PieceMesh {
    let p: Vec<DVec2> = eave(out, h).iter().map(|q| v2(r - q.x, q.y)).collect();
    let n = ((a[1] - a[0]) / TAU * 96.0).ceil() as usize;
    let total: f64 = p.windows(2).map(|w| w[0].distance(w[1])).sum();
    let k = p.len() - 1;
    let at = |x: f64, v: f64| {
        let i = ((v * k as f64).floor() as usize).min(k - 1);
        let q = p[i].lerp(p[i + 1], v * k as f64 - i as f64);
        around(a[0] + (a[1] - a[0]) * x) * q.x + DVec3::Y * q.y
    };
    sheet(
        &at,
        n,
        k,
        &|x, v| (v2((a[1] - a[0]) * x * r, (v - 0.5) * total), total * 0.5),
        true,
    )
}

/// Ring of oil lamps hung from the height `from`.
pub(crate) fn lamp_ring(m: &mut BuildingModel, one: &mut Copies, c: DVec3, r: f64, from: f64) {
    for d in [0.0, 0.34] {
        let p: Vec<DVec3> = (0..=48)
            .map(|i| c + around(TAU * f64::from(i) / 48.0) * r + DVec3::Y * d)
            .collect();
        m.once(tube(&p, 0.028, 6), Stuff::Bronze);
    }
    let count = (TAU * r / 0.46).round() as u32;
    for i in 0..count {
        let a = TAU * f64::from(i) / f64::from(count);
        one.put(
            m,
            c + around(a) * r + DVec3::Y * if i % 2 == 0 { 0.19 } else { -0.15 },
            a,
        );
    }
    for i in 0..8 {
        let p = c + around(TAU * f64::from(i) / 8.0) * r + DVec3::Y * 0.34;
        m.once(tube(&[p, p.with_y(from)], 0.012, 4), Stuff::WroughtIron);
    }
}

/// Narrow walk on a painted muqarnas cornice with a railing, `w` wide on a face.
fn walk(m: &mut BuildingModel, f: &Face, w: f64, l: &Levels) {
    let (h, out, e) = (0.95 * l.k, 0.62 * l.u, w * 0.5);
    with_tint(m, paint::CELL, |m| {
        cornice(
            m,
            &f.moved(0.0, -h, 0.0),
            [-e, e],
            h,
            out,
            3,
            Stuff::Plaster,
        )
    });
    let slab = pierced(
        &rect(v2(-e, 0.0), v2(e, 0.14)),
        &[],
        -0.05,
        out + 0.10,
        DVec2::ZERO,
    );
    f.put(m, slab, Stuff::Marble);
    let n = (w / 1.6).round().max(1.0);
    let p = w / n;
    let id = m.shape(
        lattice(p - 0.02, 0.80 * l.k, 0.20, 0.035, 0.04),
        Stuff::WroughtIron,
    );
    for i in 0..n as i32 {
        f.moved((f64::from(i) + 0.5) * p - e, 0.14, out).set(m, id);
    }
}

/// One bay of the arcades of a court at the origin, looking along +Z.
#[allow(clippy::too_many_arguments)]
fn arcade_bay(
    m: &mut BuildingModel,
    w: f64,
    col: f64,
    top: f64,
    wide: f64,
    head: Head,
    u: f64,
    k: f64,
) {
    let clear = w - 1.05 * u;
    let g = Face::wall(DVec3::Z * wide * 0.5, DVec3::Z);
    let mut o = vec![v2(-w * 0.5, col)];
    o.extend(head.line(clear, col, 28).iter().rev());
    o.extend([v2(w * 0.5, col), v2(w * 0.5, top), v2(-w * 0.5, top)]);
    g.put(m, pierced(&o, &[], -wide, 0.0, DVec2::ZERO), Stuff::Marble);
    for f in [g, Face::wall(DVec3::Z * wide * -0.5, DVec3::NEG_Z)] {
        voussoirs(
            m,
            &f,
            clear,
            col,
            head,
            0.48 * u,
            [-0.25, 0.045],
            23,
            PALE_ROW,
        );
    }
    // half discs of pink stone where the arches meet
    for sx in [-1.0, 1.0] {
        let c = v2(sx * w * 0.5, col + head.rise(clear) * 0.80);
        let disc: Vec<DVec2> = (0..=16)
            .map(|i| {
                let t = PI * f64::from(i) / 16.0;
                c + v2(-sx * t.sin(), t.cos()) * 0.34 * u
            })
            .collect();
        with_tint(m, 3.0, |m| {
            g.put(
                m,
                pierced(&disc, &[], 0.0, 0.03, DVec2::ZERO),
                Stuff::Marble,
            )
        });
    }
    cornice(
        m,
        &g.moved(0.0, top - 0.55 * k, 0.0),
        [-w * 0.5, w * 0.5],
        0.55 * k,
        0.34 * u,
        2,
        Stuff::Marble,
    );
    m.once(
        tube(
            &[v3(-w * 0.5, col + 0.12, 0.0), v3(w * 0.5, col + 0.12, 0.0)],
            0.035,
            6,
        ),
        Stuff::WroughtIron,
    );
}

/// Outline of a slab `w` by `h` with an arch cut in from below.
pub(crate) fn gate_line(w: f64, h: f64, span: f64, spring: f64, head: Head) -> Vec<DVec2> {
    let mut p = vec![v2(-w * 0.5, 0.0), v2(-span * 0.5, 0.0)];
    p.extend(head.line(span, spring, 40).iter().rev());
    p.extend([
        v2(span * 0.5, 0.0),
        v2(w * 0.5, 0.0),
        v2(w * 0.5, h),
        v2(-w * 0.5, h),
    ]);
    p
}

/// Line of a frame `e` metres within a gate, from the left foot over the top to the right one.
pub(crate) fn frame_line(w: f64, h: f64, e: f64) -> Vec<DVec2> {
    vec![
        v2(-w * 0.5 + e, 0.0),
        v2(-w * 0.5 + e, h - e),
        v2(w * 0.5 - e, h - e),
        v2(w * 0.5 - e, 0.0),
    ]
}

/// Tall marble frame with a muqarnas half vault over the door.
fn portal(m: &mut BuildingModel, f: &Face, size: [f64; 2], span: f64, spring: f64, deep: f64) {
    let head = Head::Pointed(1.28);
    let [w, h] = size;
    let front = f.moved(0.0, 0.0, deep);
    front.put(
        m,
        pierced(
            &gate_line(w, h, span, spring, head),
            &[],
            -deep,
            0.0,
            v2(0.0, spring),
        ),
        Stuff::Marble,
    );
    half_vault(
        m,
        &front.moved(0.0, spring, -0.02),
        &HalfVault {
            span,
            deep: deep * 0.98,
            head,
            tiers: 9,
            cells: 19,
            tint: 0.0,
            stuff: Stuff::Marble,
        },
    );
    // frames one inside the other: a roll, a vine and a hollow
    let wide = (w - span) * 0.5;
    let e = 0.34 + wide * 0.40;
    let roll = [
        (-0.10, 0.0),
        (-0.10, 0.16),
        (0.10, 0.22),
        (0.18, 0.10),
        (0.26, 0.10),
        (0.30, 0.0),
    ]
    .map(|(x, z)| v2(x, z));
    let hollow = [
        (0.0, 0.0),
        (0.02, 0.12),
        (0.12, 0.16),
        (0.20, 0.05),
        (0.26, 0.0),
    ]
    .map(|(x, z)| v2(x, z));
    front.put(
        m,
        moulding(&frame_line(w, h, 0.0), &roll, false),
        Stuff::Marble,
    );
    with_tint(m, 6.0, |m| {
        front.put(
            m,
            moulding(&frame_line(w, h, 0.34), &band(wide * 0.36, 0.06), false),
            Stuff::Marble,
        )
    });
    front.put(
        m,
        moulding(&frame_line(w, h, e), &hollow, false),
        Stuff::Marble,
    );
    let x = w * 0.5 - e - 0.3;
    with_tint(m, glaze::KUFIC, |m| {
        front.moved(0.0, h - e - 0.45, 0.0).put(
            m,
            moulding(&[v2(-x, 0.0), v2(x, 0.0)], &band(0.84, 0.08), false),
            Stuff::GlazedTile,
        )
    });
    // a rope of marble round the arch
    let mut line = vec![v2(span * 0.5 + 0.10, 0.0)];
    line.extend(head.line(span + 0.2, spring, 40));
    line.push(v2(-span * 0.5 - 0.10, 0.0));
    let line: Vec<DVec3> = line.iter().map(|p| front.point(p.x, p.y, 0.03)).collect();
    m.once(rope(&line, 0.10, 0.5), Stuff::Marble);
    // crest of leaves on a shelf
    front.put(
        m,
        shifted(
            pierced(
                &rect(v2(-w * 0.5 - 0.15, 0.0), v2(w * 0.5 + 0.15, 0.14)),
                &[],
                -deep,
                0.2,
                DVec2::ZERO,
            ),
            DVec3::Y * h,
        ),
        Stuff::Marble,
    );
    let n = (w / 0.62).round() as i32;
    let q = w / f64::from(n);
    let half = [
        (0.46, 0.0),
        (0.46, 0.28),
        (0.36, 0.42),
        (0.44, 0.60),
        (0.30, 0.80),
        (0.12, 0.92),
        (0.0, 1.12),
    ]
    .map(|(x, y)| v2(x, y) * q);
    let mut o = half.to_vec();
    o.extend(half[..6].iter().rev().map(|p| v2(-p.x, p.y)));
    let id = m.shape(pierced(&o, &[], -0.10, 0.10, DVec2::ZERO), Stuff::Marble);
    for i in 0..n {
        front
            .moved(
                w * ((f64::from(i) + 0.5) / f64::from(n) - 0.5),
                h + 0.13,
                -0.05,
            )
            .set(m, id);
    }
    // slender green columns in the corners of the niche
    let p = [
        (0.17, 0.0),
        (0.17, 0.25),
        (0.10, 0.34),
        (0.10, spring - 0.5),
        (0.17, spring - 0.3),
        (0.17, spring),
    ]
    .map(|(x, y)| v2(x, y));
    let id = turned_shape(m, &p, 16, Stuff::Granite);
    for sx in [-1.0, 1.0] {
        with_tint(m, 3.0, |m| {
            m.stand(id, front.point(sx * (span * 0.5 - 0.12), 0.0, -0.18), 0.0)
        });
    }
}

/// Prayer niche in a marble frame, with gilt muqarnas and two great candles.
pub(crate) fn prayer_niche(
    m: &mut BuildingModel,
    f: &Face,
    w: f64,
    h: f64,
    span: f64,
    sp: f64,
    deep: f64,
) {
    let head = Head::Pointed(1.45);
    let front = f.moved(0.0, 0.0, deep + 0.12);
    front.put(
        m,
        pierced(
            &gate_line(w, h, span, sp, head),
            &[],
            -deep - 0.12,
            0.0,
            v2(0.0, sp),
        ),
        Stuff::Marble,
    );
    // the hollow: half a drum below, muqarnas above
    let at = |x: f64, v: f64| {
        let a = PI * x;
        front.point(-span * 0.5 * a.cos(), sp * v, -deep * a.sin())
    };
    let g = sheet(
        &at,
        24,
        6,
        &|x, v| (v2((x - 0.5) * span * 1.6, v * sp), 0.0),
        false,
    );
    m.once(facing(g, front.point(0.0, sp * 0.5, 0.0)), Stuff::Marble);
    half_vault(
        m,
        &front.moved(0.0, sp, -0.01),
        &HalfVault {
            span,
            deep,
            head,
            tiers: 9,
            cells: 15,
            tint: paint::CELL,
            stuff: Stuff::Plaster,
        },
    );
    let roll = [
        (-0.06, 0.0),
        (-0.06, 0.12),
        (0.08, 0.16),
        (0.14, 0.07),
        (0.22, 0.05),
        (0.26, 0.0),
    ]
    .map(|(x, z)| v2(x, z));
    front.put(
        m,
        moulding(&frame_line(w, h, 0.0), &roll, false),
        Stuff::Marble,
    );
    with_tint(m, 6.0, |m| {
        front.put(
            m,
            moulding(
                &frame_line(w, h, 0.30),
                &band((w - span) * 0.16, 0.05),
                false,
            ),
            Stuff::Marble,
        )
    });
    let e = 0.42 + (w - span) * 0.16;
    let gilt = [(0.0, 0.0), (0.01, 0.07), (0.07, 0.09), (0.12, 0.0)].map(|(x, z)| v2(x, z));
    front.put(m, moulding(&frame_line(w, h, e), &gilt, false), Stuff::Gilt);
    let x = w * 0.5 - e - 0.2;
    with_tint(m, glaze::KUFIC, |m| {
        front.moved(0.0, h - e - 0.25, 0.0).put(
            m,
            moulding(&[v2(-x, 0.0), v2(x, 0.0)], &band(0.62, 0.05), false),
            Stuff::GlazedTile,
        )
    });
    let line: Vec<DVec3> = head
        .line(span + 0.12, sp, 32)
        .iter()
        .map(|p| front.point(p.x, p.y, 0.02))
        .collect();
    m.once(rope(&line, 0.055, 0.3), Stuff::Gilt);
    let stand = [
        (0.42, 0.0),
        (0.42, 0.08),
        (0.20, 0.35),
        (0.12, 0.7),
        (0.26, 0.95),
        (0.26, 1.05),
        (0.0, 1.06),
    ]
    .map(|(x, y)| v2(x, y));
    let stand = turned_shape(m, &stand, 28, Stuff::Bronze);
    let wax = turned_shape(
        m,
        &[v2(0.15, 1.05), v2(0.14, 3.4), v2(0.0, 3.45)],
        20,
        Stuff::Plaster,
    );
    for sx in [-1.0, 1.0] {
        let c = f.point(sx * (w * 0.5 - 0.3), 0.0, deep + 1.1);
        m.stand(stand, c, 0.0);
        m.stand(wax, c, 0.0);
    }
}

/// Pulpit: a straight stair between carved sides, a gate below and a pointed roof on top. It runs
/// from the prayer wall at `foot` towards +Z.
fn minbar(m: &mut BuildingModel, foot: DVec3, w: f64, len: f64, high: f64) {
    let flat = 1.3;
    let n = (high / 0.26).round();
    for i in 0..n as i32 {
        let t = f64::from(i) / n;
        let z = foot.z + len - (len - flat) * t;
        let y = foot.y + high * (t + 1.0 / n);
        m.block(
            v3(
                foot.x - w * 0.5,
                foot.y,
                if i as f64 + 1.0 < n {
                    z - (len - flat) / n
                } else {
                    foot.z
                },
            ),
            v3(foot.x + w * 0.5, y, z),
            0.012,
            Stuff::Marble,
        );
    }
    let slope = (high - 0.25) / (len - flat);
    let arch = Head::Pointed(1.1);
    let holes: Vec<Vec<DVec2>> = (0..3)
        .map(|i| {
            moved(
                &arch.opening(0.72, 0.9, 14),
                v2(0.75 + 1.05 * f64::from(i) * len / 6.9, 0.35),
            )
        })
        .collect();
    let side = [
        v2(0.0, 0.0),
        v2(len, 0.0),
        v2(len, 0.25),
        v2(flat, high),
        v2(0.0, high),
    ];
    let c = v2(len * 0.36, high * 0.50);
    let ring: Vec<DVec2> = (0..40)
        .map(|i| c + DVec2::from_angle(TAU * f64::from(i) / 40.0) * high * 0.17)
        .collect();
    let rim = [(-0.05, 0.0), (-0.03, 0.05), (0.05, 0.05), (0.07, 0.0)].map(|(x, z)| v2(x, z));
    let parts = 6;
    let d = (len - flat) / f64::from(parts);
    let mut rail = lattice(d, 0.85, 0.22, 0.07, 0.07);
    rail.vertices
        .iter_mut()
        .for_each(|v| v.pos[1] -= v.pos[0] * slope as f32);
    for sx in [-1.0, 1.0] {
        // drawn from the side: along runs down the stair, out is -X
        let f = Face {
            at: v3(foot.x + sx * (w * 0.5 + 0.06), foot.y, foot.z),
            along: DVec3::Z,
            up: DVec3::Y,
        };
        f.put(
            m,
            pierced(&side, &holes, -0.06, 0.06, DVec2::ZERO),
            Stuff::Marble,
        );
        let front = moulding(&ring, &rim, true);
        f.moved(0.0, 0.0, 0.06).put(m, front.clone(), Stuff::Gilt);
        f.moved(0.0, 0.0, -0.06).put(m, behind(front), Stuff::Gilt);
        for i in 0..parts {
            let x = flat + d * (f64::from(i) + 0.5);
            f.moved(x, high - slope * (x - flat), 0.0)
                .put(m, rail.clone(), Stuff::Marble);
        }
    }
    let g = Face::wall(foot + DVec3::Z * (len + 0.25), DVec3::Z);
    g.put(
        m,
        pierced(
            &gate_line(w * 1.24, 3.5, w * 0.78, 2.0, arch),
            &[],
            -0.3,
            0.0,
            DVec2::ZERO,
        ),
        Stuff::Marble,
    );
    cornice(
        m,
        &g.moved(0.0, 3.1, 0.0),
        [-w * 0.62, w * 0.62],
        0.4,
        0.2,
        2,
        Stuff::Marble,
    );
    // canopy: four posts, arches, and a cone in tile
    let top = foot + v3(0.0, high, 0.62);
    let post = [
        (0.09, 0.0),
        (0.06, 0.15),
        (0.055, 2.0),
        (0.10, 2.2),
        (0.0, 2.21),
    ]
    .map(|(x, y)| v2(x, y));
    let post = turned_shape(m, &post, 12, Stuff::Marble);
    for (x, z) in CORNERS {
        m.stand(post, top + v3(x * w * 0.5, 0.0, z * 0.6), 0.0);
    }
    for out in SIDES {
        let (hw, d) = if out.x == 0.0 {
            (w * 0.5, 0.6)
        } else {
            (0.6, w * 0.5)
        };
        let f = Face::wall(top + out * (d + 0.06) + DVec3::Y * 2.2, out);
        let mut p = vec![v2(-hw - 0.06, 0.0)];
        p.extend(Head::Pointed(0.8).line(hw * 1.7, 0.0, 14).iter().rev());
        p.extend([
            v2(hw + 0.06, 0.0),
            v2(hw + 0.06, 0.85),
            v2(-hw - 0.06, 0.85),
        ]);
        f.put(m, pierced(&p, &[], -0.12, 0.0, DVec2::ZERO), Stuff::Marble);
    }
    let k = (w * 0.5 + 0.1) / (PI / 8.0).cos();
    let cone = [v2(k * 0.94, 0.0), v2(k * 0.90, 0.9), v2(0.04, 3.4)];
    with_tint(m, glaze::STARS, |m| {
        let id = turned_shape(m, &cone, 8, Stuff::GlazedTile);
        m.stand(id, top + DVec3::Y * 3.05, PI / 8.0);
    });
    finial(m, top + DVec3::Y * 6.4, 0.9, FRAC_PI_2);
}

/// Pencil minaret `h` high to the tip of its finial, shaft radius `r` at the foot, with balconies
/// on muqarnas.
pub fn minaret(m: &mut BuildingModel, at: DVec3, h: f64, r: f64, balconies: u32) {
    let n = 16u32;
    let k = h / 76.0;
    // square foot, then a turn that leads over to the round shaft
    let (foot, turn) = (11.5 * k, 17.0 * k);
    let q = r * 1.32;
    m.block(
        at + v3(-q, 0.0, -q),
        at + v3(q, foot, q),
        0.06,
        Stuff::Limestone,
    );
    let sq = plan_rect(v2(at.x - q, at.z - q), v2(at.x + q, at.z + q));
    for (y, o, t) in [(0.0, 0.3, 0.8), (foot - 0.35, 0.22, 0.45)] {
        round_cornice(m, &sq, at.y + y, o, t, Stuff::Limestone);
    }
    let mut p = vec![v2(q * 0.55, 0.0)];
    p.extend(Head::OTTOMAN.line(q * 1.1, foot * 0.45, 20));
    p.push(v2(-q * 0.55, 0.0));
    for out in SIDES {
        Face::wall(at, out).moved(0.0, 2.2 * k, q).put(
            m,
            moulding(&p, &band(0.20, 0.08), false),
            Stuff::Limestone,
        );
    }
    let corner = |u: f64, v: f64| {
        let a = TAU * u;
        let d = q / a.sin().abs().max(a.cos().abs()) * (1.0 - v) + r * v;
        // facets, as long triangles that cross over
        let fold = ((u * 16.0 + 0.5).rem_euclid(1.0) - 0.5).abs() * 2.0;
        around(a) * d * (1.0 - 0.05 * fold * (PI * v).sin()) + DVec3::Y * (foot + (turn - foot) * v)
    };
    let g = sheet(
        &corner,
        96,
        10,
        &|u, v| (v2(u * TAU * r, v * (turn - foot)), 0.0),
        false,
    );
    let id = m.shape(g, Stuff::Limestone);
    m.stand(id, at, 0.0);
    // shaft: flat sides with a thin roll on every corner, thinner over every balcony
    let cone = h * 0.80;
    let shaft = |m: &mut BuildingModel, y0: f64, y1: f64, r: f64| {
        let mesh = |fine: usize| {
            let at = |u: f64, v: f64| {
                let t = ((u * f64::from(n)).rem_euclid(1.0) - 0.5).abs() * 2.0;
                let d = r * (1.0 + 0.05 * (1.0 - (1.0 - t) / 0.2).max(0.0));
                around(TAU * u) * d + DVec3::Y * (y0 + (y1 - y0) * v)
            };
            sheet(
                &at,
                n as usize * fine,
                1,
                &|u, v| (v2(u * TAU * r, y0 + (y1 - y0) * v), 0.0),
                false,
            )
        };
        let lods = [(10, 300.0), (2, 0.0)].map(|(f, min_px)| PieceLod {
            mesh: mesh(f),
            min_px,
        });
        let id = m.shape_lods(lods.into(), Stuff::Limestone);
        m.stand(id, at, 0.0);
        round_cornice(
            m,
            &plan_ring(at, r * 1.01, 32, 0.0),
            at.y + y0,
            0.12,
            0.35,
            Stuff::Limestone,
        );
    };
    let (mut y, mut rr) = (turn, r);
    for i in 0..balconies {
        // the first balcony sits high, the others closer together
        let b = turn + (cone - turn) * (0.40 + 0.42 * f64::from(i) / f64::from(balconies));
        let wide = rr + 1.15 * k.max(0.7);
        let ch = 2.7 * k;
        shaft(m, y, b, rr);
        corbel(
            m,
            at + DVec3::Y * (b - ch),
            &Corbel {
                r0: rr * 1.02,
                r1: wide,
                h: ch,
                tiers: 4,
                n: 24,
            },
            Stuff::Limestone,
        );
        let ring = plan_ring(at, wide * 0.985, 24, 0.0);
        round_cornice(m, &ring, at.y + b, 0.14, 0.28, Stuff::Limestone);
        Face::floor(at + DVec3::Y * b, DVec3::NEG_Z).put(
            m,
            pierced(
                &plan_ring(DVec3::ZERO, wide, 24, 0.0),
                &[],
                0.0,
                0.26,
                DVec2::ZERO,
            ),
            Stuff::Limestone,
        );
        // carved rail in twelve panels
        let sides = 12u32;
        let step = TAU / f64::from(sides);
        let id = m.shape(
            lattice(
                2.0 * wide * (step * 0.5).tan() * 0.95,
                1.12,
                0.27,
                0.10,
                0.09,
            ),
            Stuff::Marble,
        );
        for j in 0..sides {
            let o = around(step * f64::from(j));
            Face::wall(at + o * (wide - 0.10) + DVec3::Y * (b + 0.26), o).set(m, id);
        }
        let f = Face::wall(at + DVec3::Y * (b + 0.27), DVec3::NEG_Z).moved(0.0, 0.0, rr * 0.93);
        f.put(
            m,
            pierced(
                &Head::OTTOMAN.opening(0.75, 1.5, 12),
                &[],
                -0.1,
                0.06,
                DVec2::ZERO,
            ),
            Stuff::Dark,
        );
        y = b;
        rr *= 0.885;
    }
    shaft(m, y, cone, rr);
    round_cornice(
        m,
        &plan_ring(at, rr * 1.02, 32, 0.0),
        at.y + cone - 0.05,
        0.34,
        0.5,
        Stuff::Limestone,
    );
    // cone of lead with rolls
    let (c0, c1) = (cone + 0.42, h - 3.4 * k);
    let r0 = rr + 0.36;
    let prof = [
        v2(r0, c0),
        v2(r0 * 0.985, c0 + 0.25),
        v2(r0 * 0.52, c0 + (c1 - c0) * 0.48),
        v2(0.07, c1),
    ];
    let id = turned_shape(m, &prof, 32, Stuff::Lead);
    m.stand(id, at, 0.0);
    let path: Vec<DVec3> = prof.iter().map(|p| v3(0.0, p.y, p.x)).collect();
    let id = m.shape(tube(&path, 0.028, 5), Stuff::Lead);
    for i in 0..n {
        m.stand(id, at, TAU * f64::from(i) / f64::from(n));
    }
    finial(m, at + DVec3::Y * (c1 - 0.1), 3.4 * k, 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suleymaniye_has_its_measures() {
        let m = suleymaniye(&SuleymaniyeSpec::default()).unwrap();
        println!(
            "suleymaniye: {} pieces, {} shapes, {} triangles",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0)
        );
        assert!(m.pieces.len() < 40_000);
        let (lo, hi) = m.bounds().unwrap();
        // the tips of the tall minarets, 76 m
        assert!((hi.y - 76.0).abs() < 76.0 * 0.02, "{hi}");
        assert!(lo.y > -2.0, "{lo}");
        let top = m
            .boxes()
            .iter()
            .filter(|b| b.stuff == Stuff::Plaster)
            .map(|b| b.center.y + b.half.y)
            .fold(0.0, f64::max);
        assert!((top - 53.0).abs() < 53.0 * 0.02, "{top}");
    }

    #[test]
    fn suleymaniye_can_change_size() {
        for k in [0.6, 1.4] {
            let d = SuleymaniyeSpec::default();
            let s = SuleymaniyeSpec {
                dome: d.dome * k,
                height: d.height * k,
                hall: d.hall * k,
                court: d.court * k,
                bays: d.bays,
                minarets: d.minarets.map(|h| h * k),
            };
            let m = suleymaniye(&s).unwrap();
            assert!(m.pieces.len() < 60_000, "{}", m.pieces.len());
            assert_eq!(m, suleymaniye(&s).unwrap());
        }
        assert!(
            suleymaniye(&SuleymaniyeSpec {
                height: 5.0,
                ..Default::default()
            })
            .is_err()
        );
    }
}
