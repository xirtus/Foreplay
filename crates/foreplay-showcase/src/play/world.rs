//! `IslandWorld`: the island's [`Layout`] seen through
//! `foreplay_gameplay::WorldQuery` — terrain, every solid the player or a
//! car can hit, the walkable decks, the glass tunnel's dry interior, and the
//! water (river with flow, lake, pool, sea with swell and a breaking surf set).
//!
//! Static colliders (houses, church, town wall, harbour buildings, bridges,
//! boardwalk and piers, lookout tower, spire, sea stacks, tunnel shell) are
//! built once per layout and shared, so
//! `IslandWorld::new` stays cheap enough to call every frame. Trees, boulders
//! and posts come from the scene's instanced sets through
//! [`IslandWorld::register_props`] before the renderer takes those sets.
//!
//! The sea is the rendered one: `ocean::SeaSurface` mirrors the sea vertex
//! shader on the CPU (the same GPU IFFT spectrum summed as cosines, the same
//! reef / harbour masks and shoaling rollers), and the breaking surf set on
//! the SW beach ([`surf_wave_params`]) is drawn by the shader from the same
//! `SurfSet` tables, so boards, swimmers and boats ride the crests on screen.

use crate::layout::{Layout, EXT_X, EXT_Z, LAKE_LEVEL, POOL_LEVEL};
use crate::mesh::{mat, InstancedSet};
use crate::noise::{lerp, smoothstep};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_gameplay::waves::WaveSample;
use foreplay_gameplay::{ContactPatch, FieldState, Material, MaterialMix, Surface, SurfSet, SurfWaveParams, SurfaceResponse, WaterSample, WorldQuery};
use std::f32::consts::TAU;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

// ---------------------------------------------------------------------------
// shapes
// ---------------------------------------------------------------------------

fn v2(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

/// Closest point on segment ab to p, and its parameter.
fn seg_closest(p: Vec2, a: Vec2, b: Vec2) -> (Vec2, f32) {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
    (a + ab * t, t)
}

#[derive(Clone, Debug)]
enum Shape {
    Circle { c: Vec2, r: f32 },
    Capsule { a: Vec2, b: Vec2, r: f32 },
    /// Convex polygon (either winding).
    Poly { pts: Vec<Vec2> },
}

impl Shape {
    fn bounds(&self) -> (Vec2, Vec2) {
        match self {
            Shape::Circle { c, r } => (*c - Vec2::splat(*r), *c + Vec2::splat(*r)),
            Shape::Capsule { a, b, r } => (a.min(*b) - Vec2::splat(*r), a.max(*b) + Vec2::splat(*r)),
            Shape::Poly { pts } => pts.iter().fold((Vec2::splat(f32::MAX), Vec2::splat(f32::MIN)), |(lo, hi), p| (lo.min(*p), hi.max(*p))),
        }
    }

    /// Signed distance (negative inside) and the outward direction at `p`.
    fn sdf(&self, p: Vec2) -> (f32, Vec2) {
        match self {
            Shape::Circle { c, r } => {
                let d = p - *c;
                let l = d.length();
                (l - r, if l > 1e-5 { d / l } else { Vec2::X })
            }
            Shape::Capsule { a, b, r } => {
                let (q, _) = seg_closest(p, *a, *b);
                let d = p - q;
                let l = d.length();
                let n = if l > 1e-5 {
                    d / l
                } else {
                    let t = (*b - *a).normalize_or(Vec2::X);
                    Vec2::new(-t.y, t.x)
                };
                (l - r, n)
            }
            Shape::Poly { pts } => {
                let n = pts.len();
                let mut sign = 0.0f32;
                let mut inside = true;
                let mut best = (f32::MAX, Vec2::X, Vec2::ZERO);
                for i in 0..n {
                    let (a, b) = (pts[i], pts[(i + 1) % n]);
                    let c = (b - a).perp_dot(p - a);
                    if c.abs() > 1e-6 {
                        if sign == 0.0 {
                            sign = c.signum();
                        } else if c.signum() != sign {
                            inside = false;
                        }
                    }
                    let (q, _) = seg_closest(p, a, b);
                    let d = p.distance(q);
                    if d < best.0 {
                        best = (d, (b - a).normalize_or(Vec2::X), q);
                    }
                }
                if inside {
                    // outward normal of the nearest edge
                    let t = best.1;
                    let mut nrm = Vec2::new(t.y, -t.x);
                    let cen = pts.iter().copied().sum::<Vec2>() / n as f32;
                    if nrm.dot(best.2 - cen) < 0.0 {
                        nrm = -nrm;
                    }
                    (-best.0, nrm)
                } else {
                    (best.0, (p - best.2).normalize_or(Vec2::X))
                }
            }
        }
    }
}

/// A blocking volume: a prism between `bottom` and `top`.
#[derive(Clone, Debug)]
struct Solid {
    shape: Shape,
    bottom: f32,
    top: f32,
    /// Its top is a floor (roofs, wall walk, rocks).
    walkable: bool,
}

/// A walkable non-blocking strip (deck, ramp, landing): floor rises
/// linearly from `y0` at `a` to `y1` at `b`.
#[derive(Clone, Debug)]
struct Deck {
    a: Vec2,
    b: Vec2,
    hw: f32,
    y0: f32,
    y1: f32,
    surface: Surface,
}

impl Deck {
    fn floor(&self, p: Vec2) -> Option<f32> {
        let ab = self.b - self.a;
        let len = ab.length().max(1e-4);
        let t = ab / len;
        let s = (p - self.a).dot(t);
        let l = (p - self.a).perp_dot(t).abs();
        if s < 0.0 || s > len || l > self.hw {
            return None;
        }
        Some(lerp(self.y0, self.y1, s / len))
    }
    fn bounds(&self) -> (Vec2, Vec2) {
        (self.a.min(self.b) - Vec2::splat(self.hw), self.a.max(self.b) + Vec2::splat(self.hw))
    }
}

/// A dry enclosed room (glass tunnel, hub, domes, entrance ramp).
#[derive(Clone, Debug)]
enum Room {
    /// Round tube: axis segment ab at `axis_y`, inner radius `r`, flat floor.
    Tube { a: Vec2, b: Vec2, axis_y: f32, r: f32, floor: f32 },
    /// Vertical cylinder room (hub, domes).
    Drum { c: Vec2, r: f32, floor: f32, ceil: f32 },
    /// Straight ramp corridor, floor from `y0` at a to `y1` at b.
    Ramp { a: Vec2, b: Vec2, hw: f32, y0: f32, y1: f32, head: f32 },
}

impl Room {
    /// Floor under `p` and lateral clearance for a body centred at `p`
    /// (positive inside), with the inward direction; None when `p` is not
    /// in this room's vertical range or is far outside it.
    fn probe(&self, p: Vec3) -> Option<(f32, f32, Vec2)> {
        let q = v2(p);
        match self {
            Room::Tube { a, b, axis_y, r, floor } => {
                let (c, _) = seg_closest(q, *a, *b);
                if p.y < floor - 0.7 || p.y > axis_y + r {
                    return None;
                }
                let ymid = (p.y + 0.9).min(axis_y + r * 0.8);
                let w = (r * r - (ymid - axis_y).powi(2)).max(0.0).sqrt();
                let d = q - c;
                let l = d.length();
                Some((*floor, w - l, if l > 1e-5 { -d / l } else { Vec2::ZERO }))
            }
            Room::Drum { c, r, floor, ceil } => {
                if p.y < floor - 0.7 || p.y > *ceil {
                    return None;
                }
                let d = q - *c;
                let l = d.length();
                Some((*floor, r - l, if l > 1e-5 { -d / l } else { Vec2::ZERO }))
            }
            Room::Ramp { a, b, hw, y0, y1, head } => {
                let ab = *b - *a;
                let len = ab.length().max(1e-4);
                let t = ab / len;
                let s = (q - *a).dot(t);
                if s < 0.0 || s > len {
                    return None;
                }
                let f = lerp(*y0, *y1, s / len);
                if p.y < f - 0.7 || p.y > f + head {
                    return None;
                }
                let l = (q - *a).perp_dot(t);
                let n = Vec2::new(-t.y, t.x); // perp_dot sign: l > 0 on this side
                Some((f, hw - l.abs(), -n * l.signum()))
            }
        }
    }
    fn bounds(&self) -> (Vec2, Vec2) {
        match self {
            Room::Tube { a, b, r, .. } => (a.min(*b) - Vec2::splat(*r), a.max(*b) + Vec2::splat(*r)),
            Room::Drum { c, r, .. } => (*c - Vec2::splat(*r), *c + Vec2::splat(*r)),
            Room::Ramp { a, b, hw, .. } => (a.min(*b) - Vec2::splat(*hw), a.max(*b) + Vec2::splat(*hw)),
        }
    }
}

// ---------------------------------------------------------------------------
// uniform grid
// ---------------------------------------------------------------------------

const GRID_CELL: f32 = 8.0;
/// Largest query radius the grid margin covers (car probes, avatar).
const GRID_MARGIN: f32 = 1.5;

#[derive(Clone, Debug)]
struct Cells {
    nx: usize,
    nz: usize,
    cells: Vec<Vec<u32>>,
}

impl Cells {
    fn new() -> Self {
        let nx = (2.0 * EXT_X / GRID_CELL).ceil() as usize + 1;
        let nz = (2.0 * EXT_Z / GRID_CELL).ceil() as usize + 1;
        Self { nx, nz, cells: vec![Vec::new(); nx * nz] }
    }
    fn ij(&self, p: Vec2) -> (usize, usize) {
        let i = ((p.x + EXT_X) / GRID_CELL).floor().clamp(0.0, (self.nx - 1) as f32) as usize;
        let j = ((p.y + EXT_Z) / GRID_CELL).floor().clamp(0.0, (self.nz - 1) as f32) as usize;
        (i, j)
    }
    fn insert(&mut self, id: u32, lo: Vec2, hi: Vec2) {
        let (i0, j0) = self.ij(lo - Vec2::splat(GRID_MARGIN));
        let (i1, j1) = self.ij(hi + Vec2::splat(GRID_MARGIN));
        for j in j0..=j1 {
            for i in i0..=i1 {
                self.cells[j * self.nx + i].push(id);
            }
        }
    }
    fn at(&self, p: Vec2) -> &[u32] {
        let (i, j) = self.ij(p);
        &self.cells[j * self.nx + i]
    }
}

// ---------------------------------------------------------------------------
// static island colliders (built once)
// ---------------------------------------------------------------------------

/// Hub drum radius. Mirrors `HUB_R` (marine.rs).
const HUB_R: f32 = 7.5;
/// Bridge deck half width and parapet height. Mirrors `bridge` (harbor.rs).
const BRIDGE_HW: f32 = 4.0;

struct River {
    /// (a, b, level a, level b, half width a, half width b)
    segs: Vec<(Vec2, Vec2, f32, f32, f32, f32)>,
    cells: Cells,
}

struct Statics {
    solids: Vec<Solid>,
    solid_cells: Cells,
    decks: Vec<Deck>,
    deck_cells: Cells,
    rooms: Vec<Room>,
    room_cells: Cells,
    river: River,
    surf: SurfSet,
    /// Ledges to climb: outline seen from above, underside and top.
    shelves: Vec<(Shape, f32, f32)>,
    shelf_cells: Cells,
    /// The escarpment's rock, where there are ledges on it.
    face: Option<crate::ledge::Face>,
    /// What each solid is made of (bullet impacts), parallel to `solids`.
    solid_mats: Vec<SolidMat>,
    /// The drawn asphalt / lane ribbons (gameplay floor = visible road).
    /// The drawn road surfaces, which wheels and feet ride.
    roads: Arc<crate::road::Decks>,
}

/// What a solid is made of, for bullet impacts (sparks, chips, splinters).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolidMat {
    Stone,
    Plaster,
    Wood,
    Metal,
}

// ---------------------------------------------------------------------------
// road decks: the floor follows the drawn road surface
// ---------------------------------------------------------------------------

/// A ribbon more than this above the terrain is not the road under the
/// point (a road crossing over a deck or tunnel on a level above). Below
/// it the ribbon is the road, embankments into a bridge included.
const ROAD_MAX_LIFT: f32 = 1.6;
/// The highest road edge a body steps or rolls up onto from below.
const ROAD_STEP_UP: f32 = 0.45;

struct Props {
    /// (centre, radius, bottom, top, walkable)
    items: Vec<(Vec2, f32, f32, f32, bool)>,
    cells: Cells,
}

/// A game owns its map. Rebuilding an embedded host must not replace the
/// first map's roads or turn its felled trees back into obstacles.
#[derive(Default)]
pub(crate) struct Collision {
    statics: OnceLock<Arc<Statics>>,
    props: OnceLock<Props>,
    flora: OnceLock<FloraCols>,
    skate: OnceLock<Arc<SkateSpot>>,
    pub(super) roads: OnceLock<super::hero::ground::RoadIndex>,
    pub(super) extracted: std::sync::Mutex<Option<super::flora::Flora>>,
}

/// What the solid touching `p` (within `r`) is made of: building and wall
/// solids by their kind, rocks are stone, trunks and knockable flora wood,
/// thin posts metal. `None` when nothing solid is there.
pub fn solid_material_at(lay: &Layout, p: Vec3, r: f32) -> Option<SolidMat> {
    solid_material(&lay.collision, p, r)
}

pub(super) fn solid_material(cache: &Collision, p: Vec3, r: f32) -> Option<SolidMat> {
    let q = v2(p);
    if let Some(st) = cache.statics.get() {
        for &i in st.solid_cells.at(q) {
            let s = &st.solids[i as usize];
            if p.y > s.top + r || p.y < s.bottom - r {
                continue;
            }
            if s.shape.sdf(q).0 < r {
                return Some(st.solid_mats.get(i as usize).copied().unwrap_or(SolidMat::Stone));
            }
        }
    }
    if let Some(props) = cache.props.get() {
        for &i in props.cells.at(q) {
            let (c, rad, bottom, top, walk) = props.items[i as usize];
            if p.y > top + r || p.y < bottom - r || q.distance(c) > rad + r {
                continue;
            }
            return Some(if walk {
                SolidMat::Stone
            } else if rad < 0.12 {
                // thin poles and bollards
                SolidMat::Metal
            } else {
                SolidMat::Wood
            });
        }
    }
    if let Some(f) = cache.flora.get() {
        for &i in f.cells.at(q) {
            let (c, rad, bottom, top) = f.items[i as usize];
            if f.standing[i as usize].load(Ordering::Relaxed) && p.y <= top + r && p.y >= bottom - r && q.distance(c) <= rad + r {
                // street lamps are short and thin; palms are tall trunks
                return Some(if top - bottom < 6.5 && rad < 0.25 { SolidMat::Metal } else { SolidMat::Wood });
            }
        }
    }
    None
}

/// Knockable flora colliders (see [`IslandWorld::register_flora`]).
struct FloraCols {
    items: Vec<(Vec2, f32, f32, f32)>,
    standing: Arc<[AtomicBool]>,
    cells: Cells,
}

/// Breaking surf set tuned to the island's SW surf beach: 10 s groundswell,
/// 1.35 m offshore, shoaling to 1.5-2.5 m faces that break where the beach
/// is ~2.5 m deep and peel along `surf_dir`'s shoulder. The renderer can
/// draw breakers from these numbers (`ocean.rs` uploads the set's tables).
pub fn surf_wave_params(lay: &Layout) -> SurfWaveParams {
    let beach = v2(lay.surf_beach);
    let dir = lay.surf_dir.normalize_or(Vec2::new(0.0, 1.0));
    // break where the still water is about H_b / gamma deep (H_b ~2.5 m)
    let depth = |s: f32| {
        let p = beach + dir * s;
        -lay.h(p.x, p.y)
    };
    let mut break_s = 70.0;
    let mut s = 200.0;
    while s > 10.0 {
        if depth(s) <= 3.1 {
            break_s = s;
            break;
        }
        s -= 1.0;
    }
    SurfWaveParams { beach, dir, break_s: break_s.clamp(25.0, 160.0), h0: 1.8, peel_angle: 0.55, ..SurfWaveParams::default() }
}

/// Walkable rock steps of the crawl trail and the ford exit: each slab
/// rock with a `ledge` height becomes a flat-topped solid with a sheer face
/// (the boulder mesh drawn over it supplies the look). Frame as the instance:
/// `Quat::from_rotation_y(yaw)`, slab prototype ~1.4 x 1.2 m per unit scale.
fn crawl_ledges(lay: &Layout, solids: &mut Vec<Solid>) {
    for r in &lay.crawl_rocks {
        let Some(top) = r.ledge else { continue };
        let ex = Vec2::new(r.yaw.cos(), -r.yaw.sin());
        let ez = Vec2::new(r.yaw.sin(), r.yaw.cos());
        let (hx, hz) = (1.4 * r.scale.x * 0.82, 1.2 * r.scale.z * 0.82);
        let c = Vec2::new(r.pos.x, r.pos.z);
        let pts = vec![c - ex * hx - ez * hz, c + ex * hx - ez * hz, c + ex * hx + ez * hz, c - ex * hx + ez * hz];
        solids.push(Solid { shape: Shape::Poly { pts }, bottom: r.pos.y - 1.0, top: r.pos.y + top, walkable: true });
    }
}

fn build_statics(lay: &Layout) -> Statics {
    let mut solids: Vec<Solid> = Vec::new();
    let mut decks: Vec<Deck> = Vec::new();
    let mut rooms: Vec<Room> = Vec::new();
    let solid = |shape: Shape, bottom: f32, top: f32, walkable: bool| Solid { shape, bottom, top, walkable };
    let mut mat_marks: Vec<(usize, SolidMat)> = Vec::new();

    mat_marks.push((solids.len(), SolidMat::Plaster));
    // --- town houses
    for h in crate::town::house_footprints(lay) {
        let x = Vec2::new(h.fwd.y, -h.fwd.x); // town frame: x = Y x z
        let c = |sx: f32, sz: f32| h.center + x * (sx * h.half_w) + h.fwd * (sz * h.half_d);
        let pts = vec![c(-1.0, -1.0), c(1.0, -1.0), c(1.0, 1.0), c(-1.0, 1.0)];
        // flat collision roof halfway up the pitched roof
        solids.push(solid(Shape::Poly { pts }, h.bottom, h.eave + 1.2, true));
    }
    mat_marks.push((solids.len(), SolidMat::Stone));
    // --- rock-crawl ledges and the ford's rock-step exit (flat tops, sheer faces)
    crawl_ledges(lay, &mut solids);
    mat_marks.push((solids.len(), SolidMat::Stone));
    // --- church (footprint of build_church in its frame)
    {
        let t = &lay.town;
        let fwd = Vec2::new(t.church_yaw.sin(), t.church_yaw.cos());
        let x = Vec2::new(fwd.y, -fwd.x);
        let o = v2(t.church);
        let c = |lx: f32, lz: f32| o + x * lx + fwd * lz;
        let y0 = t.plaza.y;
        solids.push(solid(Shape::Poly { pts: vec![c(-11.0, -14.0), c(11.0, -14.0), c(11.0, 12.0), c(-11.0, 12.0)] }, y0 - 2.0, y0 + 14.5, true));
    }
    mat_marks.push((solids.len(), SolidMat::Stone));
    // --- town wall: capsules along the wall line, gaps at the gates, walkable top
    {
        let t = &lay.town;
        let p2 = v2(t.plaza);
        let wall: Vec<Vec2> = t.wall.iter().map(|p| v2(*p)).collect();
        let gates: Vec<Vec2> = t.gates.iter().map(|g| v2(*g)).collect();
        let n = wall.len();
        let top_at = |c: Vec2| {
            let nrm = (c - p2).normalize_or(Vec2::X);
            let gin = lay.h(c.x - nrm.x * 1.6, c.y - nrm.y * 1.6);
            gin.max(lay.h(c.x, c.y)) + 8.5
        };
        for i in 0..n {
            let (a, b) = (wall[i], wall[(i + 1) % n]);
            let len = a.distance(b);
            let steps = (len / 3.0).ceil().max(1.0) as usize;
            for k in 0..steps {
                let sa = a.lerp(b, k as f32 / steps as f32);
                let sb = a.lerp(b, (k + 1) as f32 / steps as f32);
                let mid = (sa + sb) * 0.5;
                if gates.iter().any(|g| g.distance(mid) < 5.6) {
                    continue;
                }
                let nrm = (mid - p2).normalize_or(Vec2::X);
                let off = nrm * 0.5; // the wall batters outward
                let bottom = lay.h(mid.x, mid.y).min(lay.h(mid.x + nrm.x * 3.0, mid.y + nrm.y * 3.0)) - 2.0;
                solids.push(solid(Shape::Capsule { a: sa + off, b: sb + off, r: 1.15 }, bottom, top_at(mid), true));
            }
        }
    }
    mat_marks.push((solids.len(), SolidMat::Plaster));
    // --- harbour buildings, decks
    for (pts, bottom, top) in crate::harbor::building_volumes(lay) {
        if pts.len() >= 3 {
            solids.push(solid(Shape::Poly { pts }, bottom, top, true));
        }
    }
    for (a, b, hw, y) in crate::harbor::deck_strips(lay) {
        decks.push(Deck { a, b, hw, y0: y, y1: y, surface: Surface::Cobble });
    }
    mat_marks.push((solids.len(), SolidMat::Stone));
    mat_marks.push((solids.len(), SolidMat::Metal));
    // --- the goals of the soccer pitch: posts and nets, open in front
    for (f, g) in lay.pitch.iter().flat_map(|f| f.goals().map(|g| (f, g))) {
        let at = |x: f32, z: f32| v2(f.at + f.turn * (g.at + Vec3::Y.cross(g.out) * (x * 0.5 * g.wide) + g.out * z));
        for (a, b) in [(at(-1.0, 0.0), at(-1.0, -g.deep)), (at(-1.0, -g.deep), at(1.0, -g.deep)), (at(1.0, -g.deep), at(1.0, 0.0))] {
            solids.push(solid(Shape::Capsule { a, b, r: 0.05 }, f.at.y - 0.6, f.at.y + g.high, false));
        }
    }
    // --- the rinks: ice or asphalt to stand on, boards with a gate, a ramp up to it, and goals
    for f in lay.rinks() {
        let at = |p: Vec2| v2(f.at + f.turn * Vec3::new(p.x, 0.0, p.y));
        let (half, r) = (f.half, f.corner);
        let ice = |z0: f32, z1: f32, hw: f32| Deck { a: at(Vec2::new(0.0, z0)), b: at(Vec2::new(0.0, z1)), hw, y0: f.at.y, y1: f.at.y, surface: Surface::Asphalt };
        decks.push(ice(r - half.y, half.y - r, half.x));
        for k in 0..7 {
            let (a, b) = (r * k as f32 / 7.0, r * (k + 1) as f32 / 7.0);
            let hw = half.x - r + (r * r - a * a).sqrt();
            decks.push(ice(half.y - r + a - 0.02, half.y - r + b, hw));
            decks.push(ice(r - half.y - b, r - half.y - a + 0.02, hw));
        }
        let gate = crate::rink::GATE;
        decks.push(Deck { a: at(Vec2::new(half.x - 0.1, 0.0)), b: at(Vec2::new(half.x + crate::rink::RAMP, 0.0)), hw: 0.5 * gate, y0: f.at.y, y1: f.at.y - crate::grounds::OVER, surface: Surface::Asphalt });
        for w in crate::rink::boards().windows(2) {
            solids.push(solid(Shape::Capsule { a: at(w[0]), b: at(w[1]), r: 0.05 }, f.at.y - 0.6, f.at.y + crate::rink::HIGH, false));
        }
        for g in f.hockey_goals() {
            let at = |x: f32, z: f32| v2(f.at + f.turn * (g.at + Vec3::Y.cross(g.out) * (x * 0.5 * g.wide) + g.out * z));
            for (a, b) in [(at(-1.0, 0.0), at(-0.9, -g.deep)), (at(-0.9, -g.deep), at(0.9, -g.deep)), (at(0.9, -g.deep), at(1.0, 0.0))] {
                solids.push(solid(Shape::Capsule { a, b, r: 0.05 }, f.at.y - 0.2, f.at.y + g.high, false));
            }
        }
    }
    mat_marks.push((solids.len(), SolidMat::Stone));
    // --- bridges: flat deck + parapets. Mirrors `bridge` (harbor.rs).
    for &(c, yaw, span) in &lay.bridges {
        let along = v2(Quat::from_rotation_y(yaw) * Vec3::Z);
        let side = Vec2::new(along.y, -along.x);
        let hl = span * 0.5 + 6.0;
        let o = v2(c);
        decks.push(Deck { a: o - along * hl, b: o + along * hl, hw: BRIDGE_HW, y0: c.y, y1: c.y, surface: Surface::Cobble });
        // collider-only approach ramps where the road meets the abutment below
        // the deck: a wheel cannot mount a half-metre kerb at speed
        for sgn in [-1.0f32, 1.0] {
            let end = o + along * (sgn * hl);
            let far = end + along * (sgn * 7.0);
            let (ge, gf) = (lay.h(end.x, end.y), lay.h(far.x, far.y));
            if c.y - ge > 0.08 && c.y - ge < 1.2 && gf < c.y {
                decks.push(Deck { a: end, b: far, hw: BRIDGE_HW, y0: c.y, y1: gf + 0.02, surface: Surface::Asphalt });
            }
        }
        for sx in [-1.0f32, 1.0] {
            let e = side * (sx * (BRIDGE_HW + 0.2));
            let a = o + e - along * (hl - 1.5);
            let b = o + e + along * (hl - 1.5);
            solids.push(solid(Shape::Capsule { a, b, r: 0.3 }, c.y - 1.0, c.y + 0.95, true));
        }
    }
    mat_marks.push((solids.len(), SolidMat::Wood));
    // --- lookout tower: legs, zigzag stairs, platform. Mirrors `lookout` (harbor.rs).
    {
        let base = lay.lookout;
        let (hb, ht, hc) = (3.6f32, 2.0f32, 18.0f32);
        let q = Quat::from_rotation_y(0.35);
        let (fx, fz) = (v2(q * Vec3::X), v2(q * Vec3::Z));
        let o = v2(base);
        let at = |x: f32, z: f32| o + fx * x + fz * z;
        let mut gy = f32::MAX;
        for (x, z) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let p = at(x * hb, z * hb);
            gy = gy.min(lay.h(p.x, p.y));
        }
        for (x, z) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            // legs lean in from hb to ht; collide on the lower two thirds
            let s = lerp(hb, ht, 0.3);
            solids.push(solid(Shape::Circle { c: at(x * s, z * s), r: 0.35 }, gy - 1.0, gy + hc, false));
        }
        let flights = 8;
        let rise = (hc - 0.6) / flights as f32;
        let run = 2.4;
        for k in 0..flights {
            let y0 = gy + 0.6 + k as f32 * rise;
            let dirz = if k % 2 == 0 { 1.0 } else { -1.0 };
            let x = if k % 2 == 0 { 0.45 } else { -0.45 };
            let z0 = -dirz * run * 0.5;
            let (a, b) = (at(x, z0), at(x, z0 + dirz * run));
            if k == 0 {
                // first flight reaches down to the ground
                let ext = at(x, z0 - dirz * run * 0.3);
                decks.push(Deck { a: ext, b, hw: 0.5, y0: gy, y1: y0 + rise, surface: Surface::Dirt });
            } else {
                decks.push(Deck { a, b, hw: 0.5, y0, y1: y0 + rise, surface: Surface::Dirt });
            }
            let zl = z0 + dirz * (run + 0.45);
            decks.push(Deck { a: at(-0.95, zl), b: at(0.95, zl), hw: 0.45, y0: y0 + rise, y1: y0 + rise, surface: Surface::Dirt });
        }
        let pd = 2.7;
        decks.push(Deck { a: at(0.0, -pd), b: at(0.0, pd), hw: pd, y0: gy + hc + 0.2, y1: gy + hc + 0.2, surface: Surface::Dirt });
    }
    mat_marks.push((solids.len(), SolidMat::Metal));
    // --- spire: its ring of pipes on a plinth. Mirrors `spire` (harbor.rs).
    {
        let c = v2(lay.spire);
        let hi = (0..12).map(|k| c + Vec2::from_angle(k as f32 * TAU / 12.0) * 3.6).map(|p| lay.h(p.x, p.y)).fold(f32::MIN, f32::max);
        solids.push(solid(Shape::Circle { c, r: 3.5 }, hi - 3.0, hi + 0.55, false));
        solids.push(solid(Shape::Circle { c, r: 2.5 }, hi - 1.0, hi + 35.0, false));
        // the slabs before the door in the cliff. Mirrors `blast_door`.
        let (d, yaw) = (lay.bunker_door, lay.bunker_yaw);
        let f = Vec2::new(yaw.sin(), yaw.cos());
        decks.push(Deck { a: v2(d) + f * 1.6, b: v2(d) + f * 16.0, hw: 10.9, y0: d.y + 0.12, y1: d.y + 0.12, surface: Surface::Cobble });
    }
    // --- the hospital
    if let Some(c) = &lay.clinic {
        use foreplay_riviera::hospital::{COURT, DEEP, HALF};
        mat_marks.push((solids.len(), SolidMat::Plaster));
        solids.extend(c.solids().into_iter().map(|(pts, foot, top)| solid(Shape::Poly { pts }, foot, top, true)));
        let y = c.at.y;
        decks.push(Deck { a: c.out(0.0, COURT as f32), b: c.out(0.0, -DEEP as f32), hw: HALF as f32, y0: y, y1: y, surface: Surface::Cobble });
    }
    mat_marks.push((solids.len(), SolidMat::Stone));
    // --- sea stacks
    for (k, (base, ..)) in lay.sea_stacks.iter().enumerate() {
        // every column is a step of its own
        for c in crate::rocks::stack_columns(k) {
            solids.push(solid(Shape::Circle { c: v2(*base) + c.stand, r: 0.5 * c.across() }, base.y - 30.0, c.top, true));
        }
    }
    mat_marks.push((solids.len(), SolidMat::Stone));
    // --- the railway: ballast and arches to walk on, parapets, platforms
    if let Some(r) = &lay.railway {
        use crate::railway::{BACK, EDGE, PLATFORM, RAMPS, place, platform};
        let line = &r.line;
        let flat = |x: f32, s: f32| v2(place(line, x, 0.0, s));
        let n = (line.len() / 8.0).floor();
        for k in 0..n as usize {
            let (a, b) = (line.len() * k as f32 / n, line.len() * (k + 1) as f32 / n);
            let top = r.track.sleeper_top();
            let (ya, yb) = (line.point(a).y + top, line.point(b).y + top);
            decks.push(Deck { a: flat(0.0, a), b: flat(0.0, b), hw: 1.75, y0: ya, y1: yb, surface: Surface::Dirt });
            if r.on_arches(a) && r.on_arches(b) {
                let low = r.track.formation() - top;
                decks.push(Deck { a: flat(0.0, a), b: flat(0.0, b), hw: 2.5, y0: ya + low, y1: yb + low, surface: Surface::Dirt });
                for x in [-2.44f32, 2.44] {
                    solids.push(solid(Shape::Capsule { a: flat(x, a), b: flat(x, b), r: 0.19 }, ya.min(yb) - 1.4, ya.max(yb) + low + 1.08, true));
                }
            }
        }
        for a in &r.arches {
            let count = ((a[1] - a[0]) / 11.5).round().max(1.0);
            for k in 0..=count as usize {
                let s = a[0] + (a[1] - a[0]) * k as f32 / count;
                let c = [(-2.8, -1.1), (2.8, -1.1), (2.8, 1.1), (-2.8, 1.1)].map(|(x, z)| flat(x, s + z));
                solids.push(solid(Shape::Poly { pts: c.to_vec() }, -30.0, line.point(s).y - 5.6, false));
            }
        }
        for st in &r.stations {
            let mid = (EDGE + BACK) * 0.5;
            let y = |s: f32| line.point(s).y + platform(st, s);
            // a step wider than the stone, over the gap to the carriages
            let strip = |a: f32, b: f32| Deck { a: flat(-mid + 0.06, a), b: flat(-mid + 0.06, b), hw: (BACK - EDGE) * 0.5 + 0.08, y0: y(a), y1: y(b), surface: Surface::Cobble };
            let cuts = [st.from - RAMPS, st.from, st.middle(), st.to, st.to + RAMPS];
            decks.extend(cuts.windows(2).map(|w| strip(w[0], w[1])));
            for (a, b) in [(st.from - RAMPS * 0.4, st.middle()), (st.middle(), st.to + RAMPS * 0.4)] {
                let pts = [(-EDGE - 0.02, a), (-EDGE - 0.02, b), (-BACK, b), (-BACK, a)].map(|(x, s)| flat(x, s)).to_vec();
                let top = y(a).min(y(b));
                solids.push(solid(Shape::Poly { pts }, top - 2.4, top - 0.35, false));
            }
            // the steps at the back
            let s = st.middle() + 6.0;
            let h = line.point(s).y;
            decks.push(Deck { a: flat(-BACK + 0.1, s), b: flat(-BACK - 3.0, s), hw: 2.0, y0: h + PLATFORM - 0.05, y1: h - crate::railway::ABOVE, surface: Surface::Cobble });
            for p in crate::railway::columns(r, st) {
                solids.push(solid(Shape::Circle { c: v2(p), r: 0.12 }, p.y - 0.2, p.y + 3.3, false));
            }
        }
    }
    mat_marks.push((solids.len(), SolidMat::Metal));
    // --- glass tunnel: shell solids + dry rooms. Mirrors `Site` (marine.rs).
    {
        let tn = &lay.tunnel;
        let k = tn.radius / 3.4;
        let floor = tn.y - 2.2 * k;
        let r_in = tn.radius - 0.15;
        let n = 120;
        let ring: Vec<Vec2> = (0..n).map(|i| v2(tn.point(i as f32 / n as f32 * TAU))).collect();
        let tube = |a: Vec2, b: Vec2, solids: &mut Vec<Solid>, rooms: &mut Vec<Room>| {
            rooms.push(Room::Tube { a, b, axis_y: tn.y, r: r_in, floor });
            solids.push(Solid { shape: Shape::Capsule { a, b, r: tn.radius + 0.12 }, bottom: tn.y - tn.radius - 0.8, top: tn.y + tn.radius * 0.92, walkable: true });
        };
        for i in 0..n {
            tube(ring[i], ring[(i + 1) % n], &mut solids, &mut rooms);
        }
        let (hub, spur_b) = crate::sea_door::SeaDoor::spur(lay);
        let dir = (spur_b - hub).normalize();
        tube(hub, spur_b + dir * 1.0, &mut solids, &mut rooms);
        rooms.push(Room::Drum { c: hub, r: HUB_R - 0.4, floor, ceil: tn.y + tn.radius + 1.0 });
        solids.push(Solid { shape: Shape::Circle { c: hub, r: HUB_R + 0.3 }, bottom: floor - 1.0, top: tn.y + tn.radius + 1.2, walkable: true });
        for d in &tn.domes {
            let c = v2(*d);
            rooms.push(Room::Drum { c, r: tn.dome_radius - 0.6, floor, ceil: floor + 6.0 });
            solids.push(Solid { shape: Shape::Circle { c, r: tn.dome_radius + 0.3 }, bottom: floor - 1.0, top: floor + 6.5, walkable: true });
        }
        // the passage from the beach, the stair to it, and the terrace round the stair
        use foreplay_riviera::sea_door::{FOOT, HALF, HEAD, WAY};
        let door = crate::sea_door::SeaDoor::new(lay, -1.0);
        let hw = crate::sea_door::HALF_WAY;
        for w in door.floor.windows(2) {
            rooms.push(Room::Ramp { a: w[1].0, b: w[0].0, hw, y0: w[1].1, y1: w[0].1, head: 2.4 });
        }
        let [(a, y0), (b, y1)] = door.stair();
        rooms.push(Room::Ramp { a, b, hw, y0, y1, head: 4.8 });
        let (hx, hz, well, head, foot) = (HALF[0] as f32, HALF[1] as f32, WAY as f32 + 0.1, HEAD as f32, FOOT as f32 + 0.1);
        let y = door.terrace();
        let mut flat = |x: f32, hw: f32, z0: f32, z1: f32, y0: f32| decks.push(Deck { a: door.at(x, z0), b: door.at(x, z1), hw, y0, y1: y, surface: Surface::Cobble });
        flat(0.0, hx, -hz, head, y);
        flat(0.0, hx, foot, hz, y);
        flat((hx + well) * 0.5, (hx - well) * 0.5, head, foot, y);
        flat(-(hx + well) * 0.5, (hx - well) * 0.5, head, foot, y);
        flat(0.0, 3.2, -hz - 0.9, -hz, y - 0.45);
        // the rail round the stair, and the feet of the roof
        let x = WAY as f32 + 0.2;
        for (a, b) in [((-x, head + 0.1), (-x, foot)), ((-x, foot), (x, foot)), ((x, foot), (x, head + 0.1))] {
            solids.push(solid(Shape::Capsule { a: door.at(a.0, a.1), b: door.at(b.0, b.1), r: 0.12 }, y - 0.1, y + 1.05, false));
        }
        for (x, z) in [(-5.0, -3.6), (5.0, -3.6), (-5.0, 4.5), (5.0, 4.5)] {
            solids.push(solid(Shape::Circle { c: door.at(x, z), r: 0.27 }, y - 0.1, y + 3.0, false));
        }
    }

    let mut solid_mats = Vec::with_capacity(solids.len());
    for (k, &(from, m)) in mat_marks.iter().enumerate() {
        let to = mat_marks.get(k + 1).map_or(solids.len(), |n| n.0);
        solid_mats.extend(std::iter::repeat_n(m, to.saturating_sub(from)));
    }
    // --- grids
    let mut solid_cells = Cells::new();
    for (i, s) in solids.iter().enumerate() {
        let (lo, hi) = s.shape.bounds();
        solid_cells.insert(i as u32, lo, hi);
    }
    let mut shelves = Vec::new();
    let mut shelf_cells = Cells::new();
    for s in &lay.shelves {
        for (pts, top) in s.blocks() {
            let shape = Shape::Poly { pts };
            let (lo, hi) = shape.bounds();
            shelf_cells.insert(shelves.len() as u32, lo, hi);
            shelves.push((shape, top - s.thick, top));
        }
    }
    let face = (!shelves.is_empty()).then(|| crate::ledge::Face::new(&lay.cliff));
    let mut deck_cells = Cells::new();
    for (i, d) in decks.iter().enumerate() {
        let (lo, hi) = d.bounds();
        deck_cells.insert(i as u32, lo, hi);
    }
    let mut room_cells = Cells::new();
    for (i, r) in rooms.iter().enumerate() {
        let (lo, hi) = r.bounds();
        room_cells.insert(i as u32, lo, hi);
    }

    // --- river: polyline with level and width, flowing with increasing index
    let mut river = River { segs: Vec::new(), cells: Cells::new() };
    for i in 1..lay.river.len() {
        let (a, b) = (lay.river[i - 1], lay.river[i]);
        let (wa, wb) = (lay.river_width[i - 1] * 0.5, lay.river_width[i] * 0.5);
        let id = river.segs.len() as u32;
        river.segs.push((v2(a), v2(b), a.y, b.y, wa, wb));
        river.cells.insert(id, v2(a).min(v2(b)) - Vec2::splat(wa.max(wb)), v2(a).max(v2(b)) + Vec2::splat(wa.max(wb)));
    }

    // --- sea
    let params = surf_wave_params(lay);
    let surf = SurfSet::new(params, |s| {
        let p = params.beach + params.dir * s;
        -lay.h(p.x, p.y)
    });

    let roads = Arc::clone(&super::hero::ground::island_roads(lay).0);
    Statics { solids, solid_cells, decks, deck_cells, rooms, room_cells, river, surf, shelves, shelf_cells, face, solid_mats, roads }
}

// ---------------------------------------------------------------------------
// the world
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct IslandWorld<'a> {
    pub lay: &'a Layout,
    st: Arc<Statics>,
    /// Knockable palms / lamps collide (off for cars: [`crate::play::flora`]
    /// handles their strikes).
    flora: bool,
    /// The game's rocks and trees belong to this layout.
    shared: bool,
    /// The train as it stands now.
    cars: Option<Arc<foreplay_rail::ride::Cars>>,
    /// Cars that stand about, for whoever is on foot.
    parked: &'a [super::parked::Hull],
}

impl std::fmt::Debug for IslandWorld<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IslandWorld").field("solids", &self.st.solids.len()).field("decks", &self.st.decks.len()).finish()
    }
}

impl<'a> IslandWorld<'a> {
    /// Cheap after the first call. Each map builds its own colliders once.
    pub fn new(lay: &'a Layout) -> Self {
        let st = lay.collision.statics.get_or_init(|| Arc::new(build_statics(lay))).clone();
        Self { lay, st, flora: true, shared: true, cars: None, parked: &[] }
    }

    /// A world of its own for a layout that is not the shared one.
    #[cfg(test)]
    pub fn apart(lay: &'a Layout) -> Self {
        Self { lay, st: Arc::new(build_statics(lay)), flora: true, shared: false, cars: None, parked: &[] }
    }

    /// The same world with a train in it.
    #[must_use]
    pub fn with_cars(self, cars: Option<Arc<foreplay_rail::ride::Cars>>) -> Self {
        Self { cars, ..self }
    }

    /// The same world with these cars in the way.
    #[must_use]
    pub fn with_parked(self, parked: &'a [super::parked::Hull]) -> Self {
        Self { parked, ..self }
    }

    /// The same world without the knockable flora colliders (for cars,
    /// which meet palms and lamps in [`crate::play::flora::Flora::step`]).
    #[must_use]
    pub fn without_flora(&self) -> Self {
        Self { lay: self.lay, st: self.st.clone(), flora: false, shared: self.shared, cars: self.cars.clone(), parked: self.parked }
    }

    /// Register the knockable flora's trunk colliders: (centre, radius,
    /// bottom, top). Call once; later calls are ignored.
    pub fn register_flora(lay: &Layout, items: &[(Vec2, f32, f32, f32)]) -> Arc<[AtomicBool]> {
        let flora = lay.collision.flora.get_or_init(|| {
            let mut cells = Cells::new();
            for (i, it) in items.iter().enumerate() {
                cells.insert(i as u32, it.0 - Vec2::splat(it.1), it.0 + Vec2::splat(it.1));
            }
            FloraCols { items: items.to_vec(), standing: items.iter().map(|_| AtomicBool::new(true)).collect(), cells }
        });
        Arc::clone(&flora.standing)
    }

    fn flora_push(&self, q: Vec2, p: Vec3, r: f32, mut out: Vec2) -> Vec2 {
        let Some(f) = self.lay.collision.flora.get().filter(|_| self.flora && self.shared) else { return out };
        for &i in f.cells.at(q) {
            let (c, rad, bottom, top) = f.items[i as usize];
            if !f.standing[i as usize].load(Ordering::Relaxed) || p.y >= top || p.y + 1.7 < bottom {
                continue;
            }
            let d = q + out - c;
            let l = d.length();
            if l < rad + r {
                out += if l > 1e-4 { d / l } else { Vec2::X } * (rad + r - l);
            }
        }
        out
    }

    /// Register trunk / rock / post colliders from the scene's instanced
    /// sets (vegetation, lamps, pilings). Call once after building the scene
    /// content; later calls are ignored. Trees collide on their trunk (bark
    /// vertices near the ground), rocks on their full bounds with a walkable
    /// top, and narrow tall props (lamps, bollards, pilings) as posts.
    pub fn register_props(lay: &Layout, sets: &[InstancedSet]) {
        lay.collision.props.get_or_init(|| build_props(sets));
    }

    fn props(&self) -> Option<&Props> {
        self.lay.collision.props.get().filter(|_| self.shared)
    }

    /// Number of static solids and decks (diagnostics).
    pub fn collider_counts(&self) -> (usize, usize, usize) {
        (self.st.solids.len(), self.st.decks.len(), self.props().map_or(0, |p| p.items.len()))
    }

    /// The breaking surf set's parameters (see [`surf_wave_params`]).
    pub fn surf_wave_params(&self) -> SurfWaveParams {
        self.st.surf.params
    }

    /// The surf set itself (AI, cameras, renderer hooks).
    pub fn surf_set(&self) -> &SurfSet {
        &self.st.surf
    }

    /// The visible road surface at x, z (asphalt and lane ribbons, their
    /// shoulder strips included), `None` off the roads or where the ribbon
    /// is on another level.
    pub fn road_top(&self, x: f32, z: f32) -> Option<f32> {
        let h = self.lay.h(x, z);
        self.st.roads.top(Vec2::new(x, z), h, true, |y| y > h && y - h < ROAD_MAX_LIFT)
    }

    #[cfg(test)]
    pub(super) fn road_decks(&self) -> Arc<crate::road::Decks> {
        Arc::clone(&self.st.roads)
    }

    /// `p` is in the air of one of the island's caves.
    pub fn in_cave(&self, p: Vec3) -> bool {
        self.cave(p).is_some()
    }

    /// Floor, clearance and way in when `p` is in one of the island's caves.
    fn cave(&self, p: Vec3) -> Option<(f32, f32, Vec2)> {
        crate::cave::IslandCave::around(self.lay, p)?.probe(self.lay, p)
    }

    /// The highest ledge or rock of the escarpment to stand on under `p`.
    fn ledge_below(&self, p: Vec3) -> Option<f32> {
        let st = &self.st;
        let face = st.face.as_ref()?;
        let lim = p.y + 0.05;
        let q = v2(p);
        let on = |i: &u32| {
            let (shape, _, top) = &st.shelves[*i as usize];
            (*top <= lim && shape.sdf(q).0 <= 1e-4).then_some(*top)
        };
        let shelves = st.shelf_cells.at(q).iter().filter_map(on);
        shelves.chain(face.floor(p.x, p.z, lim)).reduce(f32::max)
    }

    /// The highest floor under `p`, ledges aside.
    fn floor_below(&self, p: Vec3) -> f32 {
        if let Some(f) = self.room_floor(p) {
            return f;
        }
        let q = v2(p);
        let st = &self.st;
        let lim = p.y + 0.05;
        let mut g = self.lay.ground(p.x, p.z);
        // the drawn road ribbon (a 0.2-0.35 m deck over the carved terrain)
        if let Some(r) = self.road_top(p.x, p.z) {
            if r <= lim + ROAD_STEP_UP {
                g = g.max(r);
            }
        }
        for &i in st.deck_cells.at(q) {
            if let Some(f) = st.decks[i as usize].floor(q) {
                if f <= lim && f > g {
                    g = f;
                }
            }
        }
        for &i in st.solid_cells.at(q) {
            let s = &st.solids[i as usize];
            if s.walkable && s.top <= lim && s.top > g && s.shape.sdf(q).0 <= 0.0 {
                g = s.top;
            }
        }
        if let Some(props) = self.props() {
            for &i in props.cells.at(q) {
                let (c, rad, bottom, top, walk) = props.items[i as usize];
                if walk && q.distance(c) <= rad {
                    let f = rock_dome(c, rad, bottom, top, q);
                    if f <= lim && f > g {
                        g = f;
                    }
                }
            }
        }
        g
    }

    /// Floor of the dry room containing `p` (tunnel, hub, domes, ramp).
    fn room_floor(&self, p: Vec3) -> Option<f32> {
        if let Some((f, _, _)) = self.cave(p) {
            return Some(f);
        }
        let mut best: Option<f32> = None;
        for &i in self.st.room_cells.at(v2(p)) {
            if let Some((f, clr, _)) = self.st.rooms[i as usize].probe(p) {
                if clr > -0.05 && p.y >= f - 0.7 {
                    best = Some(best.map_or(f, |b: f32| b.max(f)));
                }
            }
        }
        best
    }

    /// Keep a body inside the rooms it is in: the room with the most
    /// clearance wins at junctions.
    fn room_push(&self, p: Vec3, r: f32) -> Option<Vec2> {
        let mut best: Option<(f32, Vec2)> = self.cave(p).map(|(_, clear, inward)| (clear, inward));
        for &i in self.st.room_cells.at(v2(p)) {
            if let Some((_, clr, inward)) = self.st.rooms[i as usize].probe(p) {
                if clr > -0.6 && best.is_none_or(|b| clr > b.0) {
                    best = Some((clr, inward));
                }
            }
        }
        let (clr, inward) = best?;
        Some(if clr < r { inward * (r - clr) } else { Vec2::ZERO })
    }

    fn river_at(&self, q: Vec2) -> Option<(f32, Vec2)> {
        let mut best: Option<(f32, f32, Vec2)> = None; // (dist ratio, level, flow)
        for &i in self.st.river.cells.at(q) {
            let (a, b, la, lb, wa, wb) = self.st.river.segs[i as usize];
            let (c, t) = seg_closest(q, a, b);
            let hw = lerp(wa, wb, t);
            let d = q.distance(c);
            if d > hw {
                continue;
            }
            let ratio = d / hw;
            if best.is_none_or(|bb| ratio < bb.0) {
                let len = a.distance(b).max(1e-3);
                let grade = ((la - lb) / len).max(0.0);
                // a mountain stream near the falls, a lazy river near the mouth;
                // slower at the banks
                let speed = (0.9 + 140.0 * grade).min(3.2) * (1.0 - ratio * ratio * 0.7);
                best = Some((ratio, lerp(la, lb, t), (b - a) / len * speed));
            }
        }
        best.map(|(_, l, f)| (l, self.ford_flow(q, f)))
    }

    /// The ford's riffle spreads the river over the bar: a gentler current
    /// (at most ~1.3 m/s) across the crossing reach.
    fn ford_flow(&self, q: Vec2, flow: Vec2) -> Vec2 {
        let Some(f) = &self.lay.ford else { return flow };
        let l = f.local(q);
        let k = 1.0 - smoothstep(f.reach, f.reach + 8.0, l.y.abs());
        if k <= 0.0 || l.x.abs() > f.river_half + 2.0 {
            return flow;
        }
        let v = flow.length();
        flow * lerp(1.0, (1.3 / v.max(1e-3)).min(1.0), k)
    }

    /// River segment near `q` within `widen` x its half width:
    /// (level, flow, distance / half width).
    fn river_near(&self, q: Vec2, widen: f32) -> Option<(f32, Vec2, f32)> {
        let mut best: Option<(f32, f32, Vec2)> = None;
        for &i in self.st.river.cells.at(q) {
            let (a, b, la, lb, wa, wb) = self.st.river.segs[i as usize];
            let (c, t) = seg_closest(q, a, b);
            let ratio = q.distance(c) / lerp(wa, wb, t).max(0.5);
            if ratio <= widen && best.is_none_or(|bb| ratio < bb.0) {
                best = Some((ratio, lerp(la, lb, t), (b - a).normalize_or(Vec2::X)));
            }
        }
        best.map(|(r, l, d)| (l, d, r))
    }

    /// The ground state under a contact (`None` on decks and other legacy
    /// floors): materials from the layout masks (roads, paving, dirt, forest,
    /// beach, steep rock), wet sand towards the waterline (firm = the fast
    /// line, dry soft sand above the berm), mud and gravel on river banks
    /// and beds, rock on boulders, water depth and flow from the water bodies.
    pub fn field_state(&self, p: Vec3, water: Option<WaterSample>) -> Option<FieldState> {
        let q = v2(p);
        let h = self.lay.h(p.x, p.z);
        for &i in self.st.deck_cells.at(q) {
            if self.st.decks[i as usize].floor(q).is_some_and(|f| f > h + 0.3 && (p.y - f).abs() < 0.4) {
                return None;
            }
        }
        if p.y > h + 0.25 {
            // on a boulder (domed prop) or a walkable roof / wall top
            let on_rock = self.props().is_some_and(|pr| pr.cells.at(q).iter().any(|&i| {
                let (c, rad, _, _, walk) = pr.items[i as usize];
                walk && q.distance(c) <= rad
            }));
            return on_rock.then(|| FieldState { roughness: 0.8, ..FieldState::of(Material::Rock).wet(self.rock_wetness(q, p.y, h)) });
        }
        let m = self.lay.masks(p.x, p.z);
        let road = smoothstep(0.3, 0.7, m.road);
        let paved = smoothstep(0.3, 0.7, m.paved) * (1.0 - road);
        let rest = 1.0 - road - paved;
        let sand = smoothstep(1.6, 0.9, h) * rest;
        let rock = smoothstep(32.0, 44.0, self.lay.slope_deg(p.x, p.z)) * (rest - sand).max(0.0);
        let rest2 = (rest - sand - rock).max(0.0);
        let dirt = smoothstep(0.3, 0.7, m.dirt) * rest2;
        let forest = smoothstep(0.3, 0.7, m.forest) * (rest2 - dirt).max(0.0);
        let grass = (rest2 - dirt - forest).max(0.0);
        let mut pairs = vec![
            (Material::Asphalt, road),
            (Material::Cobble, paved),
            (Material::Sand, sand),
            (Material::Rock, rock),
            (Material::Soil, dirt * 0.7 + forest * 0.4),
            (Material::Gravel, dirt * 0.3),
            (Material::Leaves, forest * 0.4),
            (Material::Roots, forest * 0.2),
            (Material::Grass, grass),
        ];
        let mut st = FieldState::default();
        // beach: wet, firm sand near the waterline, dry loose sand above
        let wet_sand = smoothstep(1.2, 0.1, h);
        st.moisture = sand * wet_sand;
        st.compaction = lerp(0.6, lerp(0.25, 0.85, wet_sand), sand) * (1.0 - road - paved) + road + paved;
        st.roughness = 0.1 + 0.5 * rock + 0.2 * forest;
        // river banks: mud on the banks, gravel and rock in the bed
        if road + paved < 0.5
            && let Some((level, _, ratio)) = self.river_near(q, 1.7)
            && h < level + 1.2
        {
            let bank = smoothstep(1.7, 1.0, ratio) * (1.0 - smoothstep(0.6, 0.95, ratio));
            let bed = 1.0 - smoothstep(0.6, 1.0, ratio);
            pairs.push((Material::Mud, bank * 2.0));
            pairs.push((Material::Gravel, bed * 1.2));
            pairs.push((Material::Rock, bed * 0.6));
            st.moisture = st.moisture.max(smoothstep(1.7, 0.9, ratio) * 0.85);
            st.soft_depth = 0.25 * bank;
            st.compaction = lerp(st.compaction, 0.3, bank);
        }
        // the ford: a firm gravel bar and gravel ramps with wheel ruts (no
        // bank mud on the crossing line)
        if let Some(f) = &self.lay.ford {
            let l = f.local(q);
            let k = (1.0 - smoothstep(f.reach - 2.0, f.reach + 2.0, l.y.abs())) * (1.0 - smoothstep(f.river_half + 12.0, f.river_half + 16.0, l.x.abs()));
            if k > 0.0 {
                for (m, w) in &mut pairs {
                    if *m == Material::Mud {
                        *w *= 1.0 - k;
                    }
                }
                pairs.push((Material::Gravel, 1.5 * k));
                pairs.push((Material::Rock, 0.4 * k));
                st.soft_depth *= 1.0 - k;
                st.compaction = lerp(st.compaction, 0.85, k);
            }
            st.rut_depth = st.rut_depth.max(f.rut(q));
        }
        st.mix = MaterialMix::from_pairs(&pairs);
        if let Some(w) = water
            && w.height > p.y
        {
            st.water_depth = w.height - p.y;
            st.water_flow = w.flow;
            st.moisture = 1.0;
        }
        Some(st)
    }

    /// Boulders by the river, the falls and the sea are wet (spray, splash,
    /// algae): slick for tyres and boots. 0 dry .. 1 soaked.
    fn rock_wetness(&self, q: Vec2, y: f32, ground: f32) -> f32 {
        let mut w: f32 = 0.0;
        if let Some((level, _, ratio)) = self.river_near(q, 2.6)
            && y < level + 1.6
        {
            w = w.max(0.9 * smoothstep(2.6, 1.0, ratio));
        }
        if ground < 1.2 {
            w = w.max(0.75 * smoothstep(1.2, 0.2, ground));
        }
        if self.lake_contains(q.x, q.y) && y < LAKE_LEVEL + 1.0 {
            w = w.max(0.8);
        }
        w
    }

    fn lake_contains(&self, x: f32, z: f32) -> bool {
        // mirrors the shoreline of `carve_lake_falls_river` (layout.rs)
        let d = Vec2::new(x - self.lay.lake_center.x, z - self.lay.lake_center.z);
        let a = d.y.atan2(d.x);
        let r = ((d.x / 82.0).powi(2) + (d.y / 50.0).powi(2)).sqrt() / (1.0 + 0.12 * (3.0 * a + 1.0).sin() + 0.07 * (5.0 * a + 2.0).cos());
        r < 1.2
    }

    fn sea_sample(&self, x: f32, z: f32, t: f32, _depth: f32) -> WaveSample {
        // the rendered sea (IFFT swell + rollers + surf set), mirrored on the CPU
        crate::render::ocean::sea_surface(self.lay).sample(x, z, t)
    }
}

/// Rocks are domes, not flat discs: the top falls by 60 % of the rock's
/// height towards the rim, so a tyre can roll up the face (xtricky domed
/// rock props) while the lower part stays a wall for the hull.
fn rock_dome(c: Vec2, rad: f32, bottom: f32, top: f32, q: Vec2) -> f32 {
    let base = bottom + 0.5;
    let d = (q.distance(c) / rad.max(1e-3)).min(1.0);
    top - 0.6 * (top - base).max(0.0) * d * d
}

fn build_props(sets: &[InstancedSet]) -> Props {
    let mut items = Vec::new();
    for set in sets {
        let name = set.name.as_str();
        if name.starts_with("tunnel") || name.contains("kelp") || name.contains("coral") || name.contains("fish") || name.contains("umbrella") || set.mesh.vertices.is_empty() {
            continue;
        }
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        let mut trunk_r = 0.0f32;
        let mut bark_top = f32::MIN;
        for v in &set.mesh.vertices {
            let p = Vec3::from(v.pos);
            lo = lo.min(p);
            hi = hi.max(p);
            if v.mat == mat::BARK {
                bark_top = bark_top.max(p.y);
                if p.y < 1.5 && v.aux != crate::trees::LIMB {
                    trunk_r = trunk_r.max(Vec2::new(p.x, p.z).length());
                }
            }
        }
        let rocky = name.contains("boulder") || name.contains("basalt") || name.contains("rock") || name.contains("stone_");
        let half_xz = (hi.x - lo.x).max(hi.z - lo.z) * 0.5;
        let kind = if trunk_r > 0.0 && !rocky {
            1 // tree trunk
        } else if rocky {
            2
        } else if half_xz <= 0.35 && hi.y - lo.y > 1.2 {
            3 // post
        } else {
            0
        };
        if kind == 0 {
            continue;
        }
        for inst in &set.instances {
            let sxz = inst.scale.x.max(inst.scale.z);
            // strongly stretched rocks are the ledge slabs (ford exit, crawl
            // lips): their own flat-topped solids collide, a circle would wall
            // the way off
            if kind == 2 && sxz > 2.5 * inst.scale.x.min(inst.scale.z) {
                continue;
            }
            let c = Vec2::new(inst.pos.x, inst.pos.z);
            match kind {
                1 => items.push((c, (trunk_r * sxz).clamp(0.12, 1.2), inst.pos.y + lo.y * inst.scale.y - 0.5, inst.pos.y + bark_top * inst.scale.y, false)),
                2 => items.push((c, (half_xz * 0.8 * sxz).max(0.3), inst.pos.y + lo.y * inst.scale.y - 0.5, inst.pos.y + hi.y * inst.scale.y * 0.9, true)),
                _ => items.push((c, (half_xz * sxz).clamp(0.08, 0.5), inst.pos.y + lo.y * inst.scale.y - 0.5, inst.pos.y + hi.y * inst.scale.y, false)),
            }
        }
    }
    let mut cells = Cells::new();
    for (i, it) in items.iter().enumerate() {
        cells.insert(i as u32, it.0 - Vec2::splat(it.1), it.0 + Vec2::splat(it.1));
    }
    Props { items, cells }
}

impl WorldQuery for IslandWorld<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        let h = self.lay.ground(x, z);
        self.road_top(x, z).map_or(h, |r| r.max(h))
    }

    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.push_out(p, r) != Vec2::ZERO
    }

    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        let q = v2(p);
        if let Some(push) = self.room_push(p, r) {
            return push;
        }
        // inside the train there is nothing but the train
        if let Some(c) = &self.cars {
            let push = c.push_out(p, r);
            if push != Vec2::ZERO || c.on(p).is_some() {
                return push;
            }
        }
        let mut out = Vec2::ZERO;
        for h in self.parked {
            out += h.push_out(p, r);
        }
        let st = &self.st;
        for &i in st.solid_cells.at(q) {
            let s = &st.solids[i as usize];
            // feet below the top, head above the bottom
            if p.y >= s.top - 0.02 || p.y + 1.7 < s.bottom {
                continue;
            }
            let (d, n) = s.shape.sdf(q + out);
            if d < r {
                out += n * (r - d);
            }
        }
        for &i in st.shelf_cells.at(q) {
            let (shape, bottom, top) = &st.shelves[i as usize];
            if p.y >= top - 0.02 || p.y + 1.7 < *bottom {
                continue;
            }
            let (d, n) = shape.sdf(q + out);
            if d < r {
                out += n * (r - d);
            }
        }
        if let Some(face) = &st.face {
            out.y += face.push(Vec3::new(p.x + out.x, p.y, p.z + out.y), r);
        }
        if let Some(props) = self.props() {
            for &i in props.cells.at(q) {
                let (c, rad, bottom, top, walk) = props.items[i as usize];
                // a rock's dome is a floor: only the part below the rim pushes
                let lid = if walk { rock_dome(c, rad, bottom, top, q) } else { top };
                if p.y >= lid - 0.02 || p.y + 1.7 < bottom {
                    continue;
                }
                let d = q + out - c;
                let l = d.length();
                if l < rad + r {
                    out += if l > 1e-4 { d / l } else { Vec2::X } * (rad + r - l);
                }
            }
        }
        self.flora_push(q, p, r, out)
    }

    fn ground_below(&self, p: Vec3) -> f32 {
        let g = self.floor_below(p);
        if let Some(f) = self.cars.as_ref().and_then(|c| c.floor_below(p)) {
            return g.max(f);
        }
        let g = self.parked.iter().filter_map(|h| h.floor_below(p)).fold(g, f32::max);
        g.max(self.ledge_below(p).unwrap_or(g))
    }

    fn solid(&self, p: Vec3) -> bool {
        if self.cave(p).is_some() {
            return crate::cave::IslandCave::around(self.lay, p).is_some_and(|c| c.solid(p));
        }
        if self.room_floor(p).is_some() {
            return self.push_out(p, 0.05) != Vec2::ZERO;
        }
        if let Some(c) = &self.cars {
            if c.push_out(p, 0.05) != Vec2::ZERO {
                return true;
            }
            if c.on(p).is_some() {
                return false;
            }
        }
        if self.parked.iter().any(|h| h.touches(p, 0.0)) {
            return true;
        }
        // a ledge overhead is not matter here
        self.blocked(p, 0.05) || self.floor_below(Vec3::new(p.x, p.y + 60.0, p.z)) > p.y + 0.02
    }

    fn surface(&self, x: f32, z: f32) -> Surface {
        let q = Vec2::new(x, z);
        // Nobody leaves prints on ice.
        if self.lay.rinks().any(|f| f.past(q) < 0.0) {
            return Surface::Asphalt;
        }
        for &i in self.st.deck_cells.at(q) {
            let d = &self.st.decks[i as usize];
            if d.floor(q).is_some_and(|f| f > self.lay.h(x, z) + 0.3) {
                return d.surface;
            }
        }
        if self.lay.skatepark.as_ref().and_then(|g| g.lip(x, z)).is_some_and(|d| d < 4.0) {
            return Surface::Asphalt;
        }
        let m = self.lay.masks(x, z);
        let h = self.lay.h(x, z);
        if self.river_at(q).is_some_and(|(level, _)| level - h > 0.25) {
            return Surface::Shallows;
        }
        if h < -0.3 {
            Surface::Shallows
        } else if h < 1.2 {
            Surface::Sand
        } else if m.road > 0.5 {
            Surface::Asphalt
        } else if m.paved > 0.5 {
            Surface::Cobble
        } else if m.dirt > 0.5 {
            Surface::Dirt
        } else if self.lay.slope_deg(x, z) > 38.0 {
            Surface::Rock
        } else {
            Surface::Grass
        }
    }

    fn surface_response(&self, patch: &ContactPatch, t: f32) -> SurfaceResponse {
        let p = patch.center;
        let water = self.water_at(p, t);
        let st = self.field_state(p, water);
        match st {
            Some(st) => SurfaceResponse::evaluate(&st, patch),
            None => SurfaceResponse::from_legacy(self.surface(p.x, p.z), water, patch),
        }
    }

    fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample> {
        let flat = |h: f32, flow: Vec2| WaterSample { height: h, normal: Vec3::Y, flow, breaking: 0.0 };
        let g = self.lay.h(x, z);
        let q = Vec2::new(x, z);
        if let Some((level, flow)) = self.river_at(q) {
            if g < level {
                return Some(flat(level, flow));
            }
        }
        if g < LAKE_LEVEL && self.lake_contains(x, z) {
            return Some(flat(LAKE_LEVEL, Vec2::ZERO));
        }
        if q.distance(v2(self.lay.pool_center)) < self.lay.pool_radius && g < POOL_LEVEL {
            return Some(flat(POOL_LEVEL, Vec2::ZERO));
        }
        if g < 0.0 {
            let s = self.sea_sample(x, z, t, -g);
            let normal = Vec3::new(-s.grad.x, 1.0, -s.grad.y).normalize();
            return Some(WaterSample { height: s.height, normal, flow: s.flow, breaking: s.breaking });
        }
        None
    }

    fn water_at(&self, p: Vec3, t: f32) -> Option<WaterSample> {
        if self.cave(p).is_some() {
            let level = crate::cave::IslandCave::around(self.lay, p)?.water(p)?;
            return Some(WaterSample { height: level, normal: Vec3::Y, flow: Vec2::ZERO, breaking: 0.0 });
        }
        if self.room_floor(p).is_some() {
            return None;
        }
        self.water(p.x, p.z, t)
    }

    fn calm_water(&self, p: Vec3, t: f32) -> Option<f32> {
        let q = Vec2::new(p.x, p.z);
        let sea = self.lay.h(p.x, p.z) < 0.0
            && self.cave(p).is_none()
            && self.room_floor(p).is_none()
            && self.river_at(q).is_none()
            && !self.lake_contains(p.x, p.z)
            && q.distance(v2(self.lay.pool_center)) >= self.lay.pool_radius;
        // the sea's waves are a simulation of their own: only its level counts here
        if sea { Some(0.0) } else { self.water_at(p, t).map(|w| w.height) }
    }
}

// ---------------------------------------------------------------------------
// skateboarding: grind rails, ledges and the plaza skate spot
// ---------------------------------------------------------------------------

/// A box ledge of the skate spot: footprint segment `a`-`b` (xz), half width,
/// ground level and top height (m, world).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ledge {
    pub a: Vec2,
    pub b: Vec2,
    pub hw: f32,
    pub y0: f32,
    pub top: f32,
}

impl Ledge {
    /// Is the xz point over the ledge's footprint?
    pub fn contains(&self, p: Vec2) -> bool {
        let (q, _) = seg_closest(p, self.a, self.b);
        q.distance(p) <= self.hw
    }
}

/// Our own small street spot in the town plaza (the widest sector free of
/// cafes and the church front): a waxed granite ledge, a flat bar and a
/// kicker, plus every grind line on the island ([`grind_rails`]).
#[derive(Clone, Debug)]
pub struct SkateSpot {
    /// Spot centre (ground) and the direction you roll through it (xz).
    pub center: Vec3,
    pub run: Vec2,
    pub ledges: Vec<Ledge>,
    /// Kickers / quarter ramps as curved transitions (the skate rig samples them).
    pub kickers: Vec<foreplay_physics::skate_v2::CurvedTransition>,
    /// Every grindable line on the island: bridge parapets, boardwalk
    /// railings and benches, plaza benches and fountain rim, the spot's
    /// ledge edges and bar.
    pub rails: Vec<foreplay_physics::skate_v2::GrindRail>,
    /// Which part of the island each rail belongs to (diagnostics, HUD).
    pub rail_names: Vec<&'static str>,
    /// What stands there, about the foot of its middle, and where that is.
    pub mesh: Arc<crate::mesh::Mesh>,
    pub stands: bevy_math::Mat4,
}

impl SkateSpot {
    /// Highest skate-spot top at or below `p.y + step` under `p` (ledge tops,
    /// kicker surface), if any.
    pub fn top_at(&self, p: Vec3, step: f32) -> Option<f32> {
        let q = v2(p);
        let mut best: Option<f32> = None;
        for l in &self.ledges {
            if l.contains(q) && l.top <= p.y + step {
                best = Some(best.map_or(l.top, |b: f32| b.max(l.top)));
            }
        }
        for k in &self.kickers {
            if let Some(s) = k.sample(p) {
                if s.height_y <= p.y + step {
                    best = Some(best.map_or(s.height_y, |b: f32| b.max(s.height_y)));
                }
            }
        }
        best
    }

    /// A ledge or the kicker's back wall blocks a board at `p` (feet) moving
    /// at deck height: the solid rises more than `step` above the feet.
    pub fn blocks(&self, p: Vec3, step: f32) -> bool {
        let q = v2(p);
        self.ledges.iter().any(|l| l.contains(q) && l.top > p.y + step && l.y0 < p.y + 1.0)
            || self.kickers.iter().any(|k| k.sample(p).is_some_and(|s| s.height_y > p.y + step) && p.y < k.origin.y + 0.2)
    }
}

/// The island's skateboarding geometry (built once per map).
pub fn skate_spot(lay: &Layout) -> Arc<SkateSpot> {
    lay.collision.skate.get_or_init(|| Arc::new(build_skate_spot(lay))).clone()
}

/// Every grind rail on the island (see [`SkateSpot::rails`]).
pub fn grind_rails(lay: &Layout) -> Vec<foreplay_physics::skate_v2::GrindRail> {
    skate_spot(lay).rails.clone()
}

fn build_skate_spot(lay: &Layout) -> SkateSpot {
    use bevy_math::Mat4;
    use foreplay_physics::skate_v2::{CurvedTransition, GrindRail};
    let mut rails: Vec<GrindRail> = Vec::new();
    let mut names: Vec<&'static str> = Vec::new();
    // bridge parapets: the capsule tops (see build_statics)
    for &(c, yaw, span) in &lay.bridges {
        let along = Quat::from_rotation_y(yaw) * Vec3::Z;
        let side = Vec3::new(along.z, 0.0, -along.x);
        let hl = span * 0.5 + 6.0 - 1.5;
        for sx in [-1.0f32, 1.0] {
            let e = side * (sx * (BRIDGE_HW + 0.2));
            let a = c + e - along * hl;
            let b = c + e + along * hl;
            rails.push(GrindRail::polyline(vec![Vec3::new(a.x, c.y + 0.95, a.z), Vec3::new(b.x, c.y + 0.95, b.z)], 0.3, 0.5));
            names.push("bridge parapet");
        }
    }
    for (pts, r) in crate::harbor::grind_lines(lay) {
        names.push(if pts.len() == 2 && r > 0.1 { "boardwalk bench" } else { "boardwalk railing" });
        rails.push(GrindRail::polyline(pts, r, 0.4));
    }
    for (pts, r) in crate::town::plaza_grind_lines(lay) {
        names.push(if pts.len() > 2 { "fountain rim" } else { "plaza bench" });
        rails.push(GrindRail::polyline(pts, r, 0.45));
    }

    if let Some(park) = lay.skatepark.as_ref() {
        for r in park.rails() {
            rails.push(r);
            names.push("skate park");
        }
    }

    // ---- the spot: widest free plaza sector, between the fountain and the benches
    let pc = lay.town.plaza;
    // the free sector farthest from the cafes (their umbrellas overhang the
    // run-up), rolling away from the nearer cafe
    let cafes = crate::town::plaza_cafe_angles(lay);
    let ang = |a: f32, b: f32| ((a - b + std::f32::consts::PI).rem_euclid(TAU) - std::f32::consts::PI);
    let cafe_gap = |m: f32| cafes.iter().map(|c| ang(m, *c).abs()).fold(f32::MAX, f32::min);
    let (mid, _) = crate::town::plaza_free_sectors(lay).into_iter().max_by(|a, b| cafe_gap(a.0).total_cmp(&cafe_gap(b.0))).unwrap_or((0.0, 1.0));
    let radial = Vec2::new(mid.cos(), mid.sin());
    let mut tang = Vec2::new(-radial.y, radial.x);
    // tang points towards increasing angle; start on the side away from the nearest cafe
    if let Some(near) = cafes.iter().copied().min_by(|a, b| ang(mid, *a).abs().total_cmp(&ang(mid, *b).abs())) {
        if ang(near, mid) < 0.0 {
            // nearest cafe at a smaller angle: the run-up (-tang side) would sit under it
            tang = -tang;
        }
    }
    let o2 = v2(pc) + radial * 7.8;
    let gy = lay.h(o2.x, o2.y).max(pc.y);
    let at = |x: f32, z: f32| o2 + radial * x + tang * z;
    let w3 = |p: Vec2, y: f32| Vec3::new(p.x, y, p.y);
    // its shapes come from the armory; what is ridden is said here
    use foreplay_armory::spot;
    let mut parts = foreplay_armory::BuildingModel::default();
    // (x, z) as in `at`: across the run and along it
    let yaw = tang.x.atan2(tang.y); // local +Z onto the run direction
    let hand = f64::from(Vec2::new(tang.y, -tang.x).dot(radial).signum());
    let place = |x: f32, z: f32| bevy_math::DVec3::new(hand * f64::from(x), 0.0, f64::from(z));
    // ledge: 6.4 m long, 0.5 m wide, 0.42 m high, steel coping on both top edges
    let (lx, lhw, lhl, lh) = (1.7f32, 0.25f32, 3.2f32, 0.42f32);
    parts.append(&spot::ledge(f64::from(lhw) * 2.0, f64::from(lhl) * 2.0, f64::from(lh)), place(lx, 0.0), 0.0);
    for e in [-1.0f32, 1.0] {
        let a = at(lx + e * (lhw - 0.03), -lhl + 0.05);
        let b = at(lx + e * (lhw - 0.03), lhl - 0.05);
        rails.push(GrindRail::polyline(vec![w3(a, gy + lh), w3(b, gy + lh)], 0.06, 0.38));
        names.push("spot ledge");
    }
    let ledges = vec![Ledge { a: at(lx, -lhl), b: at(lx, lhl), hw: lhw, y0: gy, top: gy + lh }];
    // flat bar: 6 m, 0.38 m up, round tube on two legs, in line after the kicker
    let (bx, bz, bhl, bh) = (0.0f32, 6.0f32, 3.0f32, 0.38f32);
    let ba = w3(at(bx, bz - bhl), gy + bh);
    let bb = w3(at(bx, bz + bhl), gy + bh);
    parts.append(&spot::flat_bar(f64::from(bhl) * 2.0, f64::from(bh) + 0.03, 0.03), place(bx, bz), 0.0);
    rails.push(GrindRail::polyline(vec![ba, bb], 0.04, 0.32));
    names.push("spot flat bar");
    // kicker: plywood curve (r 2.6 m, 0.5 rad) facing along the run, 7 m before the bar
    let (kx, kz) = (0.0f32, -7.0f32);
    let run3 = Vec3::new(tang.x, 0.0, tang.y);
    let kick = CurvedTransition { origin: w3(at(kx, kz), gy), run_dir: run3, radius: 2.6, half_width: 0.65, max_angle_rad: 0.5, is_spine_face: false };
    parts.append(&spot::kicker(2.6, 0.5, 0.65), place(kx, kz), 0.0);
    let mesh = Arc::new(crate::play::combat::guns::lit(parts));
    let stands = Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), w3(o2, gy));
    SkateSpot { center: w3(o2, gy), run: tang, ledges, kickers: vec![kick], rails, rail_names: names, mesh, stands }
}

/// The island layout shared by every play-mode test (built once).
#[cfg(test)]
pub(crate) fn test_layout() -> &'static Layout {
    static L: OnceLock<Layout> = OnceLock::new();
    L.get_or_init(Layout::new)
}

#[cfg(test)]
mod tests;
