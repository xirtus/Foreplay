//! The designed island: coastline, terrain, escarpment, lake, falls, river,
//! road network, the radial hill town, the radial harbour and the tunnel ring.
//!
//! Everything is deterministic. The terrain is baked once into a 1 m grid
//! (`Grid`) so every query (`height`, `masks`) is a cheap bilinear lookup.
//!
//! Axes: +X east, -Z north, +Y up, metres, sea level y = 0.

mod fields;
pub(crate) use fields::Field;

use crate::noise::{fbm, lerp, ridged, smoothstep};
use bevy_math::{Vec2, Vec3};

/// Baked world extent (metres) on X and Z.
pub const EXT_X: f32 = 820.0;
pub const EXT_Z: f32 = 700.0;
/// Baked grid spacing (metres).
pub const CELL: f32 = 1.0;

/// Island ellipse radii (metres).
pub const RX: f32 = 560.0;
pub const RZ: f32 = 400.0;

pub const LAKE_LEVEL: f32 = 49.0;
pub const POOL_LEVEL: f32 = 6.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoadKind {
    /// Two-lane asphalt with markings (mesh ribbon).
    Asphalt,
    /// Narrow asphalt, no centre line.
    Lane,
    /// Cobbled town street (painted into terrain, no mesh).
    Cobble,
    /// Dirt / sand footpath (painted into terrain).
    Dirt,
}

#[derive(Clone, Debug)]
pub struct Road {
    /// Centre line with road-surface heights (y).
    pub pts: Vec<Vec3>,
    pub width: f32,
    pub kind: RoadKind,
    pub closed: bool,
}

/// A house lot: footprint centre on the ground, facing direction (yaw, the
/// front door looks along +Z rotated by yaw), width along the street, depth.
#[derive(Clone, Copy, Debug)]
pub struct Lot {
    pub center: Vec3,
    pub yaw: f32,
    pub width: f32,
    pub depth: f32,
    pub floors: u32,
    pub seed: u64,
}

/// The walled hill town (NW plateau). Streets radiate from the plaza and are
/// crossed by concentric ring lanes; the wall runs along `wall`.
#[derive(Clone, Debug)]
pub struct Town {
    pub plaza: Vec3,
    pub plaza_radius: f32,
    pub radius: f32,
    /// Radial streets, each from the plaza edge outward (xz + ground y).
    pub radials: Vec<Vec<Vec3>>,
    /// Concentric ring lanes (closed loops).
    pub rings: Vec<Vec<Vec3>>,
    /// Closed wall polyline (ground heights), slightly inside `radius`.
    pub wall: Vec<Vec3>,
    /// Gate positions on the wall (where a radial street leaves the town).
    pub gates: Vec<Vec3>,
    /// Church footprint centre and yaw (front faces the plaza).
    pub church: Vec3,
    pub church_yaw: f32,
}

/// The timber harbour (SE bay): a boardwalk arc around the bay, piers
/// radiating into the bay towards `bay_center`, houses in arcs behind.
#[derive(Clone, Debug)]
pub struct Harbor {
    pub bay_center: Vec3,
    /// Boardwalk centre line along the shore (deck height y).
    pub boardwalk: Vec<Vec3>,
    /// Piers: (shore end, sea end), deck height y.
    pub piers: Vec<(Vec3, Vec3)>,
    /// Village plaza (market square) behind the boardwalk.
    pub plaza: Vec3,
}

/// The underwater glass tunnel ring.
#[derive(Clone, Debug)]
pub struct Tunnel {
    pub center: Vec2,
    pub rx: f32,
    pub rz: f32,
    /// Tube axis height.
    pub y: f32,
    /// Tube radius (outer glass).
    pub radius: f32,
    /// Observation domes on the ring (centre of dome floor).
    pub domes: Vec<Vec3>,
    pub dome_radius: f32,
    /// Spur tube from the ring to the island (axis points).
    pub spur: Vec<Vec3>,
}

impl Tunnel {
    /// Axis point at ring angle `t` (radians, 0 = east, pi/2 = south).
    pub fn point(&self, t: f32) -> Vec3 {
        Vec3::new(self.center.x + self.rx * t.cos(), self.y, self.center.y + self.rz * t.sin())
    }
    /// Unit tangent at angle `t`.
    pub fn tangent(&self, t: f32) -> Vec3 {
        Vec3::new(-self.rx * t.sin(), 0.0, self.rz * t.cos()).normalize()
    }
}

#[derive(Clone, Debug)]
pub struct Waterfall {
    /// Lip centre (top of the fall, water surface).
    pub lip: Vec3,
    pub width: f32,
    /// Foot of the fall (pool surface).
    pub foot: Vec3,
}

/// Width of the paved promenade behind the harbour quay's 2 m landward half
/// (`harbor.rs` paves it; the terrain is levelled under it here).
pub const QUAY_PROMENADE: f32 = 8.0;

/// Height (m over the water) of a natural bank `d` metres from where the water's edge is planned:
/// it comes out of the water as a slope 2 to 6 m wide, never the same twice, to a shoulder about
/// 1 m high, and goes on from there with `slope`.
fn bank_rise(p: Vec2, d: f32, slope: f32) -> f32 {
    let wide = 3.8 + 3.4 * fbm(p * 0.045, 2, 8801).clamp(-0.6, 0.6);
    let d = d.max(0.0) + 0.9 * fbm(p * 0.22, 2, 8802) * smoothstep(0.0, 1.5, d);
    -0.12 + 1.1 * smoothstep(0.0, wide, d) + 0.10 * fbm(p * 0.6, 2, 8803) * smoothstep(0.3, 1.5, d) + (d - wide).max(0.0) * slope
}

/// No inland water near ([`Layout::over_water`]).
pub const FAR_FROM_WATER: f32 = 50.0;

/// Painted terrain masks, each 0..1.
#[derive(Clone, Copy, Debug, Default)]
pub struct Masks {
    /// Under an asphalt ribbon (incl. 1 m shoulder).
    pub road: f32,
    /// Cobbles / paving (town streets, plazas, quay).
    pub paved: f32,
    /// Bare dirt / sand path / trampled ground.
    pub dirt: f32,
    /// Forest floor (under canopy).
    pub forest: f32,
    /// No vegetation here (buildings, water, roads).
    pub clear: f32,
}

/// A baked scalar grid over the world extent.
#[derive(Clone, Debug)]
pub struct Grid<T: Copy> {
    pub nx: usize,
    pub nz: usize,
    pub data: Vec<T>,
    half_extent: Vec2,
    cell: f32,
}

impl<T: Copy + Default> Grid<T> {
    fn with_spacing(nx: usize, nz: usize, cell: f32) -> Self {
        let half_extent = Vec2::new((nx - 1) as f32, (nz - 1) as f32) * (cell * 0.5);
        Self { nx, nz, data: vec![T::default(); nx * nz], half_extent, cell }
    }
    #[inline]
    pub fn idx(&self, i: usize, j: usize) -> usize {
        j * self.nx + i
    }
    #[inline]
    pub fn world(&self, i: usize, j: usize) -> Vec2 {
        Vec2::new(i as f32, j as f32) * self.cell - self.half_extent
    }
}

impl Grid<f32> {
    pub(crate) fn geometry(&self) -> [f32; 3] {
        [self.half_extent.x, self.half_extent.y, self.cell]
    }

    pub(crate) fn contains(&self, point: Vec2) -> bool {
        point.abs().cmple(self.half_extent).all()
    }

    pub fn sample(&self, x: f32, z: f32) -> f32 {
        let fx = ((x + self.half_extent.x) / self.cell).clamp(0.0, (self.nx - 1) as f32 - 0.001);
        let fz = ((z + self.half_extent.y) / self.cell).clamp(0.0, (self.nz - 1) as f32 - 0.001);
        let (i, j) = (fx as usize, fz as usize);
        let (tx, tz) = (fx - i as f32, fz - j as f32);
        let a = self.data[self.idx(i, j)];
        let b = self.data[self.idx(i + 1, j)];
        let c = self.data[self.idx(i, j + 1)];
        let d = self.data[self.idx(i + 1, j + 1)];
        lerp(lerp(a, b, tx), lerp(c, d, tx), tz)
    }
}

pub struct Layout {
    /// Runtime data belongs to this finished map, even with several hosts in a process.
    pub(crate) collision: std::sync::Arc<crate::play::world::Collision>,
    pub(crate) caves: [std::sync::OnceLock<std::sync::Arc<crate::cave::IslandCave>>; 2],
    /// Exact collision readback from this scene's untransformed harbour mesh and site revision.
    pub(crate) harbor_volumes: std::sync::OnceLock<(u64, crate::harbor::Volumes)>,
    /// Optional local offline-fitted PBR replacement for the natural rock layer.
    pub(crate) fitted_rock: Option<std::path::PathBuf>,
    /// Photometric references used by the Kotor film stage.
    pub(crate) film_materials: Option<std::path::PathBuf>,
    /// Tiered boulder cascade + fused lips under the falls.
    pub cascade: crate::cascade::Cascade,
    pub height: Grid<f32>,
    /// rgba = road, paved, dirt, forest (0..1); `clear` grid separately.
    pub masks: Grid<[f32; 4]>,
    pub clear: Grid<f32>,
    /// Tree, grass and debris suitability plus generated land share. Only
    /// trail-island owns this grid. Keep it through late forest repaints.
    pub(crate) ecology: Vec<[u8; 4]>,
    pub roads: Vec<Road>,
    pub town: Town,
    pub harbor: Harbor,
    pub tunnel: Tunnel,
    pub falls: Vec<Waterfall>,
    /// River centre line, y = water surface, from the plunge pool to the sea.
    pub river: Vec<Vec3>,
    pub river_width: Vec<f32>,
    pub lake_center: Vec3,
    pub pool_center: Vec3,
    pub pool_radius: f32,
    /// Blast door: centre of the door at ground, and the outward facing yaw.
    pub bunker_door: Vec3,
    pub bunker_yaw: f32,
    pub lookout: Vec3,
    pub spire: Vec3,
    /// SW surf beach: centre of the beach on the waterline and the seaward direction.
    pub surf_beach: Vec3,
    pub surf_dir: Vec2,
    /// Offshore sea stacks (base centre at sea floor, top height, radius).
    pub sea_stacks: Vec<(Vec3, f32, f32)>,
    /// Stone bridges where roads cross the river: (centre, yaw along road, span).
    pub bridges: Vec<(Vec3, f32, f32)>,
    /// High-detail escarpment rock draped over the cliff band (see `cliff.rs`).
    pub cliff: crate::cliff::Cliff,
    /// The shallow ford across the river (see [`Layout::carve_ford`]).
    pub ford: Option<Ford>,
    /// Rock-crawl trail at the cliff foot: centre line and its rocks
    /// (domed boulders and slab ledges, also the ford's rock-step exit).
    pub crawl_trail: Vec<Vec3>,
    pub crawl_rocks: Vec<CrawlRock>,
    /// Where the cave opens in the hillside (`cave.rs`).
    pub cave: crate::cave::Site,
    /// The two mouths of the mine through a hill; only Trail Island has one (`cave/mine.rs`).
    pub mine: Option<[crate::cave::Site; 2]>,
    /// Bike trails of the TerrainForge land, on the ground (`wild.rs`); empty on Fernbank Island.
    pub trails: Vec<Vec<Vec3>>,
    /// Ledges to climb on its walls (`ledge.rs`).
    pub shelves: Vec<crate::ledge::Shelf>,
    /// The skate park in the meadow (`skatepark.rs`).
    pub skatepark: Option<std::sync::Arc<crate::skatepark::Ground>>,
    /// The soccer pitch beside it (`grounds.rs`); only Fernbank Island has one.
    pub pitch: Option<crate::grounds::Field>,
    /// The ice rink, likewise.
    pub rink: Option<crate::grounds::Field>,
    /// The same on asphalt, for wheels.
    pub court: Option<crate::grounds::Field>,
    /// The line round the coast (`railway.rs`); only Trail Island has one.
    pub railway: Option<std::sync::Arc<crate::railway::Railway>>,
    /// The small hospital of the harbour town.
    pub clinic: Option<crate::clinic::Clinic>,
}

/// A shallow river crossing: one reach where the bed rises to a gravel bar
/// 0.3-0.6 m under the surface, with ramps cut through both banks.
#[derive(Clone, Debug, PartialEq)]
pub struct Ford {
    /// Centre of the crossing, y = water surface.
    pub centre: Vec3,
    /// Unit crossing direction (xz), west bank -> east bank.
    pub across: Vec2,
    /// Unit flow direction (xz).
    pub downstream: Vec2,
    /// Half width of the river here (m).
    pub river_half: f32,
    /// Half length of the shallow reach along the flow (m).
    pub reach: f32,
    /// Water depth over the bar at the crossing line (m).
    pub depth: f32,
    /// Track centre line (y on the ground) from the lane to beyond the exit.
    pub track: Vec<Vec3>,
}

impl Ford {
    /// Signed coordinates of `p` in the ford frame: (across, along).
    #[must_use]
    pub fn local(&self, p: Vec2) -> Vec2 {
        let d = p - Vec2::new(self.centre.x, self.centre.z);
        Vec2::new(d.dot(self.across), d.dot(Vec2::new(-self.across.y, self.across.x)))
    }

    /// Wheel ruts in the bar and the ramps: depth (m) at `p`, 0 off the track.
    #[must_use]
    pub fn rut(&self, p: Vec2) -> f32 {
        let l = self.local(p);
        if l.x.abs() > self.river_half + 18.0 || l.y.abs() > 2.6 {
            return 0.0;
        }
        let groove = |c: f32| (1.0 - ((l.y - c).abs() / 0.32).min(1.0)).powi(2);
        0.07 * (groove(-0.85) + groove(0.85))
    }
}

/// One rock of the crawl trail / ford exit: placed on the ground at `pos`,
/// `scale` of the boulder prototype, `slab` = flat ledge rock, `ledge` =
/// height of a flat rock-step top above `pos.y` (a walkable solid with a
/// vertical face), if it is one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrawlRock {
    pub pos: Vec3,
    pub yaw: f32,
    pub scale: Vec3,
    pub slab: bool,
    pub ledge: Option<f32>,
}

// ----------------------------------------------------------------------------
// Analytic shape functions (before road carving)
// ----------------------------------------------------------------------------

/// Coastline radius factor for ellipse-normalised polar angle `a`.
fn coast_factor(a: f32) -> f32 {
    let mut c = 1.0
        + 0.045 * (2.0 * a + 0.7).cos()
        + 0.035 * (3.0 * a + 2.1).cos()
        + 0.025 * (5.0 * a + 0.3).cos()
        + 0.012 * (9.0 * a + 1.7).cos();
    // SE harbour bay (a ~ 0.80), SW surf bay (a ~ 2.30), S river cove (a ~ 1.62)
    let dent = |c0: f32, w: f32, d: f32| {
        let mut da = (a - c0).rem_euclid(std::f32::consts::TAU);
        if da > std::f32::consts::PI {
            da -= std::f32::consts::TAU;
        }
        d * (-(da * da) / (w * w)).exp()
    };
    c -= dent(0.80, 0.19, 0.22);
    c -= dent(2.30, 0.32, 0.09);
    c -= dent(1.60, 0.07, 0.05);
    // NE headland, W headland
    c += dent(-0.75, 0.22, 0.05);
    c += dent(3.25, 0.15, 0.04);
    c
}

/// Signed inland coordinate: 0 on the coast, >0 inland (1 at centre), <0 at sea.
pub fn coast_s(x: f32, z: f32) -> f32 {
    let nx = x / RX;
    let nz = z / RZ;
    let a = nz.atan2(nx);
    let rn = (nx * nx + nz * nz).sqrt();
    let wobble = fbm(Vec2::new(x, z) * 0.012, 4, 17) * 0.035;
    1.0 - rn / (coast_factor(a) + wobble)
}

/// Escarpment centre line (z of the cliff) at a given x.
pub(crate) fn cliff_z(x: f32) -> f32 {
    -20.0 + 25.0 * (x * 0.006 + 0.5).sin() + fbm(Vec2::new(x * 0.004, 3.0), 3, 5) * 10.0
}

/// Half width of the escarpment band: a sheer cliff in the middle, a long
/// slope in the east (switchbacks) and a gentle ramp in the west.
pub(crate) fn cliff_halfwidth(x: f32) -> f32 {
    3.5 + 46.0 * smoothstep(250.0, 370.0, x) + 30.0 * smoothstep(-330.0, -460.0, x)
}

/// Plateau shape north of the escarpment.
fn plateau_height(x: f32, z: f32, s: f32) -> f32 {
    let p = Vec2::new(x, z);
    let mut h = 50.0 + fbm(p * 0.006, 4, 31) * 5.0;
    // descends to the north coast
    h -= 34.0 * smoothstep(0.32, 0.0, s);
    // lower in the far west so the west ramp is gentle
    h -= 22.0 * smoothstep(-260.0, -470.0, x);
    // NE lookout hill
    let d_ne = p.distance(Vec2::new(300.0, -190.0));
    h += 42.0 * (-(d_ne * d_ne) / (2.0 * 95.0 * 95.0)).exp();
    // NW town hill (flattish top)
    let d_town = p.distance(Vec2::new(-285.0, -150.0));
    h += 14.0 * smoothstep(150.0, 60.0, d_town);
    // pines ridge between lake and town
    h += 8.0 * ridged(p * 0.008, 3, 44) * smoothstep(0.1, 0.3, s);
    h
}

fn lowland_height(x: f32, z: f32, s: f32) -> f32 {
    let p = Vec2::new(x, z);
    let rolling = fbm(p * 0.008, 5, 7) * 6.0 + ridged(p * 0.004, 3, 9) * 6.0;
    // beach profile: 0..1.6 m across the first ~25 m, then up into the lowland
    let beach = 1.6 * smoothstep(0.0, 0.05, s);
    let inland = 12.0 * smoothstep(0.03, 0.45, s);
    beach + inland + rolling * smoothstep(0.03, 0.2, s)
}

fn sea_height(x: f32, z: f32, s: f32) -> f32 {
    let p = Vec2::new(x, z);
    let off = -s; // > 0 at sea
    // gentle sandy lagoon shelf, then the reef drop-off into deep blue
    let mut h = -0.35 - 7.0 * smoothstep(0.0, 0.30, off) - 36.0 * smoothstep(0.34, 0.66, off);
    // sand ripples and bommies
    h += fbm(p * 0.05, 3, 61) * 0.5 + (ridged(p * 0.02, 3, 63) - 0.45).max(0.0) * 6.0 * smoothstep(0.02, 0.1, off);
    h
}

/// Rocky sea-cliff coast mask by angle (1 = rocky headland, 0 = beach).
fn rocky_coast(x: f32, z: f32) -> f32 {
    let a = (z / RZ).atan2(x / RX);
    let n = fbm(Vec2::new(a.cos(), a.sin()) * 2.3, 3, 77) * 0.6 + 0.5;
    // keep the surf bay, harbour bay and river cove sandy
    let beachy = |c0: f32, w: f32| {
        let mut da = (a - c0).rem_euclid(std::f32::consts::TAU);
        if da > std::f32::consts::PI {
            da -= std::f32::consts::TAU;
        }
        (-(da * da) / (w * w)).exp()
    };
    let keep = beachy(2.30, 0.4).max(beachy(0.80, 0.3)).max(beachy(1.60, 0.25));
    (smoothstep(0.55, 0.75, n) * (1.0 - keep)).clamp(0.0, 1.0)
}

/// Raw terrain before roads/features.
fn base_height(x: f32, z: f32, s: f32) -> f32 {
    // Below both cliff bands the old blend was lerp(sea, sea, 0).
    if s <= -0.03 {
        return sea_height(x, z, s);
    }
    let land = lowland_height(x, z, s);
    let sea = sea_height(x, z, s);
    let mut h = if s >= 0.0 { land } else { sea };
    // blend the waterline smoothly
    h = lerp(sea, h, smoothstep(-0.015, 0.01, s));

    // rocky sea cliffs on headlands
    let rk = rocky_coast(x, z);
    if rk > 0.0 && s > -0.03 {
        let cliff = 9.0 * smoothstep(-0.01, 0.025, s) + ridged(Vec2::new(x, z) * 0.03, 3, 91) * 4.0;
        h = h.max(lerp(h, cliff + land * 0.5, rk * smoothstep(-0.03, 0.0, s)));
    }

    // escarpment: plateau north of the cliff line
    let w = cliff_halfwidth(x);
    // spurs and gullies: down a sheer face they run straight, on the long slopes at both ends
    // they wander and branch
    let long = smoothstep(3.5, 22.0, w);
    let spurs = |p: Vec2| (ridged(p, 3, 13) - 0.5) * 10.0;
    let wander = Vec2::new(x + fbm(Vec2::new(x, z) * 0.021, 3, 15) * 26.0, z);
    let zc = cliff_z(x) + lerp(spurs(Vec2::new(x * 0.04, 1.0)), spurs(Vec2::new(wander.x * 0.034, 1.0 + z * 0.017)) * 1.7, long);
    let q = smoothstep(w, -w, z - zc);
    if q > 0.0 && s > -0.02 {
        let ph = plateau_height(x, z, s).max(land);
        let coast_fade = smoothstep(-0.02, 0.06, s);
        h = lerp(h, ph, q * coast_fade);
    }
    h
}

// ----------------------------------------------------------------------------
// Layout construction
// ----------------------------------------------------------------------------

fn polyline_resample(pts: &[Vec2], step: f32, closed: bool) -> Vec<Vec2> {
    let mut out = Vec::new();
    let n = pts.len();
    let segs = if closed { n } else { n - 1 };
    // Catmull-Rom through the control points
    let get = |i: isize| -> Vec2 {
        if closed {
            pts[i.rem_euclid(n as isize) as usize]
        } else {
            pts[i.clamp(0, n as isize - 1) as usize]
        }
    };
    for s in 0..segs {
        let (p0, p1, p2, p3) = (get(s as isize - 1), get(s as isize), get(s as isize + 1), get(s as isize + 2));
        let len = p1.distance(p2);
        let k = (len / step).ceil().max(1.0) as usize;
        for t in 0..k {
            let t = t as f32 / k as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let p = 0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
            out.push(p);
        }
    }
    if !closed {
        out.push(*pts.last().unwrap());
    }
    out
}

/// Rounds the corners of a road until it turns nowhere tighter than about `radius` metres. The
/// rest of the line stays as it is.
fn ease_corners(pts: &mut Vec<Vec3>, closed: bool, radius: f32) {
    let flat = |a: Vec3, b: Vec3| Vec2::new(b.x - a.x, b.z - a.z);
    pts.dedup_by(|b, a| flat(*a, *b).length() < 0.8);
    if closed && pts.len() > 3 && flat(pts[0], pts[pts.len() - 1]).length() < 0.8 {
        pts.pop();
    }
    for _ in 0..400 {
        let n = pts.len();
        let tight: Vec<bool> = (0..n)
            .map(|i| {
                if !closed && (i == 0 || i + 1 == n) {
                    return false;
                }
                let (u, v) = (flat(pts[(i + n - 1) % n], pts[i]), flat(pts[i], pts[(i + 1) % n]));
                u.angle_to(v).abs() * radius > 0.5 * (u.length() + v.length())
            })
            .collect();
        if !tight.contains(&true) {
            break;
        }
        let near = |i: usize| (0..5).any(|k| tight[(i + n + k - 2) % n]);
        let mut next = Vec::with_capacity(n + 8);
        for i in 0..n {
            let (a, b) = (pts[(i + n - 1) % n], pts[(i + 1) % n]);
            let fixed = !closed && (i == 0 || i + 1 == n);
            next.push(if near(i) && !fixed { pts[i].lerp((a + b) * 0.5, 0.5) } else { pts[i] });
            // short pieces can follow a curve
            if near(i) && near((i + 1) % n) && (closed || i + 1 < n) && flat(pts[i], b).length() > 4.0 {
                next.push((pts[i] + b) * 0.5);
            }
        }
        *pts = next;
    }
}

/// Distance from p to segment ab, and the parameter t.
fn seg_dist(p: Vec2, a: Vec2, b: Vec2) -> (f32, f32) {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
    ((a + ab * t).distance(p), t)
}

/// The place nearest to `p` on these pieces of a road: how far, and how high.
pub(crate) fn nearest_of(pieces: impl Iterator<Item = (Vec3, Vec3)>, p: Vec2) -> (f32, f32) {
    let mut best = (f32::MAX, 0.0);
    for (a, b) in pieces {
        let (d, t) = seg_dist(p, Vec2::new(a.x, a.z), Vec2::new(b.x, b.z));
        if d < best.0 {
            best = (d, lerp(a.y, b.y, t));
        }
    }
    best
}

fn nearest_on(line: &[Vec3], closed: bool, p: Vec2) -> (f32, f32) {
    let n = line.len();
    nearest_of((0..if closed { n } else { n - 1 }).map(|k| (line[k], line[(k + 1) % n])), p)
}

/// How far from a road's edge a lane that opens into it begins to take its height (m).
pub(crate) const MOUTH: f32 = 9.0;

/// The height of the road next to `p`, and how much a lane that opens into it is drawn to that
/// height there: wholly at the edge of the road, which is `half` wide each way.
pub(crate) fn mouth_pull(road: &[Vec3], closed: bool, half: f32, p: Vec2) -> (f32, f32) {
    pull(nearest_on(road, closed, p), half)
}

/// [`mouth_pull`] of a road whose nearest place is that far, and that high.
pub(crate) fn pull((d, y): (f32, f32), half: f32) -> (f32, f32) {
    (y, 1.0 - smoothstep(0.0, MOUTH, d - half))
}

fn blend_density(site: Option<&[u8; 4]>, layer: usize, authored: f32) -> f32 {
    let Some(site) = site else { return authored };
    let local = f32::from(site[layer]) / 255.0;
    let share = f32::from(site[3]) / 255.0;
    authored + share * (local - authored)
}

impl Layout {
    /// Empty renderer grids and neutral metadata for a separately authored level.
    pub(crate) fn blank() -> Self {
        let nx = (2.0 * EXT_X / CELL) as usize + 1;
        let nz = (2.0 * EXT_Z / CELL) as usize + 1;
        Self::with_grid(nx, nz, CELL)
    }

    pub(crate) fn with_grid(nx: usize, nz: usize, cell: f32) -> Self {
        let height = Grid::with_spacing(nx, nz, cell);
        let masks = Grid::with_spacing(nx, nz, cell);
        let clear = Grid::with_spacing(nx, nz, cell);

        let tunnel = Tunnel {
            center: Vec2::new(0.0, 15.0),
            rx: RX * 1.24,
            rz: RZ * 1.30,
            y: -6.2,
            radius: 3.4,
            domes: Vec::new(),
            dome_radius: 15.0,
            spur: Vec::new(),
        };

        Self {
            collision: Default::default(),
            caves: Default::default(),
            harbor_volumes: std::sync::OnceLock::new(),
            fitted_rock: None,
            film_materials: None,
            height,
            masks,
            clear,
            ecology: Vec::new(),
            roads: Vec::new(),
            town: Town {
                plaza: Vec3::ZERO,
                plaza_radius: 18.0,
                radius: 100.0,
                radials: Vec::new(),
                rings: Vec::new(),
                wall: Vec::new(),
                gates: Vec::new(),
                church: Vec3::ZERO,
                church_yaw: 0.0,
            },
            harbor: Harbor { bay_center: Vec3::ZERO, boardwalk: Vec::new(), piers: Vec::new(), plaza: Vec3::ZERO },
            tunnel,
            falls: Vec::new(),
            river: Vec::new(),
            river_width: Vec::new(),
            lake_center: Vec3::new(20.0, LAKE_LEVEL, -112.0),
            pool_center: Vec3::ZERO,
            pool_radius: 32.0,
            bunker_door: Vec3::ZERO,
            bunker_yaw: 0.0,
            lookout: Vec3::ZERO,
            spire: Vec3::ZERO,
            surf_beach: Vec3::ZERO,
            surf_dir: Vec2::ZERO,
            sea_stacks: Vec::new(),
            bridges: Vec::new(),
            cliff: Default::default(),
            cascade: Default::default(),
            ford: None,
            crawl_trail: Vec::new(),
            crawl_rocks: Vec::new(),
            cave: crate::cave::SITE,
            mine: None,
            trails: Vec::new(),
            shelves: Vec::new(),
            skatepark: None,
            pitch: None,
            rink: None,
            court: None,
            railway: None,
            clinic: None,
        }
    }

    pub fn new() -> Self {
        Self::new_while(&|| true).expect("unconditional island layout")
    }

    pub(crate) fn new_while(wanted: &(dyn Fn() -> bool + Sync)) -> Option<Self> {
        let (mut lay, fields) = Self::bare_with_fields(wanted)?;
        wanted().then_some(())?;
        lay.build_skatepark(&fields);
        lay.build_pitch();
        lay.build_rink();
        crate::sea_door::SeaDoor::form(&mut lay);
        lay.build_court();
        Some(lay)
    }

    /// The island before the skate park, for land that grows on it first.
    #[cfg(test)]
    pub(crate) fn bare() -> Self {
        Self::bare_with_fields(&|| true).expect("unconditional island layout").0
    }

    fn bare_with_fields(wanted: &(dyn Fn() -> bool + Sync)) -> Option<(Self, Vec<Field>)> {
        Self::with_earthworks(wanted, |lay, _| {
            lay.cliff = crate::cliff::Cliff::build(lay);
            Some(())
        })
    }

    /// The falls settle against the authored height field, before the clinic
    /// and TerrainForge change the ground. They do not consume later dirt
    /// roads or cliffs. Each branch builds its final escarpment exactly once.
    pub(crate) fn with_earthworks(
        wanted: &(dyn Fn() -> bool + Sync),
        earthworks: impl FnOnce(&mut Self, &[Field]) -> Option<()>,
    ) -> Option<(Self, Vec<Field>)> {
        wanted().then_some(())?;
        let mut lay = Self::blank();
        let fields = lay.analytic_terrain();
        wanted().then_some(())?;
        lay.carve_lake_falls_river();
        lay.build_town();
        lay.build_harbor();
        wanted().then_some(())?;
        lay.build_roads();
        lay.recarve_river();
        lay.carve_ford();
        lay.build_crawl_trail();
        lay.build_tunnel_features();
        lay.place_landmarks();
        lay.paint_greek_village();
        lay.clear_cave_mouth(crate::cave::SITE);
        wanted().then_some(())?;
        lay.paint_forest(&fields);
        wanted().then_some(())?;
        let mut cas = std::mem::take(&mut lay.cascade);
        // Snapshot just the scalar grid. Nothing else in the layout needs
        // copying and the worker can free this grid as soon as it finishes.
        let bed = lay.height.clone();
        lay.cascade = std::thread::scope(|scope| {
            let falls = std::thread::Builder::new().name("island-waterfall".into())
                .stack_size(4 << 20).spawn_scoped(scope, move || {
                    cas.finish_while(&|x, z| bed.sample(x, z), wanted).then_some(cas)
                }).expect("waterfall worker");
            lay.clinic = crate::clinic::Clinic::form(&mut lay);
            let land = if wanted() { earthworks(&mut lay, &fields) } else { None };
            // Join both paths before returning, even on a close during the land cook.
            let cascade = falls.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
            land.and(cascade)
        })?;
        wanted().then_some((lay, fields))
    }

    pub fn h(&self, x: f32, z: f32) -> f32 {
        self.height.sample(x, z)
    }

    pub fn normal(&self, x: f32, z: f32) -> Vec3 {
        let e = 1.0;
        let dx = self.h(x + e, z) - self.h(x - e, z);
        let dz = self.h(x, z + e) - self.h(x, z - e);
        Vec3::new(-dx, 2.0 * e, -dz).normalize()
    }

    /// Blend authored placement with the cooked biome away from settlements.
    pub(crate) fn site_density(&self, p: Vec2, layer: usize, authored: f32) -> f32 {
        if self.ecology.is_empty() { return authored; }
        let i = ((p.x + EXT_X) / CELL).round().clamp(0.0, (self.masks.nx - 1) as f32) as usize;
        let j = ((p.y + EXT_Z) / CELL).round().clamp(0.0, (self.masks.nz - 1) as f32) as usize;
        blend_density(self.ecology.get(self.masks.idx(i, j)), layer, authored)
    }

    pub fn masks(&self, x: f32, z: f32) -> Masks {
        let fx = ((x + EXT_X) / CELL).round().clamp(0.0, (self.masks.nx - 1) as f32) as usize;
        let fz = ((z + EXT_Z) / CELL).round().clamp(0.0, (self.masks.nz - 1) as f32) as usize;
        let m = self.masks.data[self.masks.idx(fx, fz)];
        Masks { road: m[0], paved: m[1], dirt: m[2], forest: m[3], clear: self.clear.data[self.clear.idx(fx, fz)] }
    }

    /// Coast coordinate (see [`coast_s`]).
    pub fn coast(&self, x: f32, z: f32) -> f32 {
        coast_s(x, z)
    }

    /// Escarpment z at x (for placing cliff dressing).
    pub fn cliff_line(&self, x: f32) -> f32 {
        cliff_z(x)
    }

    /// Slope in degrees.
    pub fn slope_deg(&self, x: f32, z: f32) -> f32 {
        self.normal(x, z).y.clamp(-1.0, 1.0).acos().to_degrees()
    }

    // ---------------------------------------------------------------- editing

    /// Apply `f(old_height, world_xz) -> new_height` inside a box.
    pub(crate) fn edit(&mut self, lo: Vec2, hi: Vec2, mut f: impl FnMut(f32, Vec2) -> f32) {
        let g = &mut self.height;
        let i0 = (((lo.x + EXT_X) / CELL).floor().max(0.0)) as usize;
        let i1 = (((hi.x + EXT_X) / CELL).ceil() as usize).min(g.nx - 1);
        let j0 = (((lo.y + EXT_Z) / CELL).floor().max(0.0)) as usize;
        let j1 = (((hi.y + EXT_Z) / CELL).ceil() as usize).min(g.nz - 1);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let w = g.world(i, j);
                let k = g.idx(i, j);
                g.data[k] = f(g.data[k], w);
            }
        }
    }

    pub(crate) fn paint(&mut self, lo: Vec2, hi: Vec2, mut f: impl FnMut(&mut [f32; 4], &mut f32, Vec2)) {
        let nx = self.masks.nx;
        let nz = self.masks.nz;
        let i0 = (((lo.x + EXT_X) / CELL).floor().max(0.0)) as usize;
        let i1 = (((hi.x + EXT_X) / CELL).ceil() as usize).min(nx - 1);
        let j0 = (((lo.y + EXT_Z) / CELL).floor().max(0.0)) as usize;
        let j1 = (((hi.y + EXT_Z) / CELL).ceil() as usize).min(nz - 1);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let w = self.masks.world(i, j);
                let k = j * nx + i;
                let (m, c) = (&mut self.masks.data[k], &mut self.clear.data[k]);
                f(m, c, w);
            }
        }
    }

    /// Carve / fill the terrain along a 3D centre line so the ground meets
    /// `pts.y - depth` across `half` metres, blending over `shoulder` metres.
    fn carve_path(&mut self, pts: &[Vec3], half: f32, shoulder: f32, depth: f32, closed: bool) {
        let n = pts.len();
        let segs = if closed { n } else { n - 1 };
        let r = half + shoulder;
        // of all the pieces that reach a place only the nearest shapes it: its neighbours reach it
        // too, with the heights of their own ends
        let mut near: std::collections::HashMap<(usize, usize), (f32, f32)> = Default::default();
        for s in 0..segs {
            let (a, b) = (pts[s], pts[(s + 1) % n]);
            let (a2, b2) = (Vec2::new(a.x, a.z), Vec2::new(b.x, b.z));
            let (lo, hi) = (a2.min(b2) - Vec2::splat(r), a2.max(b2) + Vec2::splat(r));
            let cell = |v: f32, ext: f32, n: usize| (((v + ext) / CELL).max(0.0) as usize).min(n - 1);
            let g = &self.height;
            for j in cell(lo.y, EXT_Z, g.nz)..=cell(hi.y + CELL, EXT_Z, g.nz) {
                for i in cell(lo.x, EXT_X, g.nx)..=cell(hi.x + CELL, EXT_X, g.nx) {
                    let (d, t) = seg_dist(g.world(i, j), a2, b2);
                    let best = near.entry((i, j)).or_insert((f32::MAX, 0.0));
                    if d <= r && d < best.0 {
                        *best = (d, lerp(a.y, b.y, t) - depth);
                    }
                }
            }
        }
        for ((i, j), (d, target)) in near {
            if d <= r {
                let k = self.height.idx(i, j);
                self.height.data[k] = lerp(self.height.data[k], target, 1.0 - smoothstep(half, r, d));
            }
        }
    }

    /// A way from `from` down or up to `goal`, a road it joins at that road's own height and
    /// square on: up or down no more than `climb` metres in ten, cut into the land or banked up on it as little as it can be, and
    /// round what `closed` says. `None` if there is none.
    fn find_way(&self, from: Vec3, goal: &[Vec3], climb: i32, closed: impl Fn(Vec2) -> bool) -> Option<Vec<Vec2>> {
        const STEP: f32 = 5.0;
        const REACH: i32 = 64;
        const LEVELS: i32 = 80;
        // sixteen ways to go from a place, each 10 to 14 m long
        const GO: [(i32, i32); 16] = [(2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (-1, 2), (-2, 2), (-2, 1), (-2, 0), (-2, -1), (-2, -2), (-1, -2), (0, -2), (1, -2), (2, -2), (2, -1)];
        const START: u8 = 255;
        let start = Vec2::new(from.x, from.z);
        let side = 2 * REACH + 1;
        let place = |x: i32, z: i32| start + Vec2::new(x as f32, z as f32) * STEP;
        let cell = |x: i32, z: i32| ((z + REACH) * side + x + REACH) as usize;
        // the land, and the height of the goal where it is near
        let mut land = vec![f32::NAN; (side * side) as usize];
        let mut near = vec![(f32::MAX, 0.0f32, Vec2::ZERO); (side * side) as usize];
        for z in -REACH..=REACH {
            for x in -REACH..=REACH {
                let p = place(x, z);
                if !closed(p) || (x == 0 && z == 0) {
                    land[cell(x, z)] = self.h(p.x, p.y);
                }
            }
        }
        for (k, g) in goal.iter().enumerate() {
            let (a, b) = (goal[k.saturating_sub(1)], goal[(k + 1).min(goal.len() - 1)]);
            let runs = Vec2::new(b.x - a.x, b.z - a.z).normalize_or_zero();
            let c = (Vec2::new(g.x, g.z) - start) / STEP;
            for z in (c.y - 3.0).ceil() as i32..=(c.y + 3.0).floor() as i32 {
                for x in (c.x - 3.0).ceil() as i32..=(c.x + 3.0).floor() as i32 {
                    if x.abs() <= REACH && z.abs() <= REACH {
                        let d = place(x, z).distance(Vec2::new(g.x, g.z));
                        let n = &mut near[cell(x, z)];
                        if d < n.0 {
                            *n = (d, g.y, runs);
                        }
                    }
                }
            }
        }
        let low = from.y - LEVELS as f32 * 0.75;
        let level0 = (from.y - low).round() as i32;
        let slot = |x: i32, z: i32, l: i32| cell(x, z) * LEVELS as usize + l as usize;
        let mut cost = vec![f32::MAX; (side * side * LEVELS) as usize];
        let mut came = vec![(START, 0i8); (side * side * LEVELS) as usize];
        let mut heap = std::collections::BinaryHeap::new();
        let at = slot(0, 0, level0);
        cost[at] = 0.0;
        heap.push((std::cmp::Reverse(0u32), 0i32, 0i32, level0));
        while let Some((std::cmp::Reverse(so_far), x, z, l)) = heap.pop() {
            let at = slot(x, z, l);
            let here = cost[at];
            if so_far > (here * 16.0) as u32 {
                continue;
            }
            let (d, y, _) = near[cell(x, z)];
            if d < 3.6 && (low + l as f32 - y).abs() <= 1.0 {
                let mut line = vec![place(x, z)];
                let (mut x, mut z, mut l) = (x, z, l);
                loop {
                    let (go, up) = came[slot(x, z, l)];
                    if go == START {
                        break;
                    }
                    (x, z, l) = (x - GO[go as usize].0, z - GO[go as usize].1, l - up as i32);
                    line.push(place(x, z));
                }
                line.reverse();
                return Some(line);
            }
            let before = came[at].0;
            for (e, go) in GO.iter().enumerate() {
                let turn = if before == START { 0 } else { (e as i32 - before as i32 + 8).rem_euclid(16) - 8 };
                let (nx, nz) = (x + go.0, z + go.1);
                if turn.abs() > 3 || nx.abs() > REACH || nz.abs() > REACH || land[cell(nx, nz)].is_nan() {
                    continue;
                }
                let long = Vec2::new(go.0 as f32, go.1 as f32).length() * STEP;
                let (d, meets, runs) = near[cell(nx, nz)];
                if d < 11.0 && (Vec2::new(go.0 as f32, go.1 as f32) * STEP).dot(runs).abs() > 0.6 * long {
                    continue;
                }
                for up in -climb..=climb {
                    let nl = l + up;
                    if !(0..LEVELS).contains(&nl) {
                        continue;
                    }
                    let y = low + nl as f32;
                    let moved = (y - land[cell(nx, nz)]).abs();
                    if moved > 9.0 || (d < 11.0 && (y - meets).abs() > 1.6) {
                        continue;
                    }
                    let next = here + long * (1.0 + 0.12 * moved * moved + 0.25 * (up * up) as f32 / climb as f32) + 1.5 * (turn * turn) as f32;
                    let s = slot(nx, nz, nl);
                    if next < cost[s] {
                        cost[s] = next;
                        came[s] = (e as u8, up as i8);
                        heap.push((std::cmp::Reverse((next * 16.0) as u32), nx, nz, nl));
                    }
                }
            }
        }
        None
    }

    /// [`Self::grade`] for a line that opens into the road `into` at the ends `meets` names, at that
    /// road's own height.
    fn grade_between(&self, pts2: &[Vec2], into: &[Vec3], meets: [bool; 2], max_grade: f32, min_y: f32) -> Vec<Vec3> {
        let mut pts = self.grade(pts2, false, max_grade, min_y);
        let n = pts.len();
        let flat = |a: Vec3, b: Vec3| Vec2::new(a.x - b.x, a.z - b.z).length();
        // on the other road's surface as far as that road is wide
        let on = |p: &mut Vec3, end: Vec3| {
            let near = flat(*p, end) < 6.5;
            if near {
                p.y = nearest_on(into, true, Vec2::new(p.x, p.z)).1;
            }
            near
        };
        let (mut first, mut last) = (1, n - 1);
        if meets[0] {
            let end = pts[0];
            first = pts.iter_mut().map(|p| on(p, end)).take_while(|on| *on).count().clamp(1, n - 1);
        }
        if meets[1] {
            let end = pts[n - 1];
            last = n - pts.iter_mut().rev().map(|p| on(p, end)).take_while(|on| *on).count().clamp(1, n - 1);
        }
        for _ in 0..6 {
            for i in first..last {
                let d = flat(pts[i], pts[i - 1]) * max_grade;
                pts[i].y = pts[i].y.clamp(pts[i - 1].y - d, pts[i - 1].y + d);
            }
            for i in (first..last).rev() {
                let d = flat(pts[i], pts[i + 1]) * max_grade;
                pts[i].y = pts[i].y.clamp(pts[i + 1].y - d, pts[i + 1].y + d);
            }
        }
        // no edges where the grade changes
        for _ in 0..8 {
            let y: Vec<f32> = pts.iter().map(|p| p.y).collect();
            (first..last).for_each(|i| pts[i].y = 0.25 * y[i - 1] + 0.5 * y[i] + 0.25 * y[i + 1]);
        }
        pts
    }

    fn paint_path(&mut self, pts: &[Vec3], half: f32, feather: f32, channel: usize, closed: bool) {
        let n = pts.len();
        let segs = if closed { n } else { n - 1 };
        for s in 0..segs {
            let a = pts[s];
            let b = pts[(s + 1) % n];
            let (a2, b2) = (Vec2::new(a.x, a.z), Vec2::new(b.x, b.z));
            let r = half + feather;
            let lo = a2.min(b2) - Vec2::splat(r);
            let hi = a2.max(b2) + Vec2::splat(r);
            self.paint(lo, hi, |m, c, p| {
                let (d, _) = seg_dist(p, a2, b2);
                let k = 1.0 - smoothstep(half, r, d);
                m[channel] = m[channel].max(k);
                *c = c.max(1.0 - smoothstep(half, half + feather * 0.5 + 1.0, d));
            });
        }
    }

    /// Smooth road heights along a 2D polyline: sample terrain, low-pass,
    /// clamp the grade, keep above sea level.
    fn grade(&self, pts2: &[Vec2], closed: bool, max_grade: f32, min_y: f32) -> Vec<Vec3> {
        let n = pts2.len();
        let raw: Vec<f32> = pts2.iter().map(|p| self.h(p.x, p.y)).collect();
        let mut y = raw.clone();
        for _ in 0..40 {
            let prev = y.clone();
            for i in 0..n {
                let (a, b) = if closed {
                    ((i + n - 1) % n, (i + 1) % n)
                } else {
                    (i.saturating_sub(1), (i + 1).min(n - 1))
                };
                y[i] = 0.25 * prev[a] + 0.5 * prev[i] + 0.25 * prev[b];
            }
        }
        // grade limit (forward + backward passes)
        for _ in 0..3 {
            for i in 1..n {
                let d = pts2[i].distance(pts2[i - 1]);
                y[i] = y[i].clamp(y[i - 1] - d * max_grade, y[i - 1] + d * max_grade);
            }
            for i in (0..n - 1).rev() {
                let d = pts2[i].distance(pts2[i + 1]);
                y[i] = y[i].clamp(y[i + 1] - d * max_grade, y[i + 1] + d * max_grade);
            }
        }
        pts2.iter().zip(y).map(|(p, y)| Vec3::new(p.x, y.max(min_y), p.y)).collect()
    }

    // ---------------------------------------------------------------- features

    /// For each cell how far (m) its ground lies over the level of the lake, the pool or the river
    /// beside it; [`FAR_FROM_WATER`] where there is none.
    pub fn over_water(&self) -> Vec<f32> {
        let (nx, nz) = (self.height.nx, self.height.nz);
        // the nearest water's edge (m) and its level
        let mut near = vec![(f32::MAX, 0.0f32); nx * nz];
        let mut disc = |c: Vec3, half: Vec2, past: f32| {
            let cell = |v: f32, ext: f32, n: usize| (((v + ext) / CELL).max(0.0) as usize).min(n - 1);
            for j in cell(c.z - half.y - past, EXT_Z, nz)..=cell(c.z + half.y + past, EXT_Z, nz) {
                for i in cell(c.x - half.x - past, EXT_X, nx)..=cell(c.x + half.x + past, EXT_X, nx) {
                    let p = Vec2::new(-EXT_X + i as f32 * CELL - c.x, -EXT_Z + j as f32 * CELL - c.z);
                    let d = ((p / half).length() - 1.0) * half.min_element();
                    let e = &mut near[j * nx + i];
                    if d < past && d < e.0 {
                        *e = (d, c.y);
                    }
                }
            }
        };
        for (q, w) in self.river.iter().zip(self.river_width.iter()) {
            disc(*q, Vec2::splat(w * 0.5), 12.0);
        }
        disc(self.pool_center, Vec2::splat(self.pool_radius), 12.0);
        disc(self.lake_center.with_y(LAKE_LEVEL), Vec2::new(98.0, 60.0), 12.0);
        near.iter().zip(&self.height.data).map(|((d, level), h)| if *d < f32::MAX { h - level } else { FAR_FROM_WATER }).collect()
    }

    fn carve_lake_falls_river(&mut self) {
        let lc = Vec2::new(self.lake_center.x, self.lake_center.z);
        // Lake bowl with a rim; irregular shore.
        self.edit(lc - Vec2::splat(140.0), lc + Vec2::splat(140.0), |old, p| {
            let d = p - lc;
            let a = d.y.atan2(d.x);
            let r = (d.x / 82.0).powi(2) + (d.y / 50.0).powi(2);
            let r = r.sqrt() / (1.0 + 0.12 * (3.0 * a + 1.0).sin() + 0.07 * (5.0 * a + 2.0).cos());
            let bed = LAKE_LEVEL - 9.0 * smoothstep(1.0, 0.25, r);
            let rim = LAKE_LEVEL + 1.2 + (r - 1.0).max(0.0) * 30.0;
            if r < 1.0 {
                bed.min(old)
            } else {
                // shore: never let the rim fall below the lake level
                let far = lerp(old.max(rim.min(old.max(LAKE_LEVEL + 1.2))), old, smoothstep(1.0, 1.6, r));
                // it goes into the water as a beach, not as a step
                far.min(LAKE_LEVEL + bank_rise(p, (r - 1.0) * 60.0, 0.6))
            }
        });

        // Outlet channel to the cliff edge and three falls.
        let edge_z = cliff_z(20.0) - 2.0;
        let lake_south = lc.y + 46.0;
        let chan_x = 20.0;
        self.edit(Vec2::new(chan_x - 40.0, lake_south - 5.0), Vec2::new(chan_x + 40.0, edge_z + 4.0), |old, p| {
            let d = (p.x - chan_x).abs();
            let bed = LAKE_LEVEL - 1.5;
            let k = 1.0 - smoothstep(26.0, 34.0, d);
            if p.y < edge_z + 1.0 {
                lerp(old, old.min(bed), k)
            } else {
                old
            }
        });
        // rock pillars between the three falls (raise two ridges)
        for px in [chan_x - 9.0, chan_x + 9.0] {
            self.edit(Vec2::new(px - 4.0, edge_z - 14.0), Vec2::new(px + 4.0, edge_z + 3.0), |old, p| {
                let d = (p.x - px).abs();
                let k = 1.0 - smoothstep(1.5, 3.8, d);
                let along = smoothstep(edge_z - 14.0, edge_z - 6.0, p.y);
                old.max(lerp(old, LAKE_LEVEL + 2.5, k * along))
            });
        }
        for (k, dx) in [-18.0f32, 0.0, 18.0].iter().enumerate() {
            let w = [11.0, 13.5, 11.0][k];
            let lip = Vec3::new(chan_x + dx, LAKE_LEVEL - 0.3, edge_z);
            self.falls.push(Waterfall { lip, width: w, foot: Vec3::new(chan_x + dx, POOL_LEVEL, edge_z + 9.0) });
        }

        // Plunge pool at the foot.
        let pc = Vec2::new(chan_x, edge_z + 30.0);
        self.pool_center = Vec3::new(pc.x, POOL_LEVEL, pc.y);
        let pr = self.pool_radius;
        self.edit(pc - Vec2::splat(pr + 30.0), pc + Vec2::splat(pr + 30.0), |old, p| {
            let d = p.distance(pc) / pr;
            let bed = POOL_LEVEL - 7.0 * smoothstep(1.0, 0.2, d);
            if d < 1.0 {
                bed.min(old)
            } else {
                let shore = POOL_LEVEL + bank_rise(p, (d - 1.0) * pr, 0.0).min(0.8);
                lerp(shore, old, smoothstep(1.0, 1.5, d)).min(old.max(shore))
            }
        });
        // the pool must reach the cliff foot under the falls
        self.edit(Vec2::new(chan_x - 32.0, edge_z - 1.0), Vec2::new(chan_x + 32.0, pc.y), |old, p| {
            let k = (1.0 - smoothstep(24.0, 30.0, (p.x - chan_x).abs())) * smoothstep(edge_z - 1.0, edge_z + 3.0, p.y);
            lerp(old, old.min(POOL_LEVEL - 3.0), k)
        });
        // tiered boulder cascade under the three falls
        self.cascade = crate::cascade::Cascade::design(chan_x, edge_z);
        let cas = self.cascade.clone();
        self.edit(Vec2::new(cas.x_lo - 7.0, edge_z - 4.0), Vec2::new(cas.x_hi + 7.0, edge_z + 22.0), |old, p| match cas.profile(p.x, p.y) {
            Some(y) => lerp(old, y, cas.wx(p.x)),
            None => old,
        });

        // River from the pool to the south cove, meandering.
        let ctrl = [
            pc + Vec2::new(0.0, pr * 0.8),
            Vec2::new(-12.0, 105.0),
            Vec2::new(30.0, 165.0),
            Vec2::new(-8.0, 230.0),
            Vec2::new(22.0, 295.0),
            Vec2::new(4.0, 350.0),
            Vec2::new(2.0, 420.0),
        ];
        let pts = polyline_resample(&ctrl, 4.0, false);
        let n = pts.len();
        let mut river = Vec::with_capacity(n);
        let mut widths = Vec::with_capacity(n);
        for (i, p) in pts.iter().enumerate() {
            let t = i as f32 / (n - 1) as f32;
            let s = coast_s(p.x, p.y);
            let level = lerp(POOL_LEVEL - 0.3, 0.05, smoothstep(0.0, 1.0, t.powf(0.8))).max(0.05);
            let level = if s < 0.02 { 0.05 } else { level };
            river.push(Vec3::new(p.x, level, p.y));
            widths.push(lerp(13.0, 24.0, t));
        }
        // carve: water 1.8 m deep at centre, banks sloping
        let pool_end = pc.y + pr * 0.8;
        for (i, w) in river.iter().zip(widths.iter()) {
            let c = Vec2::new(i.x, i.z);
            let half = *w * 0.5;
            let lvl = i.y;
            // the sides of its valley go up until they meet the land, wherever that is
            let reach = half + 64.0;
            self.edit(c - Vec2::splat(reach), c + Vec2::splat(reach), |old, p| {
                let d = p.distance(c);
                if d < half {
                    return old.min(lvl - 1.8 * smoothstep(half, half * 0.2, d) - 0.2);
                }
                if d > reach || old < lvl {
                    return old;
                }
                let out = d - half;
                // steeper from the foot of the side on, in spurs and hollows; the pool has its own shore
                let side = (out - 10.0).max(0.0) * (0.30 + 0.35 * fbm(p * 0.03, 3, 8804).clamp(-0.6, 0.6)) + 1.2 * fbm(p * 0.09, 3, 8805) * smoothstep(8.0, 16.0, out);
                let bank = lvl + bank_rise(p, out, 0.42) + side.max(0.0) + (pool_end - p.y).max(0.0) * 1.5;
                // no edge where it meets the land above
                let round = 3.0 * smoothstep(5.0, 12.0, out);
                let near = if round > 0.0 { (1.0 - (old - bank).abs() / round).max(0.0) } else { 0.0 };
                old.min(bank) - near * near * round * 0.25
            });
        }
        self.river = river;
        self.river_width = widths;

        // Blast door in the cliff face, west of the falls.
        let bx = chan_x - 62.0;
        let bz = cliff_z(bx) + 3.5;
        self.bunker_door = Vec3::new(bx, 0.0, bz);
        self.bunker_yaw = 0.0; // faces +Z (south)
        // flatten a forecourt in front of it
        let fy = self.h(bx, bz + 25.0).max(POOL_LEVEL + 1.5);
        self.edit(Vec2::new(bx - 22.0, bz - 3.0), Vec2::new(bx + 22.0, bz + 30.0), |old, p| {
            let k = (1.0 - smoothstep(10.0, 20.0, (p.x - bx).abs())) * (1.0 - smoothstep(18.0, 28.0, p.y - bz));
            let k = k * smoothstep(bz - 3.0, bz, p.y);
            lerp(old, fy, k)
        });
        self.bunker_door.y = fy;
    }

    /// Re-cut the river bed after roads were graded across it (bridges span it),
    /// and keep vegetation off the water and the falls/pool area.
    fn recarve_river(&mut self) {
        let river = self.river.clone();
        let widths = self.river_width.clone();
        for (i, w) in river.iter().zip(widths.iter()) {
            let c = Vec2::new(i.x, i.z);
            let half = *w * 0.5;
            let lvl = i.y;
            self.edit(c - Vec2::splat(half + 6.0), c + Vec2::splat(half + 6.0), |old, p| {
                let d = p.distance(c);
                let bed = lvl - 1.8 * smoothstep(half, half * 0.2, d) - 0.2;
                let bank = lvl + bank_rise(p, d - half, 0.6);
                if d < half { old.min(bed) } else if d < half + 6.0 { old.min(bank.max(old.min(bank + 2.0))) } else { old }
            });
            self.paint(c - Vec2::splat(half + 4.0), c + Vec2::splat(half + 4.0), |_m, cl, p| {
                let k = 1.0 - smoothstep(half + 1.0, half + 3.5, p.distance(c));
                *cl = cl.max(k);
            });
        }
        let pc = Vec2::new(self.pool_center.x, self.pool_center.z);
        let pr = self.pool_radius + 16.0;
        self.paint(pc - Vec2::splat(pr + 40.0), pc + Vec2::splat(pr + 40.0), |_m, cl, p| {
            let k = 1.0 - smoothstep(pr, pr + 8.0, p.distance(pc));
            *cl = cl.max(k);
        });
        let bd = Vec2::new(self.bunker_door.x, self.bunker_door.z);
        self.paint(bd - Vec2::splat(40.0), bd + Vec2::splat(40.0), |_m, cl, p| {
            let k = 1.0 - smoothstep(22.0, 30.0, p.distance(bd + Vec2::new(0.0, 10.0)));
            *cl = cl.max(k);
        });
    }

    /// Carve the ford: the river is ~2 m deep everywhere, so one reach gets
    /// a gravel bar 0.3-0.6 m under the surface (deepest mid-stream, shallow
    /// riffle at the edges), ramps cut through both banks at ~10 deg, a dirt
    /// track from the west lane, wheel ruts and a rock-step exit on the east
    /// bank. Runs after the roads and the river recarve.
    pub(crate) fn carve_ford(&mut self) {
        // the reach closest to z = 227 (a straight run with low banks)
        let Some(i) = (0..self.river.len()).min_by(|&a, &b| (self.river[a].z - 227.0).abs().total_cmp(&(self.river[b].z - 227.0).abs())) else {
            return;
        };
        let n = self.river.len();
        let (a, b) = (self.river[i.saturating_sub(3)], self.river[(i + 3).min(n - 1)]);
        let flow = Vec2::new(b.x - a.x, b.z - a.z).normalize_or(Vec2::Y);
        // across points west -> east
        let mut across = Vec2::new(flow.y, -flow.x);
        if across.x < 0.0 {
            across = -across;
        }
        let along = Vec2::new(-across.y, across.x);
        let c3 = self.river[i];
        let c = Vec2::new(c3.x, c3.z);
        let lvl = c3.y;
        let half = self.river_width[i] * 0.5;
        let (reach, depth) = (9.0f32, 0.45f32);
        let ramp_half = 4.6f32;
        let grade = 0.17f32;
        self.edit(c - Vec2::splat(half + 40.0), c + Vec2::splat(half + 40.0), |old, p| {
            let d = p - c;
            let (x, y) = (d.dot(across), d.dot(along));
            // the bar: shallow riffle at the edges, 0.6 m in the thalweg
            let bar = lvl - (0.3 + 0.3 * (1.0 - (x / half).powi(2)).max(0.0)) - 0.03 * (y * 0.9).sin();
            let k_reach = 1.0 - smoothstep(reach, reach + 6.0, y.abs());
            let mut h = if x.abs() < half + 1.0 { lerp(old, old.max(bar), k_reach) } else { old };
            // ramps through the banks along the track
            let k_ramp = 1.0 - smoothstep(ramp_half, ramp_half + 4.0, y.abs());
            if k_ramp > 0.0 && x.abs() >= half - 1.0 {
                let ramp = lvl - 0.3 + (x.abs() - half + 1.0) * grade;
                if ramp < old {
                    h = lerp(h, ramp, k_ramp);
                }
            }
            h
        });
        // dirt track: from the nearest lane point down the west ramp, across
        // and up the east bank
        let centre = Vec3::new(c.x, lvl, c.y);
        let east_end = c + across * (half + 32.0);
        let west_top = c - across * (half + 16.0);
        let lane = self
            .roads
            .iter()
            .filter(|r| !matches!(r.kind, RoadKind::Asphalt) || r.width < 7.0)
            .flat_map(|r| r.pts.iter())
            .min_by(|p, q| Vec2::new(p.x, p.z).distance(west_top).total_cmp(&Vec2::new(q.x, q.z).distance(west_top)))
            .map(|p| Vec2::new(p.x, p.z));
        let mut ctrl = Vec::new();
        if let Some(l) = lane.filter(|l| l.distance(west_top) < 120.0) {
            ctrl.push(l);
            ctrl.push(l.lerp(west_top, 0.5) + along * 4.0);
        }
        ctrl.extend([west_top, c, c + across * (half + 14.0), east_end]);
        let pts = polyline_resample(&ctrl, 3.0, false);
        let track: Vec<Vec3> = pts.iter().map(|p| Vec3::new(p.x, self.h(p.x, p.y), p.y)).collect();
        self.paint_path(&track, 1.9, 1.6, 2, false);
        // keep the crossing clear of trees and river boulders
        self.paint(c - Vec2::splat(half + 30.0), c + Vec2::splat(half + 30.0), |m, cl, p| {
            let d = p - c;
            let k = (1.0 - smoothstep(reach + 2.0, reach + 6.0, d.dot(along).abs())) * (1.0 - smoothstep(half + 14.0, half + 20.0, d.dot(across).abs()));
            *cl = cl.max(k);
            m[2] = m[2].max(k * 0.3);
        });
        // rock-step exit: a slab ledge across the track at the east ramp top
        // (the crawl trail holds the hard steps)
        let ex = |dx: f32| c + across * (half + dx);
        for (k, (dx, top)) in [(7.0f32, 0.26f32)].into_iter().enumerate() {
            let p = ex(dx);
            let g = self.h(p.x, p.y);
            let yaw = across.x.atan2(across.y);
            let sz = 1.25 + 0.2 * k as f32;
            // the face is `top` tall where the wheels meet it (the bank slopes up)
            let near = p - across * (1.2 * sz * 0.82);
            let rel = top - (g - self.h(near.x, near.y));
            self.crawl_rocks.push(CrawlRock { pos: Vec3::new(p.x, g, p.y), yaw, scale: Vec3::new(3.6, top / 0.42, sz), slab: true, ledge: Some(rel) });
            // flank boulders mark the exit
            for side in [-1.0f32, 1.0] {
                let q = p + along * side * (ramp_half + 2.6 + k as f32 * 0.4);
                let gq = self.h(q.x, q.y);
                self.crawl_rocks.push(CrawlRock { pos: Vec3::new(q.x, gq, q.y), yaw: dx * 1.7 + side, scale: Vec3::splat(1.3 + 0.3 * k as f32), slab: false, ledge: None });
            }
        }
        self.ford = Some(Ford { centre, across, downstream: flow, river_half: half, reach, depth, track });
    }

    /// A short rock-crawl trail at the foot of the escarpment west of the
    /// blast door: a levelled dirt bench, three slab rock steps of rising
    /// height (0.22 / 0.32 / 0.42 m faces), then a staggered garden of domed boulders that
    /// lift one wheel at a time, walled by big blocks on both sides.
    pub(crate) fn build_crawl_trail(&mut self) {
        let (mut start, mut end) = (Vec2::new(-70.0, cliff_z(-70.0) + 12.0), Vec2::new(-112.0, cliff_z(-112.0) + 12.0));
        // drive it uphill: the steps climb
        if self.h(end.x, end.y) < self.h(start.x, start.y) {
            std::mem::swap(&mut start, &mut end);
        }
        let dir = (end - start).normalize_or(Vec2::NEG_X);
        let side = Vec2::new(-dir.y, dir.x);
        let o = start - dir * 10.0;
        let total = o.distance(end);
        // smoothed hillside profile along the trail (mean across it)
        let prof: Vec<f32> = (0..=((total / 2.0) as usize + 1))
            .map(|k| {
                let p = o + dir * (k as f32 * 2.0);
                (-2..=2).map(|j| self.h(p.x + side.x * j as f32, p.y + side.y * j as f32)).sum::<f32>() / 5.0
            })
            .collect();
        let at_s = |sx: f32| {
            let f = (sx / 2.0).clamp(0.0, (prof.len() - 1) as f32);
            let i = (f as usize).min(prof.len() - 2);
            lerp(prof[i], prof[i + 1], f - i as f32)
        };
        // rock steps (distance from `o`, face height): the bench is terraced,
        // each step lifts everything beyond it
        let steps = [(16.0f32, 0.22f32), (21.0, 0.32), (26.5, 0.42)];
        let lift = |sx: f32| steps.iter().map(|&(f, hgt)| hgt * smoothstep(f, f + 1.4, sx)).sum::<f32>();
        let bench = |sx: f32| at_s(sx) + lift(sx);
        self.edit(o.min(end) - Vec2::splat(12.0), o.max(end) + Vec2::splat(12.0), |old, p| {
            let sx = (p - o).dot(dir);
            let lat = (p - o).dot(side).abs();
            let k = (1.0 - smoothstep(4.0, 7.5, lat)) * smoothstep(-6.0, 0.0, sx) * (1.0 - smoothstep(total, total + 6.0, sx));
            // beyond the trail end the terrace blends back into the hill
            lerp(old, bench(sx.min(total)), k)
        });
        let pts = polyline_resample(&[o, start, end], 2.0, false);
        let trail: Vec<Vec3> = pts.iter().map(|p| Vec3::new(p.x, self.h(p.x, p.y), p.y)).collect();
        self.paint_path(&trail, 2.2, 1.5, 2, false);
        let yaw_across = dir.x.atan2(dir.y);
        let at = |sx: f32, off: f32| o + dir * sx + side * off;
        // the step lips: flat-topped solids from the face over the terrain ramp
        // (sheer faces), slab rocks drawn over them
        for &(f, _) in &steps {
            let p = at(f + 0.75, 0.0);
            let g = self.h(p.x, p.y);
            let top = bench(f + 1.5);
            let sc = Vec3::new(3.2, ((top - g) + 0.1).max(0.15) / 0.42 + 0.4, 0.78);
            self.crawl_rocks.push(CrawlRock { pos: Vec3::new(p.x, g, p.y), yaw: yaw_across, scale: sc, slab: true, ledge: Some(top - g) });
        }
        let mut rocks = Vec::new();
        // staggered domes past the steps: alternate sides under one wheel track
        for (k, sx) in [32.0f32, 35.5, 39.0, 42.5, 46.0].into_iter().enumerate() {
            let off = if k % 2 == 0 { 0.9 } else { -0.9 };
            let sz = 0.85 + 0.12 * k as f32;
            rocks.push((at(sx, off), sx * 0.7, Vec3::new(sz, sz * 0.72, sz)));
        }
        // walls of big blocks
        for k in 0..10 {
            let sx = 12.0 + k as f32 * 4.6;
            for off in [-1.0f32, 1.0] {
                let sz = 1.6 + ((k * 7 + if off > 0.0 { 3 } else { 0 }) % 5) as f32 * 0.35;
                rocks.push((at(sx + off * 1.2, off * (3.6 + sz * 0.9)), sx + off, Vec3::new(sz, sz * 0.9, sz * 1.1)));
            }
        }
        for (p, yaw, scale) in rocks {
            let g = self.h(p.x, p.y);
            self.crawl_rocks.push(CrawlRock { pos: Vec3::new(p.x, g, p.y), yaw, scale, slab: false, ledge: None });
        }
        self.crawl_trail = trail;
    }

    fn build_town(&mut self) {
        let plaza2 = Vec2::new(-285.0, -150.0);
        let plaza_y = self.h(plaza2.x, plaza2.y) + 0.5;
        let radius = 100.0;
        let pr = self.town.plaza_radius;
        // Terrace the hill: blend toward a gently domed shape, flat plaza.
        self.edit(plaza2 - Vec2::splat(radius + 40.0), plaza2 + Vec2::splat(radius + 40.0), |old, p| {
            let d = p.distance(plaza2);
            let dome = plaza_y - 0.0009 * d * d;
            let k = 1.0 - smoothstep(radius * 0.9, radius + 30.0, d);
            let h = lerp(old, dome, k * 0.85);
            if d < pr + 4.0 {
                lerp(h, plaza_y, 1.0 - smoothstep(pr, pr + 4.0, d))
            } else {
                h
            }
        });
        let plaza = Vec3::new(plaza2.x, plaza_y, plaza2.y);

        // Radial streets: 8 spokes with organic bends.
        let angles = [-2.75f32, -1.95, -1.20, -0.45, 0.30, 1.05, 1.80, 2.50];
        let mut radials = Vec::new();
        for (k, a0) in angles.iter().enumerate() {
            let mut pts = Vec::new();
            let steps = 24;
            // radials 1 and 2 start behind the church square
            let r0 = if k == 1 || k == 2 { 50.0 } else { pr };
            for s in 0..=steps {
                let r = r0 + (radius + 12.0 - r0) * s as f32 / steps as f32;
                let a = a0 + 0.12 * (r * 0.045 + k as f32).sin() + 0.0009 * r;
                let p = plaza2 + Vec2::new(a.cos(), a.sin()) * r;
                pts.push(p);
            }
            radials.push(pts);
        }
        // Ring lanes.
        let mut rings = Vec::new();
        for (k, rr) in [44.0f32, 76.0].iter().enumerate() {
            let mut pts = Vec::new();
            for s in 0..72 {
                let a = s as f32 / 72.0 * std::f32::consts::TAU;
                let r = rr + 3.5 * (3.0 * a + k as f32).sin() + 2.0 * (5.0 * a).cos();
                pts.push(plaza2 + Vec2::new(a.cos(), a.sin()) * r);
            }
            rings.push(pts);
        }
        // Wall.
        let mut wall2 = Vec::new();
        for s in 0..120 {
            let a = s as f32 / 120.0 * std::f32::consts::TAU;
            let r = radius + 4.0 * (2.0 * a + 0.4).sin() + 2.5 * (7.0 * a).cos();
            wall2.push(plaza2 + Vec2::new(a.cos(), a.sin()) * r);
        }
        // paint/carve streets
        let to3 = |lay: &Layout, v: &[Vec2]| -> Vec<Vec3> { v.iter().map(|p| Vec3::new(p.x, lay.h(p.x, p.y), p.y)).collect() };
        let mut radials3 = Vec::new();
        for r in &radials {
            let mut p3 = to3(self, r);
            // smooth heights along the street
            for _ in 0..6 {
                let prev = p3.clone();
                for i in 1..p3.len() - 1 {
                    p3[i].y = 0.25 * prev[i - 1].y + 0.5 * prev[i].y + 0.25 * prev[i + 1].y;
                }
            }
            self.carve_path(&p3, 2.6, 3.0, 0.05, false);
            self.paint_path(&p3, 3.6, 1.4, 1, false);
            radials3.push(p3);
        }
        let mut rings3 = Vec::new();
        for r in &rings {
            let p3 = to3(self, r);
            self.carve_path(&p3, 1.9, 2.5, 0.05, true);
            self.paint_path(&p3, 2.8, 1.2, 1, true);
            rings3.push(p3);
        }
        // plaza paving
        self.paint(plaza2 - Vec2::splat(pr + 4.0), plaza2 + Vec2::splat(pr + 4.0), |m, c, p| {
            let k = 1.0 - smoothstep(pr + 2.5, pr + 4.0, p.distance(plaza2));
            m[1] = m[1].max(k);
            *c = c.max(k);
        });
        // whole town interior: no wild vegetation (gardens are placed by the town generator)
        self.paint(plaza2 - Vec2::splat(radius + 10.0), plaza2 + Vec2::splat(radius + 10.0), |_m, c, p| {
            let k = 1.0 - smoothstep(radius - 2.0, radius + 6.0, p.distance(plaza2));
            *c = c.max(k);
        });
        let wall = to3(self, &wall2);
        // gates where radials cross the wall
        let mut gates = Vec::new();
        for r in &radials3 {
            if let Some(p) = r.iter().find(|p| Vec2::new(p.x, p.z).distance(plaza2) > radius - 1.0) {
                gates.push(*p);
            }
        }
        let ca = -1.53f32; // north side of the plaza, between radials 1 and 2
        let church2 = plaza2 + Vec2::new(ca.cos(), ca.sin()) * (pr + 13.0);
        let church = Vec3::new(church2.x, self.h(church2.x, church2.y), church2.y);
        // flatten the church plot
        self.edit(church2 - Vec2::splat(18.0), church2 + Vec2::splat(18.0), |old, p| {
            let k = 1.0 - smoothstep(11.0, 16.0, p.distance(church2));
            lerp(old, plaza_y, k)
        });
        let church_yaw = {
            let d = plaza2 - church2;
            d.x.atan2(d.y)
        };
        self.town = Town {
            plaza,
            plaza_radius: pr,
            radius,
            radials: radials3,
            rings: rings3,
            wall,
            gates,
            church: Vec3::new(church.x, plaza_y, church.z),
            church_yaw,
        };
    }

    fn build_harbor(&mut self) {
        // Bay centre offshore in the SE dent.
        let a = 0.80f32;
        let coast_r = coast_factor(a);
        let dir = Vec2::new(a.cos() * RX, a.sin() * RZ);
        let bay = dir * (coast_r + 0.07);
        let shore_r = dir.length() * (coast_r + 0.07) - dir.length() * (coast_r - 0.005);
        // Dredge the bay a little deeper for boats.
        self.edit(bay - Vec2::splat(140.0), bay + Vec2::splat(140.0), |old, p| {
            let d = p.distance(bay);
            if coast_s(p.x, p.y) < -0.005 {
                old.min(lerp(-4.5, old, smoothstep(shore_r * 0.6, shore_r * 1.1, d)))
            } else {
                old
            }
        });
        // Boardwalk: arc around the bay on the shoreline, deck at +1.6 m.
        let inward = (-bay).normalize();
        let base_a = inward.y.atan2(inward.x);
        let mut bw = Vec::new();
        for s in 0..=40 {
            let t = -1.05 + 2.1 * s as f32 / 40.0;
            let aa = base_a + t;
            let d = Vec2::new(aa.cos(), aa.sin());
            // walk outward from the bay centre until we hit land
            let mut r = 30.0;
            while r < 260.0 && coast_s(bay.x + d.x * r, bay.y + d.y * r) < -0.002 {
                r += 1.0;
            }
            let p = bay + d * (r - 3.0);
            bw.push(p);
        }
        let bw3: Vec<Vec3> = bw.iter().map(|p| Vec3::new(p.x, 1.7, p.y)).collect();
        self.harbour_terrace(&bw, bay, 1.7);
        // Piers radiate from the boardwalk toward the bay centre.
        let mut piers = Vec::new();
        // Each ends so far from its centre; what is drawn and what is walked on both go by this.
        for (k, short) in [(6usize, 18.0f32), (13, 19.0), (20, 8.0), (27, 17.0), (34, 16.5)] {
            let s = bw[k];
            let to = (bay - s).normalize();
            let len = (s.distance(bay) - short).max(8.0);
            let e = s + to * len;
            piers.push((Vec3::new(s.x, 1.7, s.y), Vec3::new(e.x, 1.7, e.y)));
        }
        // Village plaza: inland behind the middle of the boardwalk.
        let mid = bw[20];
        let pl = mid - (bay - mid).normalize() * 38.0;
        let ply = self.h(pl.x, pl.y).max(2.2);
        self.edit(pl - Vec2::splat(30.0), pl + Vec2::splat(30.0), |old, p| {
            let k = 1.0 - smoothstep(14.0, 24.0, p.distance(pl));
            lerp(old, ply, k)
        });
        self.paint(pl - Vec2::splat(20.0), pl + Vec2::splat(20.0), |m, c, p| {
            let k = 1.0 - smoothstep(12.0, 15.0, p.distance(pl));
            m[1] = m[1].max(k);
            *c = c.max(k);
        });
        // sandy/dirt lanes in arcs behind the boardwalk (radial village)
        for (ring, rr) in [(0, 22.0f32), (1, 46.0)] {
            let _ = ring;
            let mut lane = Vec::new();
            for s in 0..=30 {
                let t = -0.95 + 1.9 * s as f32 / 30.0;
                let aa = base_a + t;
                let d = Vec2::new(aa.cos(), aa.sin());
                let mut r = 30.0;
                while r < 300.0 && coast_s(bay.x + d.x * r, bay.y + d.y * r) < -0.002 {
                    r += 1.0;
                }
                let p = bay + d * (r + rr);
                lane.push(Vec3::new(p.x, self.h(p.x, p.y), p.y));
            }
            self.paint_path(&lane, 1.8, 1.5, 2, false);
            self.roads.push(Road { pts: lane, width: 3.6, kind: RoadKind::Dirt, closed: false });
        }
        self.harbor = Harbor { bay_center: Vec3::new(bay.x, 0.0, bay.y), boardwalk: bw3, piers, plaza: Vec3::new(pl.x, ply, pl.y) };
    }

    /// The stone quay's landward promenade: cut and fill the shore behind
    /// the quay line to just under deck height (`QUAY_PROMENADE` m wide),
    /// blending back to the natural ground over 10 m, and paint it paved.
    /// Uses the same smoothed line as `harbor::Harbour`.
    fn harbour_terrace(&mut self, bw: &[Vec2], bay: Vec2, deck_y: f32) {
        let mut line = bw.to_vec();
        for _ in 0..3 {
            let prev = line.clone();
            for i in 1..line.len().saturating_sub(1) {
                line[i] = prev[i - 1] * 0.25 + prev[i] * 0.5 + prev[i + 1] * 0.25;
            }
        }
        let n = line.len();
        if n < 2 {
            return;
        }
        // (landward distance, distance past either end) of p from the quay line
        let probe = |p: Vec2| -> (f32, f32) {
            let mut best = (f32::MAX, 0.0f32, 0.0f32);
            for i in 0..n - 1 {
                let (a, b) = (line[i], line[i + 1]);
                let ab = b - a;
                let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
                let q = a + ab * t;
                let d = p.distance(q);
                if d < best.0 {
                    let tg = ab.normalize();
                    let mut nn = Vec2::new(-tg.y, tg.x);
                    if nn.dot(bay - q) < 0.0 {
                        nn = -nn;
                    }
                    let land = -(p - q).dot(nn);
                    let past = if (i == 0 && t <= 0.0) || (i == n - 2 && t >= 1.0) { (p - q).dot(tg).abs() } else { 0.0 };
                    best = (d, land, past);
                }
            }
            (best.1, best.2)
        };
        let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
        for p in &line {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        let pad = Vec2::splat(QUAY_PROMENADE + 24.0);
        let top = deck_y - 0.06;
        self.edit(lo - pad, hi + pad, |old, p| {
            let (land, past) = probe(p);
            if land < -0.5 {
                return old;
            }
            let k = (1.0 - smoothstep(QUAY_PROMENADE + 2.0, QUAY_PROMENADE + 12.0, land)) * (1.0 - smoothstep(0.0, 8.0, past));
            lerp(old, top, k)
        });
        self.paint(lo - pad, hi + pad, |m, c, p| {
            let (land, past) = probe(p);
            let k = (1.0 - smoothstep(QUAY_PROMENADE + 2.0, QUAY_PROMENADE + 3.0, land)) * (1.0 - smoothstep(0.0, 1.0, past)) * smoothstep(-1.0, 0.0, land);
            m[1] = m[1].max(k);
            *c = c.max(k);
        });
    }

    /// Claim the Greek village plot on the plateau (`greek.rs`): no forest
    /// on the built-up plateau, paved masks under the lanes and the square.
    fn paint_greek_village(&mut self) {
        let plan = crate::greek::plan();
        let (lo, hi) = (crate::greek::AREA_LO, crate::greek::AREA_HI);
        let h = self.height.clone();
        self.paint(lo - Vec2::splat(4.0), hi + Vec2::splat(4.0), |m, c, p| {
            let inside = p.x > lo.x && p.y > lo.y && p.x < hi.x && p.y < hi.y && h.sample(p.x, p.y) > 44.0;
            if inside {
                *c = c.max(0.85);
            }
            let d = crate::greek::lane_dist(&plan, p);
            let k = 1.0 - smoothstep(-0.3, 0.4, d);
            m[1] = m[1].max(k);
        });
    }

    /// Level the village square, all but a little fall for the rain; elsewhere the lanes step with
    /// the ground.
    pub(crate) fn level_greek_square(&mut self) {
        let plan = crate::greek::plan();
        let (mid, wide) = (plan.square.0, plan.square.1 + 1.0);
        let ring: Vec<Vec2> = (0..48).map(|k| Vec2::from_angle(k as f32 * 0.55) * wide * (k as f32 / 48.0).sqrt()).collect();
        let at = |d: &Vec2| self.h(mid.x + d.x, mid.y + d.y);
        let high = ring.iter().map(at).sum::<f32>() / 48.0;
        let fall = ring.iter().map(|d| *d * (at(d) - high)).sum::<Vec2>() / ring.iter().map(|d| d.length_squared() * 0.5).sum::<f32>();
        let fall = fall.clamp_length_max(0.025);
        let far = Vec2::splat(wide + 6.0);
        self.edit(mid - far, mid + far, |old, p| lerp(high + fall.dot(p - mid), old, smoothstep(wide, wide + 5.5, p.distance(mid))));
    }

    /// Where a lane opens into the road `into` it takes its height; no land may stand above it there.
    fn clear_mouths(&mut self, into: &[Vec3]) {
        let lanes: Vec<(Vec<Vec3>, f32)> = self.roads.iter().filter(|r| r.kind == RoadKind::Lane).map(|r| (r.pts.clone(), r.width * 0.5)).collect();
        for (pts, half) in lanes {
            for w in pts.windows(2) {
                let (a, b) = (Vec2::new(w[0].x, w[0].z), Vec2::new(w[1].x, w[1].z));
                if nearest_on(into, true, a).0 > MOUTH + 12.0 {
                    continue;
                }
                let r = Vec2::splat(half + 4.5);
                self.edit(a.min(b) - r, a.max(b) + r, |old, p| {
                    let (d, t) = seg_dist(p, a, b);
                    if d > r.x {
                        return old;
                    }
                    let (y, k) = mouth_pull(into, true, 4.25, p);
                    old.min(lerp(lerp(w[0].y, w[1].y, t), y, k) - 0.08)
                });
            }
        }
    }

    /// A lane through `pts` with rounded corners, that ends on the road `into`.
    fn lane_down(&self, pts: &[Vec2], into: &[Vec3], max_grade: f32) -> Vec<Vec3> {
        let mut line: Vec<Vec3> = polyline_resample(pts, 5.0, false).iter().map(|p| Vec3::new(p.x, 0.0, p.y)).collect();
        ease_corners(&mut line, false, 9.0);
        let flat: Vec<Vec2> = line.iter().map(|p| Vec2::new(p.x, p.z)).collect();
        self.grade_between(&flat, into, [false, true], max_grade, 1.0)
    }

    fn build_roads(&mut self) {
        // --- Ring road ---------------------------------------------------
        // Walk the coast at a fixed inset; replace the east escarpment
        // crossing with switchbacks.
        let mut ring2: Vec<Vec2> = Vec::new();
        let n = 160;
        for k in 0..n {
            let a = k as f32 / n as f32 * std::f32::consts::TAU;
            // find coast radius along this ray
            let d = Vec2::new(a.cos(), a.sin());
            let mut r = 0.3;
            while r < 1.5 && coast_s(d.x * r * RX, d.y * r * RZ) > 0.0 {
                r += 0.002;
            }
            // inset: more where the coast is rocky, follow the beach otherwise
            let p0 = Vec2::new(d.x * r * RX, d.y * r * RZ);
            let inset = 0.12 + 0.03 * rocky_coast(p0.x, p0.y);
            let p = Vec2::new(d.x * (r - inset) * RX, d.y * (r - inset) * RZ);
            ring2.push(p);
        }
        // Avoid the town (push outward of the wall) and the harbour village.
        let town2 = Vec2::new(self.town.plaza.x, self.town.plaza.z);
        let harbor_pl = Vec2::new(self.harbor.plaza.x, self.harbor.plaza.z);
        for p in ring2.iter_mut() {
            let d = *p - town2;
            if d.length() < self.town.radius + 28.0 {
                *p = town2 + d.normalize() * (self.town.radius + 28.0);
            }
            let dh = *p - harbor_pl;
            if dh.length() < 75.0 {
                *p = harbor_pl + dh.normalize() * 75.0;
            }
        }
        // Switchbacks on the east escarpment: find ring points inside the band.
        let in_band = |p: Vec2| p.x > 280.0 && (p.y - cliff_z(p.x)).abs() < cliff_halfwidth(p.x) + 12.0;
        let first = (0..n).find(|&k| in_band(ring2[k]) && !in_band(ring2[(k + n - 1) % n]));
        let mut ring_pts3: Vec<Vec3>;
        if let Some(first) = first {
            let mut last = first;
            while in_band(ring2[(last + 1) % n]) {
                last = (last + 1) % n;
            }
            let south_end = ring2[(last + 1) % n];
            let north_end = ring2[(first + n - 1) % n];
            let (s_pt, n_pt) = if south_end.y > north_end.y { (south_end, north_end) } else { (north_end, south_end) };
            let y_s = self.h(s_pt.x, s_pt.y);
            let y_n = self.h(n_pt.x, n_pt.y);
            // Hairpin legs running east-west across the slope, climbing northward.
            let z_s = s_pt.y - 6.0;
            let z_n = n_pt.y + 6.0;
            let legs = (((z_s - z_n) / 20.0).round() as usize).max(2);
            let spacing = (z_s - z_n) / legs as f32;
            let x_e = s_pt.x.min(n_pt.x) - 14.0;
            let x_w = x_e - 85.0;
            let mut path: Vec<Vec2> = vec![s_pt, Vec2::new(x_e + 6.0, z_s)];
            for l in 0..legs {
                let z = z_s - l as f32 * spacing;
                let westward = l % 2 == 0;
                let (xa, xb) = if westward { (x_e, x_w) } else { (x_w, x_e) };
                let k = 10;
                for t in 0..=k {
                    path.push(Vec2::new(lerp(xa, xb, t as f32 / k as f32), z));
                }
                if l + 1 < legs {
                    // semicircle turn of radius spacing/2 beyond xb
                    let r = spacing * 0.5;
                    let cz = z - r;
                    let dir = if westward { -1.0 } else { 1.0 };
                    for t in 1..10 {
                        let th = t as f32 / 10.0 * std::f32::consts::PI;
                        path.push(Vec2::new(xb + dir * r * 0.9 * th.sin(), cz + r * th.cos()));
                    }
                }
            }
            let last_x = if legs % 2 == 0 { x_e } else { x_w };
            path.push(Vec2::new(last_x + if legs % 2 == 0 { 6.0 } else { 0.0 }, z_n));
            path.push(n_pt);
            // heights linear in arc length
            let mut arc = vec![0.0f32; path.len()];
            for i in 1..path.len() {
                arc[i] = arc[i - 1] + path[i].distance(path[i - 1]);
            }
            let total = *arc.last().unwrap();
            let sw: Vec<Vec3> = path.iter().zip(arc.iter()).map(|(p, a)| Vec3::new(p.x, lerp(y_s, y_n, a / total), p.y)).collect();
            // ring order runs north end -> ... -> south end? append north->south.
            ring_pts3 = Vec::new();
            let mut k = (last + 1) % n;
            let mut rest2 = Vec::new();
            loop {
                rest2.push(ring2[k]);
                k = (k + 1) % n;
                if k == first {
                    break;
                }
            }
            let rest = polyline_resample(&rest2, 6.0, false);
            let rest3 = self.grade(&rest, false, 0.09, 1.2);
            let start_is_south = rest3.first().map(|p| p.z).unwrap_or(0.0) > rest3.last().map(|p| p.z).unwrap_or(0.0);
            ring_pts3.extend(rest3);
            let mut sw = sw;
            if start_is_south {
                // rest goes south -> north, so continue north -> south
                sw.reverse();
            }
            ring_pts3.extend(sw.into_iter().skip(1));
        } else {
            let r = polyline_resample(&ring2, 6.0, true);
            ring_pts3 = self.grade(&r, true, 0.09, 1.2);
        }
        ease_corners(&mut ring_pts3, true, 11.0);
        self.carve_path(&ring_pts3, 5.0, 9.0, 0.12, true);
        self.paint_path(&ring_pts3, 5.0, 2.5, 0, true);
        self.roads.push(Road { pts: ring_pts3, width: 8.5, kind: RoadKind::Asphalt, closed: true });

        // --- Town roads: west gate down to the ring road, east gate to the lake.
        let town2 = Vec2::new(self.town.plaza.x, self.town.plaza.z);
        let ring = self.roads.last().unwrap().pts.clone();
        let (town_r, lake) = (self.town.radius, Vec2::new(self.lake_center.x, self.lake_center.z));
        // the town, the lake, the white village and the hill of the lookout are for others
        let taken = move |p: Vec2| {
            let l = (p - lake) / Vec2::new(98.0, 66.0);
            p.distance(town2) < town_r + 9.0 || l.length() < 1.0 || (p.x > 150.0 && p.x < 276.0 && p.y > -90.0) || p.distance(Vec2::new(300.0, -190.0)) < 34.0
        };
        let nearest_ring = |p: Vec2| -> Vec2 {
            ring.iter().map(|q| Vec2::new(q.x, q.z)).min_by(|a, b| a.distance(p).total_cmp(&b.distance(p))).unwrap()
        };
        let gates = self.town.gates.clone();
        let gate_w = gates.iter().min_by(|a, b| a.x.total_cmp(&b.x)).copied();
        let gate_s = gates.iter().max_by(|a, b| a.z.total_cmp(&b.z)).copied();
        let gate_e = gates.iter().max_by(|a, b| a.x.total_cmp(&b.x)).copied();
        if let Some(g) = gate_w {
            let g2 = Vec2::new(g.x, g.z);
            // straight out of the gate, then down to the coast road as the land allows
            let out = g2 + (g2 - town2).normalize() * 14.0;
            let mut p = self.find_way(Vec3::new(out.x, self.h(g2.x, g2.y), out.y), &ring, 1, taken).unwrap_or_else(|| vec![out, nearest_ring(out)]);
            p.insert(0, g2);
            let end = p.len() - 1;
            p[end] = nearest_ring(p[end]);
            let p3 = self.lane_down(&p, &ring, 0.12);
            self.carve_path(&p3, 3.6, 6.0, 0.1, false);
            self.paint_path(&p3, 3.6, 2.0, 0, false);
            self.roads.push(Road { pts: p3, width: 6.5, kind: RoadKind::Lane, closed: false });
        }
        if let Some(g) = gate_s {
            // a steep cart track: under the wall to where the cliff is lowest, then down to the lowland
            let g2 = Vec2::new(g.x, g.z);
            let out = g2 + (g2 - town2).normalize() * 7.0;
            let steep = |p: Vec2| p.distance(town2) < town_r + 4.5;
            let mut p = self.find_way(Vec3::new(out.x, self.h(g2.x, g2.y), out.y), &ring, 2, steep).unwrap_or_else(|| vec![out, nearest_ring(out)]);
            p.insert(0, g2);
            let end = p.len() - 1;
            p[end] = nearest_ring(p[end]);
            let p3 = self.lane_down(&p, &ring, 0.22);
            self.carve_path(&p3, 1.6, 3.0, 0.05, false);
            self.paint_path(&p3, 1.7, 1.2, 2, false);
            self.roads.push(Road { pts: p3, width: 3.2, kind: RoadKind::Dirt, closed: false });
        }
        if let Some(g) = gate_e {
            let g2 = Vec2::new(g.x, g.z);
            let ctrl = [g2, Vec2::new(-150.0, -150.0), lake + Vec2::new(-60.0, -75.0), lake + Vec2::new(40.0, -90.0), Vec2::new(150.0, -166.0)];
            let mut p = polyline_resample(&ctrl, 10.0, false);
            let last = p[p.len() - 1];
            let mut on = self.find_way(Vec3::new(last.x, self.h(last.x, last.y), last.y), &ring, 1, taken).unwrap_or_else(|| vec![last, nearest_ring(last)]);
            let end = on.len() - 1;
            on[end] = nearest_ring(on[end]);
            p.extend(on.into_iter().skip(1));
            let p3 = self.lane_down(&p, &ring, 0.1);
            self.carve_path(&p3, 3.6, 7.0, 0.1, false);
            self.paint_path(&p3, 3.6, 2.0, 0, false);
            self.roads.push(Road { pts: p3, width: 6.5, kind: RoadKind::Lane, closed: false });
        }
        // --- Harbour road: ring road -> harbour plaza.
        let hp = Vec2::new(self.harbor.plaza.x, self.harbor.plaza.z);
        let bay = Vec2::new(self.harbor.bay_center.x, self.harbor.bay_center.z);
        let r = nearest_ring(hp + (hp - bay).normalize() * 70.0);
        let p = polyline_resample(&[r, hp + (hp - bay).normalize() * 20.0, hp], 4.0, false);
        let p3 = self.grade_between(&p, &ring, [true, false], 0.12, 1.5);
        self.carve_path(&p3, 3.4, 5.0, 0.1, false);
        self.paint_path(&p3, 3.4, 2.0, 0, false);
        self.roads.push(Road { pts: p3, width: 6.5, kind: RoadKind::Lane, closed: false });

        // --- Falls road: from the ring road (south) up the west bank to the bunker forecourt.
        let bd = Vec2::new(self.bunker_door.x, self.bunker_door.z + 22.0);
        let start = nearest_ring(Vec2::new(-60.0, 330.0));
        let ctrl = [start, Vec2::new(-70.0, 250.0), Vec2::new(-60.0, 160.0), Vec2::new(-62.0, 90.0), bd];
        let p = polyline_resample(&ctrl, 4.0, false);
        let p3 = self.grade_between(&p, &ring, [true, false], 0.08, 1.5);
        self.carve_path(&p3, 3.2, 6.0, 0.1, false);
        // the lanes' banks must not lie on the coast road
        self.carve_path(&ring, 5.0, 1.5, 0.12, true);
        self.paint_path(&p3, 3.2, 2.0, 0, false);
        self.roads.push(Road { pts: p3, width: 6.0, kind: RoadKind::Lane, closed: false });
        self.clear_mouths(&ring);

        // Dirt paths: lakeshore loop, lookout trail, surf path.
        let lc = Vec2::new(self.lake_center.x, self.lake_center.z);
        let mut shore = Vec::new();
        for k in 0..48 {
            let a = k as f32 / 48.0 * std::f32::consts::TAU;
            let mut r = 0.4;
            // capped at 1.6: across the outlet the shore never rises, and the
            // loop must cross the channel there instead of running down the falls
            while r < 1.6 {
                let p = lc + Vec2::new(a.cos() * 82.0, a.sin() * 50.0) * r;
                if self.h(p.x, p.y) > LAKE_LEVEL + 0.8 {
                    break;
                }
                r += 0.02;
            }
            shore.push(lc + Vec2::new(a.cos() * 82.0, a.sin() * 50.0) * (r + 0.12));
        }
        let p = polyline_resample(&shore, 4.0, true);
        let p3: Vec<Vec3> = p.iter().map(|q| Vec3::new(q.x, self.h(q.x, q.y), q.y)).collect();
        self.paint_path(&p3, 1.3, 1.2, 2, true);
        self.roads.push(Road { pts: p3, width: 2.6, kind: RoadKind::Dirt, closed: true });

        // River crossings -> stone bridges.
        let river = self.river.clone();
        let roads = self.roads.clone();
        for road in roads.iter().filter(|r| matches!(r.kind, RoadKind::Asphalt | RoadKind::Lane)) {
            for w in road.pts.windows(2) {
                let (a, b) = (Vec2::new(w[0].x, w[0].z), Vec2::new(w[1].x, w[1].z));
                for (ri, rp) in river.iter().enumerate() {
                    let c = Vec2::new(rp.x, rp.z);
                    let (d, t) = seg_dist(c, a, b);
                    if d < 2.0 && self.bridges.iter().all(|(bc, _, _)| Vec2::new(bc.x, bc.z).distance(c) > 30.0) {
                        let y = lerp(w[0].y, w[1].y, t).max(rp.y + 3.0);
                        let dir = b - a;
                        self.bridges.push((Vec3::new(c.x, y, c.y), dir.x.atan2(dir.y), self.river_width[ri] + 8.0));
                    }
                }
            }
        }
    }

    fn build_tunnel_features(&mut self) {
        let t = self.tunnel.clone();
        // Domes: SW and SE.
        let mut domes = Vec::new();
        for a in [2.35f32, 0.75] {
            let p = t.point(a);
            domes.push(Vec3::new(p.x, self.h(p.x, p.z).max(t.y - 12.0), p.z));
        }
        // Trench the sea floor along the ring so the tube rests on a sand bed,
        // and below the domes.
        let ring: Vec<Vec3> = (0..360).map(|k| t.point(k as f32 / 360.0 * std::f32::consts::TAU)).collect();
        let bed = t.y - t.radius - 0.6;
        for w in ring.windows(2).chain(std::iter::once(&[ring[359], ring[0]][..])) {
            let (a, b) = (Vec2::new(w[0].x, w[0].z), Vec2::new(w[1].x, w[1].z));
            self.edit(a.min(b) - Vec2::splat(14.0), a.max(b) + Vec2::splat(14.0), |old, p| {
                let (d, _) = seg_dist(p, a, b);
                let k = 1.0 - smoothstep(4.0, 12.0, d);
                if old > bed { lerp(old, bed, k * 0.9) } else { lerp(old, bed, k) }
            });
        }
        for d in &domes {
            let c = Vec2::new(d.x, d.z);
            self.edit(c - Vec2::splat(30.0), c + Vec2::splat(30.0), |old, p| {
                let k = 1.0 - smoothstep(t.dome_radius, t.dome_radius + 12.0, p.distance(c));
                lerp(old, bed, k)
            });
        }
        // and under the glass floor of the round hall
        let hub = t.point(crate::sea_door::HUB_T);
        let c = Vec2::new(hub.x, hub.z);
        self.edit(c - Vec2::splat(18.0), c + Vec2::splat(18.0), |old, p| lerp(old, bed, 1.0 - smoothstep(8.0, 16.0, p.distance(c))));
        let domes = domes.into_iter().map(|d| Vec3::new(d.x, bed, d.z)).collect();
        self.tunnel.domes = domes;
    }

    fn place_landmarks(&mut self) {
        // Lookout on the NE hill top.
        let mut best = (Vec2::new(300.0, -190.0), f32::MIN);
        for dz in -30..=30 {
            for dx in -30..=30 {
                let p = Vec2::new(300.0 + dx as f32 * 2.0, -190.0 + dz as f32 * 2.0);
                let h = self.h(p.x, p.y);
                if h > best.1 {
                    best = (p, h);
                }
            }
        }
        self.lookout = Vec3::new(best.0.x, best.1, best.0.y);
        // Weather spire on the plateau east of the lake, near the cliff edge.
        let sp = Vec2::new(150.0, cliff_z(150.0) - 30.0);
        self.spire = Vec3::new(sp.x, self.h(sp.x, sp.y), sp.y);
        // Trails to both.
        let lc = Vec2::new(self.lake_center.x, self.lake_center.z);
        for target in [best.0, sp] {
            let ctrl = [lc + Vec2::new(70.0, -20.0), (lc + target) * 0.5 + Vec2::new(10.0, -25.0), target];
            let p = polyline_resample(&ctrl, 3.0, false);
            let p3: Vec<Vec3> = p.iter().map(|q| Vec3::new(q.x, self.h(q.x, q.y), q.y)).collect();
            self.paint_path(&p3, 1.2, 1.0, 2, false);
            self.roads.push(Road { pts: p3, width: 2.4, kind: RoadKind::Dirt, closed: false });
        }
        // SW surf beach: the sandy bay at a ~ 2.30.
        let a = 2.30f32;
        let d = Vec2::new(a.cos(), a.sin());
        let mut r = 0.4;
        while coast_s(d.x * r * RX, d.y * r * RZ) > 0.0 {
            r += 0.002;
        }
        let p = Vec2::new(d.x * r * RX, d.y * r * RZ);
        self.surf_beach = Vec3::new(p.x, 0.0, p.y);
        self.surf_dir = Vec2::new(d.x / RX, d.y / RZ).normalize();
        // Sea stacks off the rocky headlands.
        let stacks = [(-0.25f32, 1.13, 26.0, 9.0), (-0.35, 1.18, 18.0, 6.0), (2.95, 1.12, 30.0, 10.0), (3.05, 1.2, 16.0, 6.0), (-1.2, 1.14, 22.0, 8.0)];
        for (a, rr, top, rad) in stacks {
            let p = Vec2::new(a.cos() * RX * rr, a.sin() * RZ * rr);
            let base = self.h(p.x, p.y);
            self.sea_stacks.push((Vec3::new(p.x, base, p.y), top, rad));
        }
    }

    /// Trodden ground and no plants where the cave opens.
    fn clear_cave_mouth(&mut self, site: crate::cave::Site) {
        for j in 0..self.masks.nz {
            for i in 0..self.masks.nx {
                let w = self.masks.world(i, j) - site.foot;
                if w.length_squared() > 900.0 {
                    continue;
                }
                let (s, l) = (w.dot(site.into), w.perp_dot(site.into).abs());
                let wander = crate::noise::fbm(Vec2::new(w.x * 0.35, w.y * 0.35), 2, 77) * 1.2;
                let near = 1.0 - smoothstep(4.0, 6.0, l + wander + (s - 1.0).max((1.0 - s) * 0.35).max(0.0));
                let path = (1.0 - smoothstep(0.9, 1.9, l + wander)) * (1.0 - smoothstep(-2.0, 2.0, s));
                let k = j * self.masks.nx + i;
                let m = &mut self.masks.data[k];
                m[2] = m[2].max(near.max(path));
                self.clear.data[k] = self.clear.data[k].max(1.0 - smoothstep(6.0, 7.5, l + (s - 2.0).abs() * 0.5)).max(path);
            }
        }
    }

    /// Open the mine: bare ground at its mouths and a footpath to each from the nearest road or trail.
    pub(crate) fn open_mine(&mut self, fields: &[Field]) {
        let sites = crate::cave::mine::sites();
        self.mine = Some(sites);
        for site in sites {
            let way = crate::cave::mine::way_in(self, &site);
            self.clear_cave_mouth(site);
            for (n, w) in way.windows(2).enumerate() {
                let c = ((w[0] - self.masks.world(0, 0)) / CELL).round();
                for (dx, dz) in (-3i32..=3).flat_map(|z| (-3i32..=3).map(move |x| (x, z))) {
                    let (i, j) = (c.x as i32 + dx, c.y as i32 + dz);
                    let k = (j.max(0) as usize * self.masks.nx + i.max(0) as usize).min(self.masks.data.len() - 1);
                    let q = self.masks.world(k % self.masks.nx, k / self.masks.nx);
                    let ab = w[1] - w[0];
                    let off = q.distance(w[0] + ab * ((q - w[0]).dot(ab) / ab.length_squared()).clamp(0.0, 1.0));
                    let half = 0.55 + 0.25 * crate::noise::fbm(Vec2::new(n as f32 * 0.21, 3.0), 2, 91);
                    let worn = 1.0 - smoothstep(half, half + 1.0, off);
                    self.masks.data[k][2] = self.masks.data[k][2].max(worn * 0.9);
                    self.clear.data[k] = self.clear.data[k].max(1.0 - smoothstep(half + 0.8, half + 2.0, off));
                }
            }
        }
        self.paint_forest(fields);
    }
}

impl Default for Layout {
    fn default() -> Self {
        Self::new()
    }
}

