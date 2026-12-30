// SPDX-License-Identifier: MPL-2.0
//! CaveForge: caverns, karst passages, lava tubes, slot canyons and hewn tunnels.
//!
//! You draw the route a player walks and the rooms on it. The cook makes the rock around it in
//! the order nature would: water, lava or picks open the hollow; blocks fall out along beds and
//! joints and lie on the floor; seeping water grows dripstone where it really would drip. The
//! walking room along every route stays free, and [`Walk`] says how much of it there is.
//!
//! ```
//! use bevy_math::Vec3;
//! use foreplay_caves::{CaveKind, CaveSpec, Stop, carve};
//! let mut spec = CaveSpec::new(CaveKind::Karst, 7);
//! spec.cell = 0.25;
//! spec.routes.push(vec![
//!     Stop::new(Vec3::ZERO, 1.2, 2.6),
//!     Stop::new(Vec3::new(1.0, 0.2, 9.0), 1.6, 3.4),
//! ]);
//! let cave = carve(&spec, None).unwrap();
//! assert!(cave.walk.ok(&spec.walker));
//! assert!(!cave.tiles.is_empty());
//! ```

mod drip;
mod lathe;
pub mod light;
mod rock;
mod shaft;
mod space;
mod spec;
mod thin;
mod works;

use bevy_math::Vec3;
use foreplay_quarry::grid::{Grid, layers};
use foreplay_quarry::mesh::{Soup, coarser_held, nets};
use foreplay_quarry::noise::{Rng, fbm, noise, smooth};
use foreplay_quarry::{Rock, StoneSpec, quarry};
use space::{Space, join};
pub use spec::{CaveKind, CaveSpec, Layer, Pool, Room, Shaft, Stop, Walker, Works};

/// The surface look, WGSL: `cave_look(...)`. Paste [`foreplay_quarry::ROCK_LOOK_WGSL`] before it.
pub const CAVE_LOOK_WGSL: &str = include_str!("../shaders/cave_look.wgsl");

/// 48 bytes. Every channel runs 0..1.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "render", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    /// Hardness of the bed.
    pub bed: f32,
    /// How lately the rock broke here; on a growth, the way from its foot to its tip.
    pub fresh: f32,
    /// Open air around the point.
    pub open: f32,
    /// Calcite laid over the rock. In a mined tunnel, 1 where it was blasted.
    pub calcite: f32,
    pub wet: f32,
    /// Clay, sand and grit of the floor.
    pub dirt: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Part {
    #[default]
    Wall,
    Dripstone,
    Water,
    /// Posts, caps, boards and sleepers of a mined tunnel. The channels hold the wood's own
    /// frame: see [`works`].
    Timber,
    /// Rails.
    Iron,
}

/// A mesh, counter-clockwise seen from the air.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Piece {
    pub part: Part,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

/// A block of wall, ceiling and floor to draw or skip as one. Levels are finest first, and tiles
/// at different levels meet without cracks. The last level is a good collision mesh.
#[derive(Clone, Debug, Default)]
pub struct Tile {
    pub lo: Vec3,
    pub hi: Vec3,
    pub levels: Vec<Piece>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Growth {
    Straw,
    Stalactite,
    Stalagmite,
    Column,
    Curtain,
    /// Lava that dripped from the roof of its tube and froze.
    LavaDrip,
}

/// One growth, for drip sounds, falling drops, breaking or collision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Formation {
    pub kind: Growth,
    /// Where it hangs from, or stands on.
    pub at: Vec3,
    pub length: f32,
    pub radius: f32,
}

/// A loose stone: `cave.kit[kit]`, turned about y, scaled, standing at `at`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Loose {
    pub kit: usize,
    pub at: Vec3,
    pub yaw: f32,
    pub scale: f32,
}

/// Columns of ground that the cave's own mesh replaces: leave the terrain out there.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hole {
    pub origin: [f32; 2],
    pub cell: f32,
    pub n: [usize; 2],
    pub open: Vec<bool>,
}

impl Hole {
    #[must_use]
    pub fn at(&self, x: f32, z: f32) -> bool {
        let i = ((x - self.origin[0]) / self.cell).round();
        let j = ((z - self.origin[1]) / self.cell).round();
        if i < 0.0 || j < 0.0 || i >= self.n[0] as f32 || j >= self.n[1] as f32 {
            return false;
        }
        self.open[i as usize + self.n[0] * j as usize]
    }
}

/// What the walker finds along the routes, measured on the finished cave.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Walk {
    /// Least distance from the route to a wall at knee to head height.
    pub narrowest: f32,
    /// Least height over the route.
    pub lowest: f32,
    /// Largest rise or fall of the floor over 0.3 m of route.
    pub steepest: f32,
}

impl Walk {
    /// Whether the walker fits all the way.
    #[must_use]
    pub fn ok(&self, w: &Walker) -> bool {
        self.narrowest >= w.half_width * 0.9
            && self.lowest >= w.height * 0.97
            && self.steepest <= w.step
    }
}

/// Two posts and the cap on them, as lines through their middles: what a body or a camera meets,
/// and where a lantern can hang. The rock's grid does not hold them.
#[derive(Clone, Copy, Debug)]
pub struct TimberSet {
    /// Foot and head of each post.
    pub posts: [[Vec3; 2]; 2],
    pub cap: [Vec3; 2],
    pub post_radius: f32,
    pub cap_radius: f32,
}

#[derive(Clone, Debug)]
pub struct Cave {
    pub tiles: Vec<Tile>,
    /// Levels of detail of each growth, finest first, in the order of `formations`.
    pub dripstone: Vec<Vec<Piece>>,
    pub formations: Vec<Formation>,
    /// Still water of the pools, flat at each level.
    pub water: Piece,
    /// Levels of detail of each thing the miners left, finest first. None of it is in `grid`.
    pub works: Vec<Vec<Piece>>,
    pub sets: Vec<TimberSet>,
    pub kit: Vec<Rock>,
    pub stones: Vec<Loose>,
    pub hole: Hole,
    pub walk: Walk,
    /// Rock that fell from the ceilings, cubic metres.
    pub fallen: f32,
    /// Distances to the nearest surface, positive in the air: cameras, sound, light.
    pub grid: Grid,
}

/// Height of the ground above a place, for a cave that opens to the surface.
/// The same coordinates must give the same height throughout a cook. Columns share samples.
pub type Ground<'a> = &'a (dyn Fn(f32, f32) -> f32 + Sync);

/// Most grid cells a cook will take on.
const MOST_CELLS: f64 = 160.0e6;

/// Cook a cave. With `ground`, routes and shafts that come out of it get their mouths cut.
///
/// # Errors
/// When the spec is out of range or the cave would need too many cells.
#[allow(clippy::too_many_lines)]
pub fn carve(spec: &CaveSpec, ground: Option<Ground>) -> Result<Cave, String> {
    spec.check()?;
    let h = spec.cell;
    let off = Rng::new(spec.seed ^ 0x0FF5).offset();
    let (mut lo, hi) = bounds(spec, ground);
    let whole = lo;
    // room for the dips in the floor
    lo.y -= 1.4 * spec.swell;
    let cells = ((hi - lo) / h).as_dvec3();
    if cells.x * cells.y * cells.z > MOST_CELLS {
        return Err(format!(
            "{:.0} million cells: use a cell of {:.2} or split the cave",
            cells.x * cells.y * cells.z / 1.0e6,
            f64::from(h) * (cells.x * cells.y * cells.z / MOST_CELLS).cbrt()
        ));
    }
    let space = Space::new(spec, off, lo, hi);
    let blocks = rock::Blocks::new(spec, &space, whole, hi);
    let walls = rock::Walls {
        spec,
        blocks: &blocks,
        off,
    };

    let mut g = Grid::new(lo, hi, h);
    // Most of the box is plain rock or plain air: ask once per 5 cells there.
    let wide = 5.0 * h;
    let mut plain = Grid::new(lo - Vec3::splat(wide * 0.5), hi + Vec3::splat(wide), wide);
    plain.update(|p, _, _| {
        let s = space.at(p);
        let reach = wide * 1.2;
        if s.vault < -2.8 - reach {
            s.vault
        } else if s.vault.min(s.floor) > 0.9 + reach {
            s.vault.min(s.floor)
        } else {
            f32::NAN
        }
    });
    let columns = ground.map(|f| GroundColumns::new(&g, f));
    g.update(|p, k, _| {
        let c = ((p - plain.origin) / wide).round();
        let far = plain.at(c.x as usize, c.y as usize, c.z as usize);
        if !far.is_nan() {
            return columns.as_ref().map_or(far, |c| far.max(c.over(k, p)));
        }
        let s = space.at(p);
        let mut d = s.vault;
        if d > -2.6 {
            if d < (spec.bed * 2.5).max(1.5) {
                d = walls.at(p, &s);
            }
            // grit on the floor
            let q = p + off;
            let grit = 0.040 * noise(q * 2.7) + 0.026 * noise(q * 5.3) + 0.014 * noise(q * 10.0);
            d = -join(-d, -(s.floor + grit), 0.12);
            if s.clear > -0.2 {
                d = join(d, s.clear, 0.10);
            }
        }
        columns.as_ref().map_or(d, |c| d.max(c.over(k, p)))
    });
    tidy(&mut g, spec);
    // proud corners wear back a little
    let proud = g.solid((h * 2.5).max(0.14));
    let wear = if spec.kind == CaveKind::Hewn {
        0.10 - 0.06 * spec.blasted
    } else {
        0.22
    };
    let n = g.n;
    layers(&mut g.v, n[0] * n[1], |z, l| {
        for (d, s) in l.iter_mut().zip(&proud[z * n[0] * n[1]..]) {
            if d.abs() < 4.0 * h {
                *d += wear * (0.40 - s).max(0.0);
            }
        }
    });
    drop(proud);

    let drip = drip::grow(spec, &space, &g, off, |p| blocks.bed(p).2);
    let coat = drip.coat;
    layers(&mut g.v, n[0] * n[1], |z, l| {
        for (d, c) in l.iter_mut().zip(&coat[z * n[0] * n[1]..]) {
            if c.is_finite() {
                *d = -join(-*d, -*c, 0.07);
            }
        }
    });

    if let Some(c) = &columns {
        g.update(|p, k, d| if d < 0.0 { d.max(c.over(k, p)) } else { d });
    }

    let hole = hole(&g, columns.as_ref());
    drop(columns);
    let mut skin = nets(&g);
    if let Some(f) = ground {
        // the terrain draws the ground itself, away from the mouths
        let keep: Vec<u32> = skin
            .i
            .chunks_exact(3)
            .filter(|t| {
                let c = t.iter().map(|k| skin.p[*k as usize]).sum::<Vec3>() / 3.0;
                c.y < f(c.x, c.z) - 1.5 * h || hole.at(c.x, c.z)
            })
            .flatten()
            .copied()
            .collect();
        skin.i = keep;
    }
    let (stones, kit) = rubble(spec, &space, &g, &blocks.fallen)?;
    let look = Look::new(spec, &space, &blocks, &g, &coat, off);
    let tiles = tiles(spec, &skin, &look);
    let mut dripstone = drip.pieces;
    for p in dripstone.iter_mut().flatten() {
        for v in &mut p.vertices {
            v.open = look.open(Vec3::from(v.pos) + Vec3::from(v.normal) * h);
        }
    }
    let walk = walk(spec, &g);
    let (works, sets) = works::build(spec, &space, &g, |p| look.open(p));
    Ok(Cave {
        tiles,
        dripstone,
        formations: drip.formations,
        water: water(&space, &g),
        works,
        sets,
        kit,
        stones,
        hole,
        walk,
        fallen: blocks
            .fallen
            .iter()
            .map(|(_, s)| s.x * s.y * s.z)
            .sum::<f32>()
            + 0.0,
        grid: g,
    })
}

/// The two grid passes and the mouth cut share x/z coordinates. Sample the ground and its
/// finite differences just once per column. Keep the divisor to preserve the original rounding.
struct GroundColumns<'a> {
    height: Ground<'a>,
    nx: usize,
    layer: usize,
    surface: Vec<[f32; 2]>,
}

impl<'a> GroundColumns<'a> {
    fn new(g: &Grid, f: Ground<'a>) -> Self {
        Self::bounded(g, f, (32 << 20) / size_of::<[f32; 2]>())
    }

    fn bounded(g: &Grid, f: Ground<'a>, max_columns: usize) -> Self {
        let [nx, ny, nz] = g.n;
        let mut surface = vec![[0.0; 2]; nx * nz.min(max_columns / nx)];
        let top = g.point(0, ny - 1, 0).y;
        layers(&mut surface, nx, |z, row| {
            for (x, column) in row.iter_mut().enumerate() {
                let p = g.point(x, 0, z);
                let height = f(p.x, p.z);
                // Outside the cutoff even at the nearest end of the column, the old pass
                // never queried neighbours. Keep its sampling domain, including at edges.
                let slope = if p.y - height > 12.0 || top - height < -12.0 {
                    1.0
                } else {
                    Self::slope(f, p)
                };
                *column = [height, slope];
            }
        });
        Self {
            height: f,
            nx,
            layer: nx * ny,
            surface,
        }
    }

    fn slope(f: Ground, p: Vec3) -> f32 {
        let e = 0.1;
        let dx = (f(p.x + e, p.z) - f(p.x - e, p.z)) / (2.0 * e);
        let dz = (f(p.x, p.z + e) - f(p.x, p.z - e)) / (2.0 * e);
        (1.0 + dx * dx + dz * dz).sqrt()
    }

    fn over(&self, index: usize, p: Vec3) -> f32 {
        let column = self
            .surface
            .get(index % self.nx + self.nx * (index / self.layer));
        let dy = p.y - column.map_or_else(|| (self.height)(p.x, p.z), |c| c[0]);
        if dy.abs() > 12.0 {
            dy
        } else {
            dy / column.map_or_else(|| Self::slope(self.height, p), |c| c[1])
        }
    }
}

/// Reference sampler for arbitrary mesh vertices and for verifying cached columns.
#[cfg(test)]
fn over(f: Ground, p: Vec3) -> f32 {
    let y = p.y - f(p.x, p.z);
    if y.abs() > 12.0 {
        return y;
    }
    let e = 0.1;
    let dx = (f(p.x + e, p.z) - f(p.x - e, p.z)) / (2.0 * e);
    let dz = (f(p.x, p.z + e) - f(p.x, p.z - e)) / (2.0 * e);
    y / (1.0 + dx * dx + dz * dz).sqrt()
}

#[cfg(test)]
#[test]
fn ground_columns_match_per_cell_sampling_across_the_slope_cutoff() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let g = Grid::new(
        Vec3::new(-2.0, -15.0, 0.0),
        Vec3::new(2.0, 15.0, 1.75),
        0.25,
    );
    let calls = AtomicUsize::new(0);
    let height = |x: f32, z: f32| 0.7 * x + z * x * 0.3 + z.abs() * 0.2;
    let counted = |x, z| {
        calls.fetch_add(1, Ordering::Relaxed);
        height(x, z)
    };
    let columns = GroundColumns::new(&g, &counted);
    let limited = GroundColumns::bounded(&g, &height, g.n[0]);
    for k in 0..g.v.len() {
        let p = g.place(k);
        let old = over(&height, p);
        assert_eq!(columns.over(k, p).to_bits(), old.to_bits());
        assert_eq!(limited.over(k, p).to_bits(), old.to_bits());
    }
    assert_eq!(calls.load(Ordering::Relaxed), g.n[0] * g.n[2] * 5);
    let far = GroundColumns::new(&g, &|x, z| {
        assert_eq!((x * 4.0).fract(), 0.0);
        assert_eq!((z * 4.0).fract(), 0.0);
        100.0
    });
    assert_eq!(far.over(0, g.origin), g.origin.y - 100.0);
}

fn bounds(spec: &CaveSpec, ground: Option<Ground>) -> (Vec3, Vec3) {
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    let mut add = |a: Vec3, b: Vec3| {
        lo = lo.min(a);
        hi = hi.max(b);
    };
    for s in spec.routes.iter().flat_map(|r| space::curve(r)) {
        let side = match spec.kind {
            CaveKind::Slot => 2.6,
            _ => 1.6,
        };
        let w = s.half_width * side;
        let top = match (spec.kind, ground) {
            (CaveKind::Slot, Some(f)) => s.height.min(f(s.at.x, s.at.z) - s.at.y + 1.0),
            _ => s.height * 1.1,
        };
        add(
            s.at - Vec3::new(w, 0.3, w),
            s.at + Vec3::new(w, top.max(0.5), w),
        );
    }
    for r in &spec.rooms {
        let s = r.size * Vec3::new(0.6, 0.0, 0.6);
        let deep = r.pool.map_or(0.3, |p| p.depth + 0.3);
        add(
            r.at - s - Vec3::Y * deep,
            r.at + s + Vec3::Y * r.size.y * 1.1,
        );
    }
    for s in &spec.shafts {
        let r = s.radius * 1.8;
        let top = ground.map_or(s.at.y + 4.0, |f| f(s.at.x, s.at.z) + 0.8);
        add(
            s.at - Vec3::splat(r),
            Vec3::new(s.at.x + r, top.max(s.at.y), s.at.z + r),
        );
    }
    let m = Vec3::new(1.0, 0.7, 1.0) + Vec3::splat(spec.breakdown * spec.bed);
    (lo - m, hi + m + Vec3::Y * spec.breakdown * spec.bed)
}

/// Fills air pockets nobody can reach and removes rock that hangs on nothing.
fn tidy(g: &mut Grid, spec: &CaveSpec) {
    let [nx, ny, nz] = g.n;
    let mut seen = vec![0u8; g.v.len()];
    let mut stack: Vec<usize> = Vec::new();
    // 1: air that joins a route or the border; 2: rock that joins the border
    for (i, s) in seen.iter_mut().enumerate() {
        let (x, y, z) = (i % nx, i / nx % ny, i / (nx * ny));
        if x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz {
            *s = if g.v[i] > 0.0 { 1 } else { 2 };
            stack.push(i);
        }
    }
    for s in spec.routes.iter().flat_map(|r| space::curve(r)) {
        let q = ((s.at + Vec3::Y * 1.0 - g.origin) / g.h).round();
        let i = q.x as usize + nx * (q.y as usize + ny * q.z as usize);
        if i < seen.len() && seen[i] == 0 && g.v[i] > 0.0 {
            seen[i] = 1;
            stack.push(i);
        }
    }
    while let Some(k) = stack.pop() {
        let (x, y, z) = (k % nx, k / nx % ny, k / (nx * ny));
        let mut go = |ok: bool, q: usize| {
            if ok && seen[q] == 0 && (g.v[q] > 0.0) == (g.v[k] > 0.0) {
                seen[q] = seen[k];
                stack.push(q);
            }
        };
        go(x > 0, k.wrapping_sub(1));
        go(x + 1 < nx, k + 1);
        go(y > 0, k.wrapping_sub(nx));
        go(y + 1 < ny, k + nx);
        go(z > 0, k.wrapping_sub(nx * ny));
        go(z + 1 < nz, k + nx * ny);
    }
    for (d, s) in g.v.iter_mut().zip(seen) {
        if s == 0 {
            *d = -*d;
        }
    }
}

fn hole(g: &Grid, columns: Option<&GroundColumns>) -> Hole {
    let Some(c) = columns else {
        return Hole::default();
    };
    let [nx, ny, nz] = g.n;
    let top = g.point(0, ny - 1, 0).y;
    let mut cut = Vec::new();
    for z in 0..nz {
        for x in 0..nx {
            let p = g.point(x, 0, z);
            let height = c
                .surface
                .get(x + nx * z)
                .map_or_else(|| (c.height)(p.x, p.z), |v| v[0]);
            let y = height - 1.5 * g.h - 0.05;
            if y > g.origin.y && y < top && g.sample(Vec3::new(p.x, y, p.z)) > 0.0 {
                cut.push((x as isize, z as isize));
            }
        }
    }
    let mut open = vec![false; nx * nz];
    let r = (1.3 / g.h).ceil() as isize;
    for (x, z) in cut {
        // only the rim of the cut has something to reach
        for dz in -r..=r {
            for dx in -r..=r {
                let (i, j) = (x + dx, z + dz);
                if dx * dx + dz * dz <= r * r
                    && i >= 0
                    && j >= 0
                    && i < nx as isize
                    && j < nz as isize
                {
                    open[i as usize + nx * j as usize] = true;
                }
            }
        }
    }
    Hole {
        origin: [g.origin.x, g.origin.z],
        cell: g.h,
        n: [nx, nz],
        open,
    }
}

/// Everything a wall vertex wants to know.
struct Look<'a> {
    spec: &'a CaveSpec,
    space: &'a Space<'a>,
    blocks: &'a rock::Blocks,
    g: &'a Grid,
    coat: &'a [f32],
    off: Vec3,
    shut: [Vec<f32>; 3],
}

impl<'a> Look<'a> {
    fn new(
        spec: &'a CaveSpec,
        space: &'a Space,
        blocks: &'a rock::Blocks,
        g: &'a Grid,
        coat: &'a [f32],
        off: Vec3,
    ) -> Self {
        Self {
            spec,
            space,
            blocks,
            g,
            coat,
            off,
            shut: [0.12, 0.40, 1.1].map(|r: f32| g.solid(r.max(g.h * 1.6))),
        }
    }
    fn open(&self, p: Vec3) -> f32 {
        self.shut
            .iter()
            .map(|v| 1.0 - (self.g.sample_of(v, p) - 0.5).max(0.0) * 1.7)
            .product::<f32>()
            .clamp(0.0, 1.0)
    }
    fn vertex(&self, p: Vec3, n: Vec3) -> Vertex {
        let q = p + self.off;
        let (bed, _, joint) = self.blocks.bed(p);
        let i = ((p - self.g.origin) / self.g.h).round();
        let i = i.x as usize + self.g.n[0] * (i.y as usize + self.g.n[1] * i.z as usize);
        let coat = self.coat[i.min(self.coat.len() - 1)];
        let mut calcite = smooth(self.g.h * 1.6, 0.0, coat);
        let s = self.space.at(p);
        let loam = noise(q * 1.1);
        let dirt = smooth(0.30 + 0.20 * loam, 0.06, s.floor) * smooth(0.35, 0.75, n.y);
        let pool = self.space.water(p.x, p.z).map_or(9.0, |y| p.y - y);
        let mut wet = smooth(0.10 + 0.06 * loam, 0.0, pool);
        if self.spec.kind == CaveKind::Karst {
            // a thin film of calcite stains the walls below the damp places
            let damp = 0.5 + 0.9 * noise(q * 0.21) + 0.45 * noise(q * 0.75);
            let runs = fbm(Vec3::new(q.x * 2.2, q.y * 0.35, q.z * 2.2), 3, 0.5);
            let film = self.spec.drip * smooth(0.45, 1.0, damp + 0.6 * runs) * (1.0 - dirt);
            calcite = calcite.max(0.75 * film);
            wet = wet
                .max(self.spec.drip * smooth(0.30, 0.85, damp + 0.3 * runs))
                .max(0.7 * calcite);
            if pool < 0.35 {
                // rims and pool beds are calcite too
                calcite = calcite.max(smooth(0.35, 0.05, pool));
            }
        }
        if self.spec.kind == CaveKind::Hewn {
            calcite = s.blast;
        }
        Vertex {
            pos: p.to_array(),
            normal: n.to_array(),
            bed,
            fresh: smooth(0.10, 0.0, joint) * 0.5 + 0.25 * noise(q * 0.4).max(0.0),
            open: self.open(p),
            calcite,
            wet: wet.clamp(0.0, 1.0),
            dirt: if self.spec.kind == CaveKind::Hewn {
                dirt
            } else {
                dirt * (1.0 - calcite)
            },
        }
    }
}

/// Cuts the skin into blocks and thins each.
fn tiles(spec: &CaveSpec, skin: &Soup, look: &Look) -> Vec<Tile> {
    let normals = skin.normals();
    let mut vertices = vec![Vertex::default(); skin.p.len()];
    layers(&mut vertices, 512, |c, l| {
        for (k, v) in l.iter_mut().enumerate() {
            let i = c * 512 + k;
            *v = look.vertex(skin.p[i], normals[i]);
        }
    });
    let edge = (spec.cell * 80.0).max(4.0);
    let mut by: std::collections::BTreeMap<[i32; 3], Vec<u32>> = std::collections::BTreeMap::new();
    // how many tiles use each vertex: more than one means a seam
    let mut owner = vec![None; skin.p.len()];
    let mut seam = vec![false; skin.p.len()];
    for t in skin.i.chunks_exact(3) {
        let c = t.iter().map(|k| skin.p[*k as usize]).sum::<Vec3>() / 3.0;
        let c = (c / edge).floor();
        let key = [c.x as i32, c.y as i32, c.z as i32];
        for &k in t {
            match owner[k as usize] {
                None => owner[k as usize] = Some(key),
                Some(o) => seam[k as usize] |= o != key,
            }
        }
        by.entry(key).or_default().extend_from_slice(t);
    }
    // an open rim must hold still as well, or the mouth would pull away from the terrain
    let mut rim: std::collections::HashMap<(u32, u32), i32> = std::collections::HashMap::new();
    for t in skin.i.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *rim.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    for ((a, b), n) in rim {
        if n == 1 {
            seam[a as usize] = true;
            seam[b as usize] = true;
        }
    }
    let mut out: Vec<(Vec<u32>, Tile)> = by.into_values().map(|i| (i, Tile::default())).collect();
    layers(&mut out, 1, |_, l| {
        let (index, tile) = &mut l[0];
        let mut map = std::collections::HashMap::new();
        let mut from = Vec::new();
        for i in index.iter_mut() {
            *i = *map.entry(*i).or_insert_with(|| {
                from.push(*i);
                from.len() as u32 - 1
            });
        }
        let first = Piece {
            part: Part::Wall,
            vertices: from.iter().map(|k| vertices[*k as usize]).collect(),
            indices: std::mem::take(index),
        };
        let soup = Soup {
            p: from.iter().map(|k| skin.p[*k as usize]).collect(),
            i: first.indices.clone(),
        };
        let held: Vec<bool> = from.iter().map(|k| seam[*k as usize]).collect();
        let full = soup.i.len() / 3;
        let targets: Vec<usize> = (1..spec.levels)
            .map(|k| full / 6usize.pow(k))
            .filter(|t| *t > 40)
            .collect();
        tile.lo = soup.p.iter().copied().fold(Vec3::INFINITY, Vec3::min);
        tile.hi = soup.p.iter().copied().fold(Vec3::NEG_INFINITY, Vec3::max);
        tile.levels = vec![first];
        if !targets.is_empty() {
            for s in coarser_held(&soup, &targets, spec.cell * 1.5, &held) {
                let n = s.normals();
                let vertices = s.p.iter().zip(n).map(|(p, n)| look.vertex(*p, n)).collect();
                tile.levels.push(Piece {
                    part: Part::Wall,
                    vertices,
                    indices: s.i,
                });
            }
        }
    });
    out.into_iter().map(|(_, t)| t).collect()
}

/// Blocks from the ceiling, and smaller stones between them and along the walls.
fn rubble(
    spec: &CaveSpec,
    space: &Space,
    g: &Grid,
    fallen: &[(Vec3, Vec3)],
) -> Result<(Vec<Loose>, Vec<Rock>), String> {
    let mut out = Vec::new();
    if spec.rubble <= 0.0 {
        return Ok((out, Vec::new()));
    }
    let mut r = Rng::new(spec.seed ^ 0x5705E);
    let shapes = [
        (1.0, 0.62, 0.80),
        (1.0, 0.45, 0.62),
        (0.9, 0.80, 1.0),
        (1.0, 0.36, 0.85),
        (0.7, 0.66, 1.0),
        (1.0, 0.52, 0.55),
    ];
    // Cook all 6 loose-stone prototypes concurrently in deterministic order.
    let kit = std::thread::scope(|sc| {
        let jobs: Vec<_> = shapes
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let mut t = StoneSpec::new(
                    spec.rock,
                    Vec3::new(s.0, s.1, s.2),
                    spec.seed.wrapping_add(i as u64 * 77),
                );
                t.wear = 0.12 + 0.05 * i as f32;
                t.buried = 0.18;
                t.cells = 56;
                sc.spawn(move || quarry(&t))
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().expect("rubble rock"))
            .collect::<Result<Vec<_>, _>>()
    })?;
    let mut put = |r: &mut Rng, p: Vec3, size: f32| {
        let q = Vec3::new(p.x, p.y + size * 0.3, p.z);
        let far = space.route(p) - size * 0.5;
        if g.sample(q) < size * 0.12 || (size > 0.05 && far < spec.walker.half_width) {
            return;
        }
        out.push(Loose {
            kit: (r.f() * 6.0) as usize % 6,
            at: p - Vec3::Y * 0.04 * size,
            yaw: r.range(0.0, std::f32::consts::TAU),
            scale: size,
        });
    };
    let drop = |p: Vec3| {
        let mut y = p.y;
        while y > g.origin.y + g.h {
            let q = Vec3::new(p.x, y, p.z);
            let d = g.sample(q);
            // start inside the gap the block left, stop on the floor
            if d < 0.0 && space.at(q).floor < 0.8 {
                return Some(Vec3::new(p.x, y - d, p.z));
            }
            y -= d.abs().max(g.h * 0.4);
        }
        None
    };
    for (c, s) in fallen {
        let share = 0.35 + 0.65 * spec.rubble;
        if r.f() > share {
            continue;
        }
        let at = *c + Vec3::new(r.s(), 0.0, r.s()) * 0.8;
        if let Some(p) = drop(at) {
            let size = s.max_element() * r.range(0.45, 0.95);
            put(&mut r, p, size.min(2.2));
            // a block breaks when it lands
            for _ in 0..(8.0 * spec.rubble) as usize {
                let a = Vec3::new(r.s(), 0.0, r.s()) * (size * 0.6 + 0.5);
                if let Some(p) = drop(p + a + Vec3::Y * 0.5) {
                    let small = size * 0.5 * r.f() * r.f() + 0.04;
                    put(&mut r, p, small);
                }
            }
        }
    }
    let [nx, ny, nz] = g.n;
    for z in 2..nz - 2 {
        for x in 2..nx - 2 {
            for y in 1..ny - 2 {
                if !(g.at(x, y, z) <= 0.0 && g.at(x, y + 1, z) > 0.0) {
                    continue;
                }
                let p = g.point(x, y, z);
                // thicker at the foot of the walls
                let foot = smooth(1.4, 0.3, g.sample(p + Vec3::Y * 0.9));
                let clump = smooth(-0.1, 0.6, noise(p * 0.5) + 0.4 * noise(p * 1.7));
                let odds = g.h * g.h * spec.rubble * (12.0 + 26.0 * foot) * clump * 1.6;
                if r.f() < odds {
                    let s = space.at(p);
                    if s.floor > 0.7 || s.vault < -0.2 {
                        continue;
                    }
                    let q = p + Vec3::new(r.f(), 0.0, r.f()) * g.h;
                    if let Some(q) = drop(q + Vec3::Y * 0.2) {
                        let size = 0.018 + 0.05 * r.f() * r.f() + 0.27 * r.f().powi(6);
                        put(&mut r, q, size);
                    }
                }
            }
        }
    }
    Ok((out, kit))
}

fn water(space: &Space, g: &Grid) -> Piece {
    let mut m = Piece {
        part: Part::Water,
        ..Piece::default()
    };
    let [nx, _, nz] = g.n;
    let level: Vec<Option<f32>> = (0..nx * nz)
        .map(|i| {
            let p = g.point(i % nx, 0, i / nx);
            space
                .water(p.x, p.z)
                .filter(|y| g.sample(Vec3::new(p.x, *y, p.z)) > -1.2 * g.h)
        })
        .collect();
    for z in 0..nz - 1 {
        for x in 0..nx - 1 {
            let c = [
                x + nx * z,
                x + 1 + nx * z,
                x + 1 + nx * (z + 1),
                x + nx * (z + 1),
            ];
            let Some(y) = c.iter().filter_map(|k| level[*k]).reduce(f32::max) else {
                continue;
            };
            // water does not reach out over a rim into the air
            let hangs = c.iter().any(|k| {
                let p = g.point(k % nx, 0, k / nx);
                level[*k].is_none_or(|l| l < y - 0.01)
                    && g.sample(Vec3::new(p.x, y - 0.02, p.z)) > 0.0
            });
            if hangs {
                continue;
            }
            let base = m.vertices.len() as u32;
            for (i, j) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                let p = g.point(x + i, 0, z + j);
                m.vertices.push(Vertex {
                    pos: [p.x, y, p.z],
                    normal: [0.0, 1.0, 0.0],
                    open: 1.0,
                    wet: 1.0,
                    ..Vertex::default()
                });
            }
            m.indices
                .extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }
    m
}

fn walk(spec: &CaveSpec, g: &Grid) -> Walk {
    let mut w = Walk {
        narrowest: f32::INFINITY,
        lowest: f32::INFINITY,
        steepest: 0.0,
    };
    let bits = spec.walker;
    for r in &spec.routes {
        let line = space::curve(r);
        let mut last: Option<f32> = None;
        for pair in line.windows(2) {
            let n = (pair[0].at.distance(pair[1].at) / 0.3).ceil().max(1.0) as usize;
            for k in 0..n {
                let p = pair[0].at.lerp(pair[1].at, k as f32 / n as f32);
                let start = p + Vec3::Y * (bits.height * 0.5);
                let run = |step: f32| {
                    let mut t = 0.0;
                    while t < 40.0 {
                        let q = start + Vec3::Y * step * t;
                        if g.sample(q) <= 0.0 {
                            break;
                        }
                        t += g.h * 0.25;
                    }
                    t
                };
                let floor = start.y - run(-1.0);
                w.lowest = w.lowest.min(start.y + run(1.0) - floor);
                if let Some(l) = last {
                    w.steepest = w.steepest.max((floor - l).abs());
                }
                last = Some(floor);
                let d = pair[1].at - pair[0].at;
                let side = Vec3::new(-d.z, 0.0, d.x).normalize_or_zero();
                for y in [0.5, bits.height * 0.5, bits.height * 0.85] {
                    for s in [-1.0, 1.0] {
                        let mut t = 0.0;
                        while t < bits.half_width * 3.0 {
                            let q = Vec3::new(p.x, floor + y, p.z) + side * (s * t);
                            if g.sample(q) <= 0.0 {
                                break;
                            }
                            t += g.h * 0.25;
                        }
                        w.narrowest = w.narrowest.min(t);
                    }
                }
            }
        }
    }
    w
}

#[cfg(test)]
mod tests;

/// A number that changes with the code that cooks a cave. A game that keeps a cooked result in a
/// file names the file after it, so that a newer cook replaces it by itself.
#[must_use]
pub fn cook_id() -> u64 {
    let code: &[&[u8]] = &[
        include_bytes!("drip.rs"),
        include_bytes!("lathe.rs"),
        include_bytes!("lib.rs"),
        include_bytes!("light.rs"),
        include_bytes!("rock.rs"),
        include_bytes!("shaft.rs"),
        include_bytes!("space.rs"),
        include_bytes!("spec.rs"),
        include_bytes!("thin.rs"),
        include_bytes!("works.rs"),
    ];
    code.iter()
        .flat_map(|f| f.iter())
        .fold(foreplay_quarry::cook_id(), |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
        })
}
