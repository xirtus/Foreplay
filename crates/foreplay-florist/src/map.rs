// SPDX-License-Identifier: MPL-2.0
//! The map that is planted: TerrainForge land, with what was drawn into it.

use bevy_math::{Vec2, Vec3};
use foreplay_bouquet::{Ground, LandChange, Matter};
use foreplay_terrain::HeightField;
use foreplay_terrain::landform::{GameMap, MapConfig, MapPlace};
use foreplay_terrain::noise::fbm_2d;
use std::sync::Arc;

/// The maps one can start from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Start {
    #[default]
    Highland,
    /// Green hills down to a beach and shallow sea.
    Coast,
    Canyon,
    Badlands,
    Alpine,
}

impl Start {
    pub const ALL: [Self; 5] = [
        Self::Highland,
        Self::Coast,
        Self::Canyon,
        Self::Badlands,
        Self::Alpine,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Highland => "Green hills",
            Self::Coast => "Beach and sea",
            Self::Canyon => "Red canyon",
            Self::Badlands => "Badlands",
            Self::Alpine => "Snowy peaks",
        }
    }

    const fn place(self) -> MapPlace {
        match self {
            Self::Highland | Self::Coast => MapPlace::Highland,
            Self::Canyon => MapPlace::Canyon,
            Self::Badlands => MapPlace::Badlands,
            Self::Alpine => MapPlace::Alpine,
        }
    }
}

/// How large a map is. The larger ones grow only around the place one looks at.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Extent {
    #[default]
    Garden,
    Village,
    Valley,
    Country,
}

impl Extent {
    pub const ALL: [Self; 4] = [Self::Garden, Self::Village, Self::Valley, Self::Country];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Garden => "Garden, 300 m",
            Self::Village => "Village, 1 km",
            Self::Valley => "Valley, 2 km",
            Self::Country => "Country, 4 km",
        }
    }
    /// Metres along a side.
    #[must_use]
    pub const fn size_m(self) -> f32 {
        match self {
            Self::Garden => 300.0,
            Self::Village => 1000.0,
            Self::Valley => 2000.0,
            Self::Country => 4000.0,
        }
    }
    /// Points of land along a side.
    #[must_use]
    pub const fn side(self) -> u32 {
        match self {
            Self::Garden => 769,
            Self::Village => 1537,
            Self::Valley | Self::Country => 2049,
        }
    }
}

/// Points along a side of a [`Tile`].
pub const TILE: usize = 64;

/// A square piece of something that lies all over the map, row by row.
type Tile<T> = Arc<Vec<T>>;

/// Something at every point of the map, in tiles. A copy shares all tiles that are not changed.
#[derive(Clone, Debug)]
struct Tiles<T> {
    along: usize,
    all: Vec<Tile<T>>,
}

impl<T: Clone + Default> Tiles<T> {
    fn new(side: usize, at: impl Fn(usize, usize) -> T) -> Self {
        let along = side.div_ceil(TILE);
        let tile = |i: usize| {
            let (x, z) = (i % along * TILE, i / along * TILE);
            // beyond the rim of the map there is nothing, but tiles are all of one size
            let points = (0..TILE * TILE).map(|k| (x + k % TILE, z + k / TILE));
            Arc::new(points.map(|(x, z)| if x < side && z < side { at(x, z) } else { T::default() }).collect())
        };
        Self { along, all: (0..along * along).map(tile).collect() }
    }
    fn at(&self, x: usize, z: usize) -> &T {
        &self.all[z / TILE * self.along + x / TILE][z % TILE * TILE + x % TILE]
    }
    fn at_mut(&mut self, x: usize, z: usize) -> &mut T {
        &mut Arc::make_mut(&mut self.all[z / TILE * self.along + x / TILE])[z % TILE * TILE + x % TILE]
    }
}

/// Metres up to which the distance to a way is measured. Everything further counts as [`NO_WAY`].
const FAR_WAY: f32 = 250.0;
const NO_WAY: f32 = 1.0e6;

/// One point of the ground.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Soil {
    pub height: f32,
    /// Linear.
    pub colour: [f32; 3],
    pub matter: Matter,
    /// 1 on worn ways, 0 on untouched ground.
    pub worn: f32,
    /// Share of the ground that wild grass covers.
    pub grass: f32,
}

/// Square land with its colours, roads, trails and still water.
#[derive(Clone, Debug)]
pub struct Map {
    /// Points along a side.
    pub side: usize,
    pub origin: Vec2,
    pub cell: f32,
    pub water_m: Option<f32>,
    /// As the land came.
    base: Tiles<Soil>,
    base_way: Tiles<f32>,
    /// As it is after everything that was drawn into it.
    now: Tiles<Soil>,
    to_way: Tiles<f32>,
}

impl Map {
    /// Grows a map `size_m` metres wide with `side` points along it.
    ///
    /// # Errors
    /// When TerrainForge cannot grow it.
    pub fn grow(start: Start, seed: u64, size_m: f32, side: u32) -> Result<Self, String> {
        let mut config = MapConfig {
            seed,
            size_m,
            cells: side,
            origin: Vec2::splat(-size_m * 0.5),
            ..MapConfig::new(start.place())
        };
        let mut water = None;
        let map = if start == Start::Coast {
            config.paths.sea_m = Some(0.0);
            water = Some(0.0);
            config.grow_on(&coast(&config)?)
        } else {
            config.grow()
        };
        Ok(Self::of(&map.map_err(|e| e.to_string())?, water))
    }

    /// The land of a game, for planting it.
    #[must_use]
    pub fn of(map: &GameMap, water_m: Option<f32>) -> Self {
        let h = map.height_field();
        let side = h.width.min(h.height);
        let mut base = Vec::with_capacity((side * side) as usize);
        for z in 0..side {
            for x in 0..side {
                let i = (z * h.width + x) as usize;
                let height = h.data[i];
                let worn = map.land.footprint.get_f32(x, z).max(map.land.trodden.get_f32(x, z));
                let rock = map.ground.rock.get_f32(x, z);
                let shore = water_m.map(|w| height - w);
                // the beach reaches as far as the waves do, and that differs from place to place
                let reach = 1.5 + 0.7 * wave(x as f32 * h.cell_size * 0.11, z as f32 * h.cell_size * 0.11);
                let mut colour = map.ground.albedo[i].to_array();
                let matter = if worn > 0.45 {
                    Matter::Way
                } else if map.ground.snow.get_f32(x, z) > 0.5 {
                    Matter::Snow
                } else if rock > 0.55 {
                    Matter::Rock
                } else if shore.is_some_and(|s| s < reach) {
                    colour = [0.47, 0.38, 0.25];
                    Matter::Sand
                } else if map.land.land.scree_m.get_f32(x, z) > 0.4 {
                    colour = [0.21, 0.195, 0.17];
                    Matter::Gravel
                } else {
                    Matter::Soil
                };
                let grass = if matter == Matter::Soil { map.ground.grass.get_f32(x, z) } else { 0.0 };
                base.push(Soil { height, colour, matter, worn, grass });
            }
        }
        Self::new(side as usize, h.bounds_min, h.cell_size, water_m, &base)
    }

    fn new(side: usize, origin: Vec2, cell: f32, water_m: Option<f32>, soil: &[Soil]) -> Self {
        let base = Tiles::new(side, |x, z| soil[z * side + x]);
        let way = Tiles::new(side, |_, _| NO_WAY);
        let mut map = Self { side, origin, cell, water_m, now: base.clone(), base, base_way: way.clone(), to_way: way };
        map.measure_ways([0, 0], [side; 2]);
        map.base_way = map.to_way.clone();
        map
    }

    /// Bare level ground, for tests.
    #[must_use]
    pub fn level(size_m: f32, side: usize) -> Self {
        let side = side.max(2);
        let base = vec![Soil { colour: [0.10, 0.12, 0.05], ..Soil::default() }; side * side];
        Self::new(side, Vec2::splat(-size_m * 0.5), size_m / (side - 1) as f32, None, &base)
    }

    #[must_use]
    pub fn size_m(&self) -> f32 {
        self.side.saturating_sub(1) as f32 * self.cell
    }

    /// One point of the ground, counted from the corner.
    #[must_use]
    pub fn soil(&self, x: usize, z: usize) -> &Soil {
        self.now.at(x, z)
    }

    /// The tiles of the ground, [`TILE`] points wide and row by row. The same `Arc` is the same
    /// ground, so whoever keeps a copy sees at once which ones changed.
    #[must_use]
    pub fn tiles(&self) -> &[Arc<Vec<Soil>>] {
        &self.now.all
    }

    /// The point of the ground nearest to a place.
    #[must_use]
    pub fn soil_at(&self, x: f32, z: f32) -> Soil {
        if self.side == 0 {
            return Soil::default();
        }
        if self.side == 1 {
            return *self.now.at(0, 0);
        }
        let (i, j, u, v) = self.grid(x, z);
        *self.now.at(i + usize::from(u > 0.5), j + usize::from(v > 0.5))
    }

    /// The same land with nothing drawn into it.
    #[must_use]
    pub fn untouched(&self) -> Self {
        Self { now: self.base.clone(), to_way: self.base_way.clone(), ..self.clone() }
    }

    /// Lays a change over the land as it is now.
    pub fn change(&mut self, c: &LandChange) {
        if c.width < 2
            || c.depth < 2
            || !c.cell.is_finite()
            || c.cell <= 0.0
            || c.height.len() < c.width.saturating_mul(c.depth)
            || self.side < 2
            || !self.cell.is_finite()
            || self.cell <= 0.0
        {
            return;
        }
        let inside = |v: f32| v.clamp(0.0, self.side as f32) as usize;
        let from = (Vec2::from(c.origin_xz) - self.origin) / self.cell;
        let to = from + Vec2::new((c.width - 1) as f32, (c.depth - 1) as f32) * c.cell / self.cell;
        let mut ways: Option<[[usize; 2]; 2]> = None;
        for z in inside(from.y.ceil())..inside(to.y.floor() + 1.0) {
            for x in inside(from.x.ceil())..inside(to.x.floor() + 1.0) {
                let p = (Vec2::new(x as f32, z as f32) - from) * self.cell / c.cell;
                let (i, j) = ((p.x as usize).min(c.width - 2), (p.y as usize).min(c.depth - 2));
                let (u, v) = (p.x - i as f32, p.y - j as f32);
                let at = |a: usize, b: usize| Vec2::from(c.height[(j + b) * c.width + i + a]);
                let h = at(0, 0).lerp(at(1, 0), u).lerp(at(0, 1).lerp(at(1, 1), u), v);
                let near = (j + usize::from(v > 0.5)) * c.width + i + usize::from(u > 0.5);
                let matter = c.matter.get(near).copied().flatten();
                // tiles that stay as they are stay shared
                if h.y == 0.0 && matter.is_none() {
                    continue;
                }
                let s = self.now.at_mut(x, z);
                s.height += (h.x - s.height) * h.y;
                if let Some(m) = matter {
                    if m == Matter::Way || s.matter == Matter::Way {
                        let [lo, hi] = ways.get_or_insert([[x, z], [x + 1, z + 1]]);
                        *lo = [lo[0].min(x), lo[1].min(z)];
                        *hi = [hi[0].max(x + 1), hi[1].max(z + 1)];
                    }
                    s.matter = m;
                    s.grass = 0.0;
                    s.worn = f32::from(u8::from(m == Matter::Way));
                    if let Some(colour) = c.colour {
                        s.colour = colour;
                    }
                }
            }
        }
        if let Some([lo, hi]) = ways {
            self.measure_ways(lo, hi);
        }
    }

    /// Distance to the nearest way, wherever ways between these points can matter: two sweeps
    /// over the grid.
    fn measure_ways(&mut self, lo: [usize; 2], hi: [usize; 2]) {
        if self.side == 0 || !self.cell.is_finite() || self.cell <= 0.0 {
            return;
        }
        let far = (FAR_WAY / self.cell).ceil() as usize + 1;
        let wider = |k: usize| (lo.map(|v| v.saturating_sub(k)), hi.map(|v| (v + k).min(self.side)));
        // ways twice as far away still count for the points at the rim
        let ((lo, hi), (from, to)) = (wider(far), wider(2 * far));
        let (w, h, c) = (to[0] - from[0], to[1] - from[1], self.cell);
        let is_way: Vec<bool> = (0..w * h).map(|i| self.now.at(from[0] + i % w, from[1] + i / w).matter == Matter::Way).collect();
        let k = [(1usize, 0usize, 1.0f32), (0, 1, 1.0), (1, 1, std::f32::consts::SQRT_2)];
        // seen from both sides, so that it goes on falling into the way
        let sweep = |on: bool| {
            let mut d: Vec<f32> = is_way.iter().map(|w| if *w == on { 0.0 } else { NO_WAY }).collect();
            for z in 0..h {
                for x in 0..w {
                    let mut v = d[z * w + x];
                    for (i, j, m) in k {
                        if x >= i && z >= j {
                            v = v.min(d[(z - j) * w + x - i] + m * c);
                        }
                    }
                    if z > 0 && x + 1 < w {
                        v = v.min(d[(z - 1) * w + x + 1] + k[2].2 * c);
                    }
                    d[z * w + x] = v;
                }
            }
            for z in (0..h).rev() {
                for x in (0..w).rev() {
                    let mut v = d[z * w + x];
                    for (i, j, m) in k {
                        if x + i < w && z + j < h {
                            v = v.min(d[(z + j) * w + x + i] + m * c);
                        }
                    }
                    if z + 1 < h && x > 0 {
                        v = v.min(d[(z + 1) * w + x - 1] + k[2].2 * c);
                    }
                    d[z * w + x] = v;
                }
            }
            d
        };
        let (out, within) = std::thread::scope(|s| {
            let other = s.spawn(|| sweep(false));
            (sweep(true), other.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
        });
        for z in lo[1]..hi[1] {
            for x in lo[0]..hi[0] {
                let i = (z - from[1]) * w + x - from[0];
                let v = if out[i] > FAR_WAY { NO_WAY } else { out[i] - within[i] };
                if *self.to_way.at(x, z) != v {
                    *self.to_way.at_mut(x, z) = v;
                }
            }
        }
    }

    fn grid(&self, x: f32, z: f32) -> (usize, usize, f32, f32) {
        if self.side < 2 || !self.cell.is_finite() || self.cell <= 0.0 {
            return (0, 0, 0.0, 0.0);
        }
        let x = if x.is_finite() { x } else { self.origin.x };
        let z = if z.is_finite() { z } else { self.origin.y };
        let top = (self.side - 1) as f32;
        let g = ((Vec2::new(x, z) - self.origin) / self.cell).clamp(Vec2::ZERO, Vec2::splat(top));
        let (i, j) = ((g.x as usize).min(self.side - 2), (g.y as usize).min(self.side - 2));
        (i, j, g.x - i as f32, g.y - j as f32)
    }

    fn mix(&self, x: f32, z: f32, of: impl Fn(usize, usize) -> f32) -> f32 {
        if self.side == 0 {
            return 0.0;
        }
        if self.side == 1 {
            return of(0, 0);
        }
        let (i, j, u, v) = self.grid(x, z);
        let row = |j: usize| of(i, j) + (of(i + 1, j) - of(i, j)) * u;
        let (a, b) = (row(j), row(j + 1));
        a + (b - a) * v
    }

    /// Where a line of sight first meets the ground, or the water over it.
    #[must_use]
    pub fn hit(&self, from: Vec3, way: Vec3) -> Option<Vec3> {
        let surface = |p: Vec3| {
            let h = self.height(p.x, p.z);
            p.y - self.water_m.map_or(h, |w| h.max(w))
        };
        let [lo, hi] = self.bounds();
        let inside = |p: Vec3| p.x >= lo[0] && p.x <= hi[0] && p.z >= lo[1] && p.z <= hi[1];
        let (mut t, mut last) = (0.0f32, 0.0f32);
        for _ in 0..4096 {
            let p = from + way * t;
            let up = surface(p);
            if up < 0.0 && inside(p) {
                let (mut a, mut b) = (last, t);
                for _ in 0..18 {
                    let m = (a + b) * 0.5;
                    if surface(from + way * m) < 0.0 { b = m } else { a = m }
                }
                return Some(from + way * b);
            }
            last = t;
            // high up it may stride; close to the ground it looks at every cell
            t += (up * 0.35).clamp(self.cell * 0.4, 200.0);
            if t > 30_000.0 {
                break;
            }
        }
        None
    }
}

impl Ground for Map {
    fn bounds(&self) -> [[f32; 2]; 2] {
        [self.origin.to_array(), (self.origin + self.size_m()).to_array()]
    }
    fn height(&self, x: f32, z: f32) -> f32 {
        self.mix(x, z, |i, j| self.now.at(i, j).height)
    }
    fn water(&self, x: f32, z: f32) -> Option<f32> {
        self.water_m.filter(|w| self.height(x, z) < *w)
    }
    fn matter(&self, x: f32, z: f32) -> Matter {
        self.soil_at(x, z).matter
    }
    fn to_way(&self, x: f32, z: f32) -> f32 {
        let v = self.mix(x, z, |i, j| *self.to_way.at(i, j));
        // half of the way to nowhere is nowhere too
        if v > FAR_WAY { NO_WAY } else { v }
    }
    fn normal(&self, x: f32, z: f32) -> Vec3 {
        let e = self.cell;
        let dx = self.height(x + e, z) - self.height(x - e, z);
        let dz = self.height(x, z + e) - self.height(x, z - e);
        Vec3::new(-dx, 2.0 * e, -dz).normalize()
    }
}

/// Slow waves between -1 and 1.
pub(crate) fn wave(x: f32, z: f32) -> f32 {
    let a = (x * 1.3 + 0.7 * (z * 0.9).sin()).sin();
    let b = (z * 1.7 + 1.1 * (x * 0.6 + 2.0).sin()).sin();
    let c = (x * 3.1 - z * 2.3 + 1.7 * b).sin();
    (a + b + 0.5 * c) / 2.5
}

/// Hills that run down to a beach and on under water, before TerrainForge carves them.
fn coast(config: &MapConfig) -> Result<HeightField, String> {
    let (noise, _) = config.starting_ground();
    let cell = config.size_m / (config.cells - 1) as f32;
    let mut h = HeightField::new(config.cells, config.cells, config.origin, cell).map_err(|e| e.to_string())?;
    for z in 0..config.cells {
        for x in 0..config.cells {
            let at = h.cell_world_pos(x, z);
            let rough = fbm_2d(at, &noise.noise);
            let q = at / config.size_m;
            let s = config.seed as f32 * 0.37;
            // metres inland of a winding shore
            let bay = 0.09 * wave(q.x * 5.0 + s, 1.0) + 0.04 * wave(q.x * 13.0, s);
            let inland = (0.12 - q.y + bay) * config.size_m;
            let shore = if inland > 0.0 {
                // on a large map the hills go on, but not up into the sky
                let near = inland.min(200.0);
                0.055 * near + 0.00055 * near * near + 0.045 * (inland - near)
            } else {
                0.085 * inland + 0.6 * wave(at.x * 0.05, at.y * 0.05) * (-inland / 40.0).min(1.0)
            };
            let hills = (inland / 90.0).clamp(0.0, 1.0);
            h.set(x, z, shore.max(-14.0) + rough * hills * hills * 0.75);
        }
    }
    Ok(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strip(x: f32, z: f32, wide: usize, deep: usize, matter: Matter) -> LandChange {
        LandChange {
            width: wide,
            depth: deep,
            origin_xz: [x, z],
            cell: 1.0,
            height: vec![[3.0, 1.0]; wide * deep],
            matter: vec![Some(matter); wide * deep],
            colour: None,
        }
    }

    #[test]
    fn a_small_change_leaves_the_rest_of_the_map_shared_and_right() {
        let map = Map::level(1500.0, 751);
        let mut road = map.clone();
        road.change(&strip(-700.0, 0.0, 40, 6, Matter::Way));
        let same = map.tiles().iter().zip(road.tiles()).filter(|(a, b)| Arc::ptr_eq(a, b)).count();
        assert!(same > map.tiles().len() - 5, "{same} of {} tiles are shared", map.tiles().len());
        assert_eq!(road.height(-680.0, 3.0), 3.0);
        assert_eq!(map.height(-680.0, 3.0), 0.0);
        assert!(road.to_way(-680.0, 3.0) < 0.0);
        assert!((road.to_way(-680.0, 55.0) - 50.0).abs() < 2.5);
        assert!(road.to_way(600.0, 0.0) > 1.0e5);

        // measured bit by bit it is the same as measured all at once
        road.change(&strip(-650.0, 120.0, 9, 200, Matter::Way));
        road.change(&strip(-690.0, 2.0, 10, 3, Matter::Soil));
        let mut whole = road.clone();
        whole.measure_ways([0, 0], [map.side; 2]);
        for z in 0..map.side {
            for x in 0..map.side {
                assert_eq!(road.to_way.at(x, z), whole.to_way.at(x, z), "at {x} {z}");
            }
        }
        let back = road.untouched();
        assert!(map.tiles().iter().zip(back.tiles()).all(|(a, b)| Arc::ptr_eq(a, b)));
        assert!(back.to_way(-680.0, 3.0) > 1.0e5);
    }

    #[test]
    fn small_dimensions_and_degenerate_land_changes_do_not_panic() {
        let mut tiny = Map::level(10.0, 1);
        assert!(tiny.side >= 2);
        assert!(tiny.height(0.0, 0.0).is_finite());
        assert!(tiny.height(f32::NAN, f32::INFINITY).is_finite());

        // Direct 0x0 and 1x1 LandChange must be ignored without panicking.
        for (w, d) in [(0, 0), (1, 1), (1, 4), (4, 1)] {
            tiny.change(&LandChange {
                width: w,
                depth: d,
                origin_xz: [0.0, 0.0],
                cell: 1.0,
                height: vec![[5.0, 1.0]; w * d],
                matter: Vec::new(),
                colour: None,
            });
        }
        // Undersized height buffer must also be ignored safely.
        tiny.change(&LandChange {
            width: 4,
            depth: 4,
            origin_xz: [0.0, 0.0],
            cell: 1.0,
            height: Vec::new(),
            matter: Vec::new(),
            colour: None,
        });

        // 1x1 and 0x0 Map constructed internally must not panic in grid/mix/soil_at.
        let one = Map::new(1, Vec2::ZERO, 1.0, None, &[Soil { height: 2.5, ..Soil::default() }]);
        assert_eq!(one.height(0.0, 0.0), 2.5);
        assert_eq!(one.soil_at(0.0, 0.0).height, 2.5);
        let zero = Map::new(0, Vec2::ZERO, 1.0, None, &[]);
        assert_eq!(zero.height(0.0, 0.0), 0.0);
        assert_eq!(zero.soil_at(0.0, 0.0), Soil::default());
    }
}
