// SPDX-License-Identifier: MPL-2.0
//! The map that is planted: TerrainForge land, with what was drawn into it.

use bevy_math::{Vec2, Vec3};
use foreplay_bouquet::{Ground, LandChange, Matter};
use foreplay_terrain::HeightField;
use foreplay_terrain::landform::{GameMap, MapConfig, MapPlace};
use foreplay_terrain::noise::fbm_2d;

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
    base: Vec<Soil>,
    /// As it is after everything that was drawn into it.
    now: Vec<Soil>,
    to_way: Vec<f32>,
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
        let mut map = Self {
            side: side as usize,
            origin: h.bounds_min,
            cell: h.cell_size,
            water_m,
            now: base.clone(),
            base,
            to_way: Vec::new(),
        };
        map.measure_ways();
        map
    }

    /// Bare level ground, for tests.
    #[must_use]
    pub fn level(size_m: f32, side: usize) -> Self {
        let base = vec![Soil { colour: [0.10, 0.12, 0.05], ..Soil::default() }; side * side];
        let mut map = Self {
            side,
            origin: Vec2::splat(-size_m * 0.5),
            cell: size_m / (side - 1) as f32,
            water_m: None,
            now: base.clone(),
            base,
            to_way: Vec::new(),
        };
        map.measure_ways();
        map
    }

    #[must_use]
    pub fn size_m(&self) -> f32 {
        (self.side - 1) as f32 * self.cell
    }

    #[must_use]
    pub fn soil(&self) -> &[Soil] {
        &self.now
    }

    /// The point of the ground nearest to a place.
    #[must_use]
    pub fn soil_at(&self, x: f32, z: f32) -> Soil {
        let (i, u, v) = self.grid(x, z);
        self.now[i + usize::from(u > 0.5) + if v > 0.5 { self.side } else { 0 }]
    }

    /// The same land with nothing drawn into it.
    #[must_use]
    pub fn untouched(&self) -> Self {
        let mut map = self.clone();
        if map.now != map.base {
            map.now.clone_from(&map.base);
            map.measure_ways();
        }
        map
    }

    /// Lays a change over the land as it is now.
    pub fn change(&mut self, c: &LandChange) {
        let inside = |v: f32| v.clamp(0.0, self.side as f32) as usize;
        let from = (Vec2::from(c.origin_xz) - self.origin) / self.cell;
        let to = from + Vec2::new((c.width - 1) as f32, (c.depth - 1) as f32) * c.cell / self.cell;
        let mut ways = false;
        for z in inside(from.y.ceil())..inside(to.y.floor() + 1.0) {
            for x in inside(from.x.ceil())..inside(to.x.floor() + 1.0) {
                let p = (Vec2::new(x as f32, z as f32) - from) * self.cell / c.cell;
                let (i, j) = ((p.x as usize).min(c.width - 2), (p.y as usize).min(c.depth - 2));
                let (u, v) = (p.x - i as f32, p.y - j as f32);
                let at = |a: usize, b: usize| Vec2::from(c.height[(j + b) * c.width + i + a]);
                let h = at(0, 0).lerp(at(1, 0), u).lerp(at(0, 1).lerp(at(1, 1), u), v);
                let s = &mut self.now[z * self.side + x];
                s.height += (h.x - s.height) * h.y;
                let near = (j + usize::from(v > 0.5)) * c.width + i + usize::from(u > 0.5);
                if let Some(m) = c.matter.get(near).copied().flatten() {
                    ways |= m == Matter::Way || s.matter == Matter::Way;
                    s.matter = m;
                    s.grass = 0.0;
                    s.worn = f32::from(u8::from(m == Matter::Way));
                    if let Some(colour) = c.colour {
                        s.colour = colour;
                    }
                }
            }
        }
        if ways {
            self.measure_ways();
        }
    }

    /// Distance to the nearest way at every point: two sweeps over the grid.
    fn measure_ways(&mut self) {
        let (n, c) = (self.side, self.cell);
        let far = 1.0e6;
        // seen from both sides, so that it goes on falling into the way
        let sweep = |on: bool| {
            let mut d: Vec<f32> = self
                .now
                .iter()
                .map(|s| if (s.matter == Matter::Way) == on { 0.0 } else { far })
                .collect();
            let k = [(1usize, 0usize, 1.0f32), (0, 1, 1.0), (1, 1, std::f32::consts::SQRT_2)];
            for z in 0..n {
                for x in 0..n {
                    let mut v = d[z * n + x];
                    for (i, j, w) in k {
                        if x >= i && z >= j {
                            v = v.min(d[(z - j) * n + x - i] + w * c);
                        }
                    }
                    if z > 0 && x + 1 < n {
                        v = v.min(d[(z - 1) * n + x + 1] + k[2].2 * c);
                    }
                    d[z * n + x] = v;
                }
            }
            for z in (0..n).rev() {
                for x in (0..n).rev() {
                    let mut v = d[z * n + x];
                    for (i, j, w) in k {
                        if x + i < n && z + j < n {
                            v = v.min(d[(z + j) * n + x + i] + w * c);
                        }
                    }
                    if z + 1 < n && x > 0 {
                        v = v.min(d[(z + 1) * n + x - 1] + k[2].2 * c);
                    }
                    d[z * n + x] = v;
                }
            }
            d
        };
        let (out, within) = (sweep(true), sweep(false));
        self.to_way = out.iter().zip(&within).map(|(a, b)| a - b).collect();
    }

    fn grid(&self, x: f32, z: f32) -> (usize, f32, f32) {
        let top = (self.side - 1) as f32;
        let g = ((Vec2::new(x, z) - self.origin) / self.cell).clamp(Vec2::ZERO, Vec2::splat(top));
        let (i, j) = ((g.x as usize).min(self.side - 2), (g.y as usize).min(self.side - 2));
        (j * self.side + i, g.x - i as f32, g.y - j as f32)
    }

    fn mix(&self, x: f32, z: f32, of: impl Fn(usize) -> f32) -> f32 {
        let (i, u, v) = self.grid(x, z);
        let row = |i: usize| of(i) + (of(i + 1) - of(i)) * u;
        let (a, b) = (row(i), row(i + self.side));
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
            t += (up * 0.35).clamp(self.cell * 0.4, 12.0);
            if t > 6000.0 {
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
        self.mix(x, z, |i| self.now[i].height)
    }
    fn water(&self, x: f32, z: f32) -> Option<f32> {
        self.water_m.filter(|w| self.height(x, z) < *w)
    }
    fn matter(&self, x: f32, z: f32) -> Matter {
        let (i, u, v) = self.grid(x, z);
        self.now[i + usize::from(u > 0.5) + if v > 0.5 { self.side } else { 0 }].matter
    }
    fn to_way(&self, x: f32, z: f32) -> f32 {
        self.mix(x, z, |i| self.to_way[i])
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
                0.055 * inland + 0.00055 * inland * inland
            } else {
                0.085 * inland + 0.6 * wave(at.x * 0.05, at.y * 0.05) * (-inland / 40.0).min(1.0)
            };
            let hills = (inland / 90.0).clamp(0.0, 1.0);
            h.set(x, z, shore.max(-14.0) + rough * hills * hills * 0.75);
        }
    }
    Ok(h)
}
