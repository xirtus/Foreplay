// SPDX-License-Identifier: MPL-2.0
//! The forest world: terrain, where every plant stands, and how the forest
//! lives (growth, competition, death, falling trees, logs, new seedlings).
//!
//! Everything comes from [`WorldConfig::seed`]. Games read trunk colliders
//! with [`Forest::trees_in`]; the renderer reads [`Forest::instances`].

use crate::grow::TreeModel;
use crate::rng::{Rng, fbm, hash2};
use crate::species::{self, Form, Species};
use bevy_math::{Vec2, Vec3};

#[derive(Clone, Debug)]
pub struct WorldConfig {
    pub seed: u64,
    /// Side of the square world (m).
    pub size: f32,
    /// Heightfield samples per side.
    pub grid: usize,
    /// Trees to plant at the start.
    pub trees: usize,
    /// Understory plants (ferns, hazel) to plant at the start.
    pub understory: usize,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            seed: 1,
            size: 4096.0,
            grid: 1025,
            trees: 500_000,
            understory: 350_000,
        }
    }
}

/// Heightfield terrain.
#[derive(Clone, Debug)]
pub struct Terrain {
    pub size: f32,
    pub n: usize,
    pub h: Vec<f32>,
    seed: u32,
}

impl Terrain {
    #[must_use]
    pub fn generate(size: f32, n: usize, seed: u32) -> Self {
        let mut h = vec![0.0; n * n];
        let cell = size / (n - 1) as f32;
        for z in 0..n {
            for x in 0..n {
                let (wx, wz) = (x as f32 * cell - size * 0.5, z as f32 * cell - size * 0.5);
                h[z * n + x] = Self::shape(wx, wz, seed);
            }
        }
        Self { size, n, h, seed }
    }

    fn shape(x: f32, z: f32, seed: u32) -> f32 {
        let s = 1.0 / 1400.0;
        let hills = fbm(x * s, z * s, 6, seed) - 0.5;
        // ridged mountains to one side, a broad valley through the middle
        let ridge =
            1.0 - (fbm(x * s * 0.6 + 3.1, z * s * 0.6 - 1.7, 5, seed ^ 0x55) * 2.0 - 1.0).abs();
        let side = ((x + z * 0.3) / 2200.0).clamp(-1.0, 1.0);
        let valley = (-(((z + 0.18 * x) / 380.0).powi(2))).exp();
        hills * 160.0 + ridge * ridge * 140.0 * (0.4 + 0.6 * side.max(0.0)) - valley * 35.0
            + fbm(x / 160.0, z / 160.0, 4, seed ^ 0x99) * 9.0
    }

    #[must_use]
    pub fn cell(&self) -> f32 {
        self.size / (self.n - 1) as f32
    }

    /// Bilinear height at world (x, z).
    #[must_use]
    pub fn height(&self, x: f32, z: f32) -> f32 {
        let c = self.cell();
        let fx = ((x + self.size * 0.5) / c).clamp(0.0, (self.n - 1) as f32 - 1e-3);
        let fz = ((z + self.size * 0.5) / c).clamp(0.0, (self.n - 1) as f32 - 1e-3);
        let (ix, iz) = (fx as usize, fz as usize);
        let (tx, tz) = (fx - ix as f32, fz - iz as f32);
        let at = |x: usize, z: usize| self.h[z * self.n + x];
        let a = at(ix, iz) + (at(ix + 1, iz) - at(ix, iz)) * tx;
        let b = at(ix, iz + 1) + (at(ix + 1, iz + 1) - at(ix, iz + 1)) * tx;
        a + (b - a) * tz
    }

    #[must_use]
    pub fn normal(&self, x: f32, z: f32) -> Vec3 {
        let e = self.cell();
        Vec3::new(
            self.height(x - e, z) - self.height(x + e, z),
            2.0 * e,
            self.height(x, z - e) - self.height(x, z + e),
        )
        .normalize()
    }

    /// Moisture 0..1 (valleys and hollows are wet).
    #[must_use]
    pub fn moisture(&self, x: f32, z: f32) -> f32 {
        let lowness = 1.0 - ((self.height(x, z) + 60.0) / 260.0).clamp(0.0, 1.0);
        (fbm(x / 600.0 + 7.0, z / 600.0, 4, self.seed ^ 0x77) * 0.6 + lowness * 0.6).clamp(0.0, 1.0)
    }

    /// Forest density 0..1 (meadows and clearings are low).
    #[must_use]
    pub fn forest_density(&self, x: f32, z: f32) -> f32 {
        let d = fbm(x / 520.0 - 11.0, z / 520.0 + 4.0, 5, self.seed ^ 0x33);
        let small = fbm(x / 90.0, z / 90.0, 3, self.seed ^ 0x34);
        let slope = 1.0 - self.normal(x, z).y;
        ((d - 0.36) * 4.0 + (small - 0.5) * 0.8 - slope * 3.0).clamp(0.0, 1.0)
    }
}

/// Life state of one plant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Life {
    Growing,
    /// Toppling over; real seconds since it started.
    Falling(f32),
    /// Lying on the ground; years since it fell.
    Log(f32),
    Gone,
}

#[derive(Clone, Copy, Debug)]
pub struct Plant {
    pub pos: Vec3,
    pub yaw: f32,
    pub species: u8,
    /// Archetype it is drawn with now.
    pub arch: u16,
    /// Archetype it has, or will have, as a grown plant.
    pub grown: u16,
    pub age: f32,
    pub max_age: f32,
    pub life: Life,
    pub fall_dir: f32,
    pub hue: f32,
}

/// GPU instance (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Instance {
    pub pos: [f32; 3],
    pub yaw: f32,
    pub scale: f32,
    pub arch: u32,
    /// 0 standing .. 1 lying on the ground.
    pub fall: f32,
    pub fall_dir: f32,
    /// Leaf fraction this plant keeps (dead / fallen trees lose theirs).
    pub leaf_mul: f32,
    pub hue: f32,
    /// Packed life state (bits 0..2: 0 none, 1 live, 2 log), directional
    /// crown-shyness pressures (bits 2..26), and phototropic lean (bits 26..32).
    /// See [`pack_state_crowd`] and [`unpack_state_crowd`].
    pub state: u32,
    /// How far a log has sunk / rotted (0..1).
    pub decay: f32,
}

const _: () = assert!(std::mem::size_of::<Instance>() == 48);

/// Pack life state, tree-local crown pressures (`+X`, `-X`, `+Z`, `-Z`), and
/// phototropic clearing lean strength into [`Instance::state`] without changing
/// the 48-byte instance stride.
///
/// Bit layout:
/// - Bits `0..2` (`state & 3`): life state (`0` Gone, `1` Live/Falling, `2` Log).
/// - Bits `2..8`: local `+X` crown pressure (`round(clamp(v, 0, 1) * 63)`).
/// - Bits `8..14`: local `-X` crown pressure.
/// - Bits `14..20`: local `+Z` crown pressure.
/// - Bits `20..26`: local `-Z` crown pressure.
/// - Bits `26..32`: phototropic clearing lean strength.
#[inline]
#[must_use]
pub fn pack_state_crowd(
    state: u32,
    crowd_pos_x: f32,
    crowd_neg_x: f32,
    crowd_pos_z: f32,
    crowd_neg_z: f32,
    lean_strength: f32,
) -> u32 {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 63.0).round() as u32 & 63;
    (state & 3)
        | (q(crowd_pos_x) << 2)
        | (q(crowd_neg_x) << 8)
        | (q(crowd_pos_z) << 14)
        | (q(crowd_neg_z) << 20)
        | (q(lean_strength) << 26)
}

/// Unpack [`Instance::state`] into `(life_state, [pos_x, neg_x, pos_z, neg_z], lean_strength)`.
#[inline]
#[must_use]
pub fn unpack_state_crowd(packed: u32) -> (u32, [f32; 4], f32) {
    let dq = |shift: u32| ((packed >> shift) & 63) as f32 / 63.0;
    (packed & 3, [dq(2), dq(8), dq(14), dq(20)], dq(26))
}

/// One trunk as a capsule for games: from `base` along `axis` for `height`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrunkCollider {
    pub id: u32,
    pub base: Vec3,
    pub axis: Vec3,
    pub radius: f32,
    pub height: f32,
    pub species: &'static str,
    pub fallen: bool,
}

/// Archetype facts the world needs (height, trunk and crown sizes).
#[derive(Clone, Copy, Debug)]
pub struct ArchInfo {
    pub species: u8,
    pub height: f32,
    pub trunk_radius: f32,
    pub crown_radius: f32,
}

impl ArchInfo {
    #[must_use]
    pub fn of(species: u8, m: &TreeModel) -> Self {
        Self {
            species,
            height: m.height,
            trunk_radius: m.trunk_radius,
            crown_radius: m.crown_radius,
        }
    }
}

const GRID_CELL: f32 = 16.0;

#[derive(Debug)]
pub struct Forest {
    pub cfg: WorldConfig,
    pub terrain: Terrain,
    pub plants: Vec<Plant>,
    pub archs: Vec<ArchInfo>,
    /// First archetype of each species and how many variants it has.
    pub species_archs: Vec<(u16, u16)>,
    pub year: f32,
    free: Vec<u32>,
    max_plants: usize,
    grid_n: usize,
    grid: Vec<Vec<u32>>,
    rng: Rng,
    /// Instances changed since the renderer last uploaded.
    pub dirty: bool,
    /// Trees that died, fell and rotted away, and seedlings that took root (since start).
    pub stats: LifeStats,
    /// Weathered outcrops and boulders (static).
    pub rocks: Vec<crate::rocks::Rock>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LifeStats {
    pub died: u32,
    pub rotted: u32,
    pub sprouted: u32,
}

fn growth_tau(sp: &Species) -> f32 {
    match sp.form {
        Form::Fern => 1.5,
        Form::Shrub => 6.0,
        _ => sp.height.1 * 2.4,
    }
}

impl Forest {
    /// Plant the world. `archs` lists every archetype in species order
    /// (`species::VARIANTS` per species).
    #[must_use]
    pub fn new(cfg: WorldConfig, archs: Vec<ArchInfo>) -> Self {
        let terrain = Terrain::generate(cfg.size, cfg.grid, cfg.seed as u32);
        let mut species_archs = Vec::new();
        let mut a = 0u16;
        for v in species::VARIANTS {
            species_archs.push((a, v as u16));
            a += v as u16;
        }
        let grid_n = (cfg.size / GRID_CELL).ceil() as usize;
        let mut f = Self {
            rng: Rng::new(cfg.seed ^ 0xF0F0),
            cfg,
            terrain,
            plants: Vec::new(),
            archs,
            species_archs,
            year: 0.0,
            free: Vec::new(),
            max_plants: usize::MAX,
            grid_n,
            grid: vec![Vec::new(); grid_n * grid_n],
            dirty: true,
            stats: LifeStats::default(),
            rocks: Vec::new(),
        };
        if f.cfg.trees > 0 {
            f.rocks = crate::rocks::scatter(&f.terrain, f.cfg.seed);
        }
        f.plant_initial();
        // room for the forest to grow back denser than it started
        f.max_plants = f.plants.len() + f.plants.len() / 4 + 1024;
        f
    }

    /// A world with a single plant (archetype `arch`) at the centre, for
    /// inspecting one tree.
    #[must_use]
    pub fn solo(cfg: WorldConfig, archs: Vec<ArchInfo>, arch: usize) -> Self {
        let mut f = Self::new(
            WorldConfig {
                trees: 0,
                understory: 0,
                ..cfg
            },
            archs,
        );
        let sp = f.archs[arch].species as usize;
        let id = f.add_plant(sp, 0.0, 0.0, 400.0, 0.0);
        f.plants[id as usize].arch = arch as u16;
        f.plants[id as usize].grown = arch as u16;
        f.plants[id as usize].yaw = 0.0;
        f.max_plants = 16;
        f
    }

    /// Instance slots the renderer reserves.
    #[must_use]
    pub fn max_plants(&self) -> usize {
        self.max_plants
    }

    fn cell_of(&self, p: Vec3) -> usize {
        let gx = (((p.x + self.cfg.size * 0.5) / GRID_CELL) as usize).min(self.grid_n - 1);
        let gz = (((p.z + self.cfg.size * 0.5) / GRID_CELL) as usize).min(self.grid_n - 1);
        gz * self.grid_n + gx
    }

    /// Species weights at a spot (trees only).
    fn tree_species_at(&self, x: f32, z: f32, r: f32) -> usize {
        let h = self.terrain.height(x, z);
        let m = self.terrain.moisture(x, z);
        let alt = ((h + 40.0) / 260.0).clamp(0.0, 1.0);
        let patch = fbm(x / 180.0, z / 180.0, 3, self.cfg.seed as u32 ^ 0x1234);
        let edge = 1.0 - self.terrain.forest_density(x, z);
        let w = [
            // oak, beech, birch, maple, spruce, pine
            (1.0 - alt) * (1.0 - m * 0.5) * (0.6 + patch),
            (1.0 - (alt - 0.4).abs() * 1.6).max(0.05) * (0.4 + m) * (1.4 - patch),
            0.25 + edge * 1.6 + m * 0.2,
            (0.5 + m * 0.5) * (1.0 - alt * 0.7) * 0.7,
            alt * alt * 2.4 + m * alt,
            alt * (1.0 - m) * 1.6 + (1.0 - m) * 0.25,
            // fir, douglas fir, redwood (in groves, low and wet)
            alt * m * 1.8 + alt * alt * 0.6,
            (1.0 - (alt - 0.45).abs() * 1.6).max(0.0) * (0.6 + m * 0.6) * (0.5 + patch),
            (1.0 - alt * 0.8) * (0.3 + m) * 2.0 * smooth01((patch - 0.42) * 5.0),
        ];
        let total: f32 = w.iter().sum();
        let mut t = r * total;
        for (i, wi) in w.iter().enumerate() {
            if t < *wi {
                return i;
            }
            t -= wi;
        }
        5
    }

    fn plant_initial(&mut self) {
        let size = self.cfg.size;
        let seed = self.cfg.seed as u32;
        // trees: jittered grid thinned by forest density
        let land = size * size;
        let mean_density = 0.45; // roughly the forested share of the land
        let spacing = (land * mean_density / self.cfg.trees as f32).sqrt();
        let n = (size / spacing) as i32;
        let mut planted = 0;
        for gz in 0..n {
            for gx in 0..n {
                if planted >= self.cfg.trees {
                    break;
                }
                let jx = hash2(gx, gz, seed ^ 0xA1);
                let jz = hash2(gx, gz, seed ^ 0xA2);
                let x = (gx as f32 + jx) * spacing - size * 0.5;
                let z = (gz as f32 + jz) * spacing - size * 0.5;
                let d = self.terrain.forest_density(x, z);
                if hash2(gx, gz, seed ^ 0xA3) > d {
                    continue;
                }
                let sp = self.tree_species_at(x, z, hash2(gx, gz, seed ^ 0xA4));
                let age_r = hash2(gx, gz, seed ^ 0xA5);
                self.add_plant(
                    sp,
                    x,
                    z,
                    4.0 + age_r.powf(1.8) * 220.0,
                    hash2(gx, gz, seed ^ 0xA6),
                );
                planted += 1;
            }
        }
        // understory: ferns where moist and shaded, hazel on edges
        let spacing = (land * 0.5 / self.cfg.understory.max(1) as f32).sqrt();
        let n = (size / spacing) as i32;
        let mut planted = 0;
        for gz in 0..n {
            for gx in 0..n {
                if planted >= self.cfg.understory {
                    break;
                }
                let x = (gx as f32 + hash2(gx, gz, seed ^ 0xB1)) * spacing - size * 0.5;
                let z = (gz as f32 + hash2(gx, gz, seed ^ 0xB2)) * spacing - size * 0.5;
                let d = self.terrain.forest_density(x, z);
                let m = self.terrain.moisture(x, z);
                let r = hash2(gx, gz, seed ^ 0xB3);
                let fern = d * (0.3 + m) * 0.9;
                let hazel = (d * (1.0 - d) * 4.0) * 0.07;
                let sp = if r < fern {
                    species::FIRST_UNDERSTORY
                } else if r < fern + hazel {
                    species::FIRST_UNDERSTORY + 1
                } else {
                    continue;
                };
                self.add_plant(
                    sp,
                    x,
                    z,
                    3.0 + hash2(gx, gz, seed ^ 0xB4) * 30.0,
                    hash2(gx, gz, seed ^ 0xB5),
                );
                planted += 1;
            }
        }
    }

    fn add_plant(&mut self, sp: usize, x: f32, z: f32, age: f32, r: f32) -> u32 {
        let (a0, nv) = self.species_archs[sp];
        let grown = a0 + ((r * 997.0) as u16 % (nv - species::YOUNG[sp] as u16));
        let spc = &species::ALL[sp];
        let mut p = Plant {
            pos: Vec3::new(x, self.terrain.height(x, z), z),
            yaw: r * 6283.0 % std::f32::consts::TAU,
            species: sp as u8,
            arch: grown,
            grown,
            age,
            max_age: match spc.form {
                Form::Fern => 25.0,
                Form::Shrub => 60.0,
                _ => 140.0 + (r * 31.0).fract() * 220.0,
            },
            life: Life::Growing,
            fall_dir: (r * 7919.0).fract() * std::f32::consts::TAU,
            hue: (r * 104_729.0).fract(),
        };
        p.arch = self.shape_for(&p);
        if self.free.is_empty() && self.plants.len() >= self.max_plants {
            return u32::MAX;
        }
        let id = if let Some(id) = self.free.pop() {
            self.plants[id as usize] = p;
            id
        } else {
            self.plants.push(p);
            (self.plants.len() - 1) as u32
        };
        let c = self.cell_of(p.pos);
        self.grid[c].push(id);
        id
    }

    /// The archetype that shows a plant at its present height: a young one while it is small.
    fn shape_for(&self, p: &Plant) -> u16 {
        let sp = p.species as usize;
        let (a0, nv) = self.species_archs[sp];
        let young = species::YOUNG[sp] as u16;
        if young == 0 {
            return p.grown;
        }
        let shape = a0 + nv - young + (p.grown - a0) % young;
        if self.height_of(p) < self.archs[shape as usize].height * 0.9 { shape } else { p.grown }
    }

    /// Height (m) a plant of this age reaches.
    #[must_use]
    pub fn height_of(&self, p: &Plant) -> f32 {
        let sp = &species::ALL[p.species as usize];
        let full = self.archs[p.grown as usize].height;
        full * (1.0 - (-p.age / growth_tau(sp)).exp()).max(0.03)
    }

    /// Scale applied to the archetype for this plant.
    #[must_use]
    pub fn scale_of(&self, p: &Plant) -> f32 {
        self.height_of(p) / self.archs[p.arch as usize].height
    }

    /// Advance the forest by `years` (and falling animations by `real_dt` s).
    pub fn step(&mut self, years: f32, real_dt: f32) {
        // falling trees animate in real time
        for p in &mut self.plants {
            if let Life::Falling(t) = &mut p.life {
                *t += real_dt;
                self.dirty = true;
                if *t > 3.0 {
                    p.life = Life::Log(0.0);
                }
            }
        }
        if years <= 0.0 {
            return;
        }
        self.year += years;
        self.dirty = true;
        let n = self.plants.len();
        let mut fall_now = Vec::new();
        let mut gone = Vec::new();
        for i in 0..n {
            let p = self.plants[i];
            match p.life {
                Life::Growing => {
                    self.plants[i].age += years;
                    self.plants[i].arch = self.shape_for(&self.plants[i]);
                    let h = self.height_of(&p);
                    // shade from taller neighbours
                    let mut taller = 0;
                    let c = self.cell_of(p.pos);
                    for &j in &self.grid[c] {
                        let q = &self.plants[j as usize];
                        if j as usize != i
                            && q.life == Life::Growing
                            && q.species < species::FIRST_UNDERSTORY as u8
                            && q.pos.distance_squared(p.pos) < 36.0
                            && self.height_of(q) > h * 1.3
                        {
                            taller += 1;
                        }
                    }
                    let understory = p.species as usize >= species::FIRST_UNDERSTORY;
                    let age_risk = (p.age / p.max_age).powi(6) * 0.08;
                    let shade_risk = if understory {
                        0.0
                    } else {
                        taller as f32 * 0.012
                    };
                    let risk = (0.0015 + age_risk + shade_risk) * years;
                    if self.rng.f() < risk {
                        if understory {
                            gone.push(i);
                        } else {
                            fall_now.push(i);
                        }
                    }
                }
                Life::Log(t) => {
                    let t = t + years;
                    if t > 22.0 {
                        gone.push(i);
                    } else {
                        self.plants[i].life = Life::Log(t);
                    }
                }
                _ => {}
            }
        }
        for i in fall_now {
            self.plants[i].life = Life::Falling(0.0);
            self.stats.died += 1;
        }
        for i in gone {
            let p = self.plants[i];
            if matches!(p.life, Life::Log(_)) {
                self.stats.rotted += 1;
            }
            self.plants[i].life = Life::Gone;
            let c = self.cell_of(p.pos);
            self.grid[c].retain(|&j| j as usize != i);
            self.free.push(i as u32);
        }
        // new seedlings in gaps, of a species growing nearby
        let tries = (self.cfg.trees as f32 * 0.004 * years) as usize + 1;
        for _ in 0..tries {
            let x = self.rng.range(-0.5, 0.5) * self.cfg.size;
            let z = self.rng.range(-0.5, 0.5) * self.cfg.size;
            if self.rng.f() > self.terrain.forest_density(x, z) {
                continue;
            }
            let here = Vec3::new(x, 0.0, z);
            let c = self.cell_of(here);
            let mut crowded = false;
            let mut parent = None;
            for &j in &self.grid[c] {
                let q = &self.plants[j as usize];
                if q.life != Life::Growing || q.species as usize >= species::FIRST_UNDERSTORY {
                    continue;
                }
                let d2 = (q.pos.x - x).powi(2) + (q.pos.z - z).powi(2);
                if d2 < 16.0 {
                    crowded = true;
                    break;
                }
                parent = Some(q.species as usize);
            }
            if crowded {
                continue;
            }
            let r = self.rng.f();
            let sp = parent.unwrap_or_else(|| self.tree_species_at(x, z, r));
            let r = self.rng.f();
            self.add_plant(sp, x, z, 0.5, r);
            self.stats.sprouted += 1;
        }
    }

    /// Compute per-plant packed life state, tree-local directional crown-shyness
    /// pressure, and phototropic clearing lean strength using the spatial grid.
    #[must_use]
    pub fn compute_crown_shyness(&self) -> Vec<u32> {
        let n = self.plants.len();
        let mut out = Vec::with_capacity(n);
        let mut heights = vec![0.0_f32; n];
        let mut radii = vec![0.0_f32; n];
        for (i, p) in self.plants.iter().enumerate() {
            if matches!(p.life, Life::Growing) && (p.species as usize) < species::FIRST_UNDERSTORY {
                let s = self.scale_of(p);
                let a = &self.archs[p.arch as usize];
                heights[i] = a.height * s;
                radii[i] = a.crown_radius * s;
            }
        }
        let half = self.cfg.size * 0.5;
        let max_g = (self.grid_n - 1) as isize;
        for (i, p) in self.plants.iter().enumerate() {
            let base_state = match p.life {
                Life::Growing | Life::Falling(_) => 1,
                Life::Log(_) => 2,
                Life::Gone => 0,
            };
            let p_h = heights[i];
            if p_h <= 0.0 {
                out.push(base_state);
                continue;
            }
            let p_r = radii[i];
            let gx = (((p.pos.x + half) / GRID_CELL).floor() as isize).clamp(0, max_g);
            let gz = (((p.pos.z + half) / GRID_CELL).floor() as isize).clamp(0, max_g);
            let reach = (((p_r * 2.2) / GRID_CELL).ceil() as isize).clamp(1, 2);
            let x0 = (gx - reach).max(0) as usize;
            let x1 = (gx + reach).min(max_g) as usize;
            let z0 = (gz - reach).max(0) as usize;
            let z1 = (gz + reach).min(max_g) as usize;
            let min_qh = 0.55 * p_h;
            let cy = p.yaw.cos();
            let sy = p.yaw.sin();
            let mut px = 0.0_f32;
            let mut nx = 0.0_f32;
            let mut pz = 0.0_f32;
            let mut nz = 0.0_f32;
            for cell_z in z0..=z1 {
                let row = cell_z * self.grid_n;
                for cell_x in x0..=x1 {
                    for &ju in &self.grid[row + cell_x] {
                        let j = ju as usize;
                        if j == i {
                            continue;
                        }
                        let q_h = heights[j];
                        if q_h < min_qh {
                            continue;
                        }
                        let q = &self.plants[j];
                        let q_r = radii[j];
                        let dx = q.pos.x - p.pos.x;
                        let dz = q.pos.z - p.pos.z;
                        let d2 = dx * dx + dz * dz;
                        let sum_r = p_r + q_r;
                        let thresh = sum_r * 1.18;
                        if d2 <= 0.04 || d2 >= thresh * thresh {
                            continue;
                        }
                        let d = d2.sqrt();
                        let press = (((thresh - d) / (sum_r * 0.75).max(0.5)).clamp(0.0, 1.0))
                            * (q_h / p_h.max(0.5)).clamp(0.4, 1.4);
                        let inv_d = 1.0 / d;
                        let ux = dx * inv_d;
                        let uz = dz * inv_d;
                        // Inverse of WGSL tree_rot(yaw, v): rotate world dir by -yaw into tree-local XZ.
                        let lx = cy * ux + sy * uz;
                        let lz = -sy * ux + cy * uz;
                        px += lx.max(0.0) * press;
                        nx += (-lx).max(0.0) * press;
                        pz += lz.max(0.0) * press;
                        nz += (-lz).max(0.0) * press;
                    }
                }
            }
            let lean = (px - nx).hypot(pz - nz).clamp(0.0, 1.0);
            out.push(pack_state_crowd(
                1,
                px.min(1.0),
                nx.min(1.0),
                pz.min(1.0),
                nz.min(1.0),
                lean,
            ));
        }
        out
    }

    /// GPU instances for every plant slot (gone slots have state 0).
    #[must_use]
    pub fn instances(&self) -> Vec<Instance> {
        let packed_states = self.compute_crown_shyness();
        self.plants
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let scale = self.scale_of(p);
                let (fall, leaf_mul, decay) = match p.life {
                    Life::Growing => (0.0, 1.0, 0.0),
                    Life::Falling(t) => {
                        let f = (t / 2.2).clamp(0.0, 1.0);
                        (f * f, (1.0 - t / 3.0).max(0.25), 0.0)
                    }
                    Life::Log(y) => (1.0, 0.0, (y / 22.0).clamp(0.0, 1.0)),
                    Life::Gone => (0.0, 0.0, 0.0),
                };
                Instance {
                    pos: p.pos.to_array(),
                    yaw: p.yaw,
                    scale,
                    arch: u32::from(p.arch),
                    fall,
                    fall_dir: p.fall_dir,
                    leaf_mul,
                    hue: p.hue,
                    state: packed_states[i],
                    decay,
                }
            })
            .collect()
    }

    /// Trunk colliders of every tree whose base is inside the box (x, z).
    #[must_use]
    /// Rocks whose centre lies in an xz box, for colliders (each is a block
    /// of `radius` around `pos`, `height` tall, buried ~0.74·height below).
    pub fn rocks_in(&self, min: Vec2, max: Vec2) -> Vec<crate::rocks::Rock> {
        self.rocks
            .iter()
            .filter(|r| {
                r.pos.x >= min.x && r.pos.x <= max.x && r.pos.z >= min.y && r.pos.z <= max.y
            })
            .copied()
            .collect()
    }

    pub fn trees_in(&self, min: Vec2, max: Vec2) -> Vec<TrunkCollider> {
        let mut out = Vec::new();
        let g0x = (((min.x + self.cfg.size * 0.5) / GRID_CELL).floor().max(0.0) as usize)
            .min(self.grid_n - 1);
        let g1x = (((max.x + self.cfg.size * 0.5) / GRID_CELL).floor().max(0.0) as usize)
            .min(self.grid_n - 1);
        let g0z = (((min.y + self.cfg.size * 0.5) / GRID_CELL).floor().max(0.0) as usize)
            .min(self.grid_n - 1);
        let g1z = (((max.y + self.cfg.size * 0.5) / GRID_CELL).floor().max(0.0) as usize)
            .min(self.grid_n - 1);
        for gz in g0z..=g1z {
            for gx in g0x..=g1x {
                for &i in &self.grid[gz * self.grid_n + gx] {
                    let p = &self.plants[i as usize];
                    if p.pos.x < min.x || p.pos.x > max.x || p.pos.z < min.y || p.pos.z > max.y {
                        continue;
                    }
                    let sp = &species::ALL[p.species as usize];
                    if matches!(sp.form, Form::Fern) {
                        continue;
                    }
                    let a = &self.archs[p.arch as usize];
                    let s = self.scale_of(p);
                    let (axis, fallen) = match p.life {
                        Life::Growing => (Vec3::Y, false),
                        Life::Falling(_) | Life::Log(_) => (
                            Vec3::new(p.fall_dir.cos(), 0.08, p.fall_dir.sin()).normalize(),
                            true,
                        ),
                        Life::Gone => continue,
                    };
                    out.push(TrunkCollider {
                        id: i,
                        base: p.pos,
                        axis,
                        radius: a.trunk_radius * s,
                        height: a.height * s * 0.7,
                        species: sp.name,
                        fallen,
                    });
                }
            }
        }
        out
    }

    /// Living plants, trees and understory.
    #[must_use]
    pub fn counts(&self) -> (usize, usize, usize) {
        let mut t = 0;
        let mut u = 0;
        let mut logs = 0;
        for p in &self.plants {
            match p.life {
                Life::Growing | Life::Falling(_)
                    if (p.species as usize) < species::FIRST_UNDERSTORY =>
                {
                    t += 1
                }
                Life::Growing => u += 1,
                Life::Log(_) => logs += 1,
                _ => {}
            }
        }
        (t, u, logs)
    }
}

fn smooth01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Young broadleaf trees have their own shape, and changing it never changes the height.
    #[test]
    fn a_tree_grows_from_the_young_shape_into_its_own() {
        let mut archs = Vec::new();
        for (si, sp) in species::ALL.iter().enumerate() {
            for v in 0..species::VARIANTS[si] {
                let young = v >= species::VARIANTS[si] - species::YOUNG[si];
                let height = if young { species::young(sp).height.1 } else { sp.height.0 };
                archs.push(ArchInfo { species: si as u8, height, trunk_radius: 0.2, crown_radius: 2.0 });
            }
        }
        let cfg = WorldConfig { seed: 5, size: 128.0, grid: 33, trees: 0, understory: 0 };
        let mut f = Forest::new(cfg, archs);
        let ids: Vec<usize> = (0..species::ALL.len())
            .map(|sp| f.add_plant(sp, sp as f32 * 9.0 - 45.0, 0.0, 1.0, 0.37) as usize)
            .collect();
        for (sp, &i) in ids.iter().enumerate() {
            let p = f.plants[i];
            assert_eq!(p.arch != p.grown, species::YOUNG[sp] > 0, "{}", species::ALL[sp].name);
        }
        let mut alive = vec![true; ids.len()];
        let mut before: Vec<f32> = ids.iter().map(|&i| f.height_of(&f.plants[i])).collect();
        for _ in 0..200 {
            f.step(1.0, 0.0);
            for (sp, &i) in ids.iter().enumerate() {
                let p = f.plants[i];
                // a dead plant's slot may go to a seedling
                alive[sp] &= p.life == Life::Growing && usize::from(p.species) == sp && p.age > 1.0;
                if !alive[sp] {
                    continue;
                }
                let (h, shown) = (f.height_of(&p), f.scale_of(&p) * f.archs[p.arch as usize].height);
                assert!((shown - h).abs() < 1e-3, "drawn {shown} m tall, is {h}");
                assert!(h >= before[sp] && h < before[sp] + 1.5, "from {} to {h}", before[sp]);
                before[sp] = h;
            }
        }
        // every broadleaf tree that lived has its grown shape, and at least one did
        let grown: Vec<_> = (0..4).filter(|&sp| alive[sp]).map(|sp| f.plants[ids[sp]]).collect();
        assert!(!grown.is_empty() && grown.iter().all(|p| p.arch == p.grown));
    }

    #[test]
    fn crown_shyness_pack_roundtrip() {
        for state in 0..=2 {
            assert_eq!(pack_state_crowd(state, 0.0, 0.0, 0.0, 0.0, 0.0), state);
            let (st, crowd, lean) = unpack_state_crowd(state);
            assert_eq!(st, state);
            assert_eq!(crowd, [0.0; 4]);
            assert_eq!(lean, 0.0);
        }

        let cases = [
            (0, [0.0, 0.25, 0.5, 0.73], 1.0),
            (1, [1.0, 0.0, 0.37, 0.84], 0.62),
            (2, [0.12, 0.91, 0.0, 0.44], 0.31),
        ];
        let eps = 1.0 / 63.0 + 1e-6;
        for (state, crowd, lean) in cases {
            let packed = pack_state_crowd(state, crowd[0], crowd[1], crowd[2], crowd[3], lean);
            assert_eq!(packed & 3, state);
            let (st, out_c, out_l) = unpack_state_crowd(packed);
            assert_eq!(st, state);
            for (got, want) in out_c.iter().zip(crowd.iter()) {
                assert!((got - want).abs() <= eps, "got {got}, want {want}");
            }
            assert!((out_l - lean).abs() <= eps, "got {out_l}, want {lean}");
        }

        let clamped = pack_state_crowd(5, -0.5, 1.5, -2.0, 3.0, 9.0);
        let (st, crowd, lean) = unpack_state_crowd(clamped);
        assert_eq!(st, 1);
        assert_eq!(crowd, [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(lean, 1.0);
    }

    #[test]
    fn isolated_tree_zero_crowd_and_crowded_stand_directional() {
        let mut archs = Vec::new();
        for (si, _) in species::ALL.iter().enumerate() {
            for _ in 0..species::VARIANTS[si] {
                archs.push(ArchInfo {
                    species: si as u8,
                    height: 20.0,
                    trunk_radius: 0.3,
                    crown_radius: 6.0,
                });
            }
        }
        let cfg = WorldConfig {
            seed: 7,
            size: 128.0,
            grid: 33,
            trees: 0,
            understory: 0,
        };
        let mut f = Forest::new(cfg.clone(), archs.clone());
        let a = f.add_plant(0, 0.0, 0.0, 400.0, 0.3) as usize;
        f.plants[a].yaw = 0.0;
        assert_eq!(f.instances()[a].state, 1);

        let b = f.add_plant(0, 6.0, 0.0, 400.0, 0.3) as usize;
        assert_ne!(b, u32::MAX as usize);
        let (st, crowd, lean) = unpack_state_crowd(f.instances()[a].state);
        assert_eq!(st, 1);
        assert!(crowd[0] > 0.2, "expected +X pressure, got {crowd:?}");
        assert_eq!(crowd[1], 0.0, "expected zero -X pressure, got {crowd:?}");
        assert_eq!(crowd[2], 0.0, "expected zero +Z pressure, got {crowd:?}");
        assert_eq!(crowd[3], 0.0, "expected zero -Z pressure, got {crowd:?}");
        assert!(lean > 0.2, "expected lean > 0.2, got {lean}");

        // With yaw = +PI/2, tree_rot(+PI/2, local (1,0,0)) = world (0,0,+1),
        // so a neighbor at world +Z must map to local +X.
        let mut f_rot = Forest::new(cfg, archs);
        let c = f_rot.add_plant(0, 0.0, 0.0, 400.0, 0.3) as usize;
        f_rot.plants[c].yaw = std::f32::consts::FRAC_PI_2;
        let d = f_rot.add_plant(0, 0.0, 6.0, 400.0, 0.3) as usize;
        assert_ne!(d, u32::MAX as usize);
        let (st_r, crowd_r, lean_r) = unpack_state_crowd(f_rot.instances()[c].state);
        assert_eq!(st_r, 1);
        assert!(
            crowd_r[0] > 0.2,
            "expected local +X pressure for yaw=PI/2 & neighbor +Z, got {crowd_r:?}"
        );
        assert_eq!(crowd_r[1], 0.0, "expected zero -X pressure, got {crowd_r:?}");
        assert_eq!(crowd_r[2], 0.0, "expected zero +Z pressure, got {crowd_r:?}");
        assert_eq!(crowd_r[3], 0.0, "expected zero -Z pressure, got {crowd_r:?}");
        assert!(lean_r > 0.2, "expected lean > 0.2, got {lean_r}");
    }
}
