// SPDX-License-Identifier: MPL-2.0
//! Pure-Rust spatial occupancy (`Footprints`), SAT oriented-box index (`RectIndex`),
//! Tensor-Field + Jobard–Lefer streamline street planner, building lots, fountain plazas,
//! flora, harbor boats, vehicle spawns, and compact `.fpck-v2` deterministic world seed.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};

use crate::types::{
    Biome, BoatPlacement, BuildingLot, FountainPlaza, StreetKind, StreetPolyline, TreeInstance,
    TreeKind, VehicleKind, VehicleSpawn, WORLD_HALF_M, WORLD_SIZE_M,
};
use crate::world_gen::{AegeanTerrain, fbm2, hash2};

// ---------------------------------------------------------------------------
// Deterministic Zero-Dependency PRNG (SplitMix64)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    #[inline]
    fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    #[inline]
    fn chance(&mut self, p: f32) -> bool {
        self.next_f32() < p
    }
}

// ---------------------------------------------------------------------------
// Footprints: Spatial Occupancy Hash Grid
// ---------------------------------------------------------------------------

#[inline]
fn pack_cell(ix: i32, iz: i32) -> u64 {
    (((ix as u32) as u64) << 32) | ((iz as u32) as u64)
}

/// Pure-Rust port of `athenaion`'s spatial occupancy hash for reserving plazas,
/// streets, roads, and building footprints during city generation.
#[derive(Debug, Clone)]
pub struct Footprints {
    cell_size: f32,
    inv_cell: f32,
    occupied: HashSet<u64>,
}

impl Footprints {
    pub fn new(cell_size: f32) -> Self {
        let cs = cell_size.max(0.5);
        Self {
            cell_size: cs,
            inv_cell: 1.0 / cs,
            occupied: HashSet::with_capacity(65_536),
        }
    }

    #[inline]
    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.occupied.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.occupied.is_empty()
    }

    /// Marks all grid cells overlapping circle `(cx, cz, r)` as occupied.
    pub fn add_circle(&mut self, cx: f32, cz: f32, r: f32) {
        let rr = r.max(0.0);
        let min_x = ((cx - rr) * self.inv_cell).floor() as i32;
        let max_x = ((cx + rr) * self.inv_cell).floor() as i32;
        let min_z = ((cz - rr) * self.inv_cell).floor() as i32;
        let max_z = ((cz + rr) * self.inv_cell).floor() as i32;
        let eff_r = rr + self.cell_size * 0.45;
        let eff_r2 = eff_r * eff_r;

        for ix in min_x..=max_x {
            let px = (ix as f32 + 0.5) * self.cell_size;
            let dx = px - cx;
            for iz in min_z..=max_z {
                let pz = (iz as f32 + 0.5) * self.cell_size;
                let dz = pz - cz;
                if dx * dx + dz * dz <= eff_r2 {
                    self.occupied.insert(pack_cell(ix, iz));
                }
            }
        }
    }

    /// Marks all grid cells overlapping oriented rectangle `(cx, cz, half_w, half_d, rot_y)`.
    pub fn add_rect(&mut self, cx: f32, cz: f32, half_w: f32, half_d: f32, rot_y: f32) {
        let c = rot_y.cos();
        let s = rot_y.sin();
        let ext_x = half_w.abs() * c.abs() + half_d.abs() * s.abs();
        let ext_z = half_w.abs() * s.abs() + half_d.abs() * c.abs();

        let min_x = ((cx - ext_x) * self.inv_cell).floor() as i32;
        let max_x = ((cx + ext_x) * self.inv_cell).floor() as i32;
        let min_z = ((cz - ext_z) * self.inv_cell).floor() as i32;
        let max_z = ((cz + ext_z) * self.inv_cell).floor() as i32;

        let pad = self.cell_size * 0.35;
        let hw = half_w + pad;
        let hd = half_d + pad;

        for ix in min_x..=max_x {
            let px = (ix as f32 + 0.5) * self.cell_size - cx;
            for iz in min_z..=max_z {
                let pz = (iz as f32 + 0.5) * self.cell_size - cz;
                let lx = px * c + pz * s;
                let lz = -px * s + pz * c;
                if lx.abs() <= hw && lz.abs() <= hd {
                    self.occupied.insert(pack_cell(ix, iz));
                }
            }
        }
    }

    /// Marks a polyline corridor of half-width `half_width` as occupied.
    pub fn add_path(&mut self, pts: &[[f32; 3]], half_width: f32) {
        if pts.is_empty() {
            return;
        }
        if pts.len() == 1 {
            self.add_circle(pts[0][0], pts[0][2], half_width);
            return;
        }
        let step = (half_width * 0.65).max(1.5);
        for seg in pts.windows(2) {
            let a = seg[0];
            let b = seg[1];
            let dx = b[0] - a[0];
            let dz = b[2] - a[2];
            let len = (dx * dx + dz * dz).sqrt();
            let steps = ((len / step).ceil() as usize).max(1);
            for i in 0..=steps {
                let t = i as f32 / steps as f32;
                self.add_circle(a[0] + dx * t, a[2] + dz * t, half_width);
            }
        }
    }

    /// Returns `true` if no occupied cell intersects circle `(cx, cz, r)`.
    pub fn is_free(&self, cx: f32, cz: f32, r: f32) -> bool {
        let rr = r.max(0.0);
        let min_x = ((cx - rr) * self.inv_cell).floor() as i32;
        let max_x = ((cx + rr) * self.inv_cell).floor() as i32;
        let min_z = ((cz - rr) * self.inv_cell).floor() as i32;
        let max_z = ((cz + rr) * self.inv_cell).floor() as i32;
        let eff_r = rr + self.cell_size * 0.25;
        let eff_r2 = eff_r * eff_r;

        for ix in min_x..=max_x {
            let px = (ix as f32 + 0.5) * self.cell_size;
            let dx = px - cx;
            for iz in min_z..=max_z {
                let pz = (iz as f32 + 0.5) * self.cell_size;
                let dz = pz - cz;
                if dx * dx + dz * dz <= eff_r2 && self.occupied.contains(&pack_cell(ix, iz)) {
                    return false;
                }
            }
        }
        true
    }

    /// Returns `true` if no occupied cell intersects oriented rectangle `(cx, cz, half_w, half_d, rot_y)`.
    pub fn is_rect_free(&self, cx: f32, cz: f32, half_w: f32, half_d: f32, rot_y: f32) -> bool {
        let c = rot_y.cos();
        let s = rot_y.sin();
        let ext_x = half_w.abs() * c.abs() + half_d.abs() * s.abs();
        let ext_z = half_w.abs() * s.abs() + half_d.abs() * c.abs();

        let min_x = ((cx - ext_x) * self.inv_cell).floor() as i32;
        let max_x = ((cx + ext_x) * self.inv_cell).floor() as i32;
        let min_z = ((cz - ext_z) * self.inv_cell).floor() as i32;
        let max_z = ((cz + ext_z) * self.inv_cell).floor() as i32;

        let pad = self.cell_size * 0.15;
        let hw = half_w + pad;
        let hd = half_d + pad;

        for ix in min_x..=max_x {
            let px = (ix as f32 + 0.5) * self.cell_size - cx;
            for iz in min_z..=max_z {
                let pz = (iz as f32 + 0.5) * self.cell_size - cz;
                let lx = px * c + pz * s;
                let lz = -px * s + pz * c;
                if lx.abs() <= hw && lz.abs() <= hd && self.occupied.contains(&pack_cell(ix, iz)) {
                    return false;
                }
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------
// RectIndex: SAT Oriented-Rectangle Spatial Index
// ---------------------------------------------------------------------------

/// 2D oriented bounding box in the XZ ground plane.
#[derive(Debug, Clone, Copy)]
pub struct Obb2D {
    pub cx: f32,
    pub cz: f32,
    pub hx: f32,
    pub hz: f32,
    pub rot_y: f32,
}

impl Obb2D {
    #[inline]
    pub fn new(cx: f32, cz: f32, hx: f32, hz: f32, rot_y: f32) -> Self {
        Self {
            cx,
            cz,
            hx,
            hz,
            rot_y,
        }
    }

    #[inline]
    fn bounding_radius(&self) -> f32 {
        (self.hx * self.hx + self.hz * self.hz).sqrt()
    }

    #[inline]
    fn aabb(&self, pad: f32) -> (f32, f32, f32, f32) {
        let c = self.rot_y.cos().abs();
        let s = self.rot_y.sin().abs();
        let ex = (self.hx + pad) * c + (self.hz + pad) * s;
        let ez = (self.hx + pad) * s + (self.hz + pad) * c;
        (self.cx - ex, self.cx + ex, self.cz - ez, self.cz + ez)
    }
}

/// Exact 2D Separating Axis Theorem (SAT) overlap test for two oriented rectangles.
#[inline]
pub fn obb_overlap(a: &Obb2D, b: &Obb2D) -> bool {
    let dx = b.cx - a.cx;
    let dz = b.cz - a.cz;
    let r_sum = a.bounding_radius() + b.bounding_radius();
    if dx * dx + dz * dz > r_sum * r_sum {
        return false;
    }

    let (sa, ca) = a.rot_y.sin_cos();
    let (sb, cb) = b.rot_y.sin_cos();

    // Local axes of A and B: right = (cos, sin), forward = (-sin, cos).
    let axes = [(ca, sa), (-sa, ca), (cb, sb), (-sb, cb)];

    let a_u = (ca, sa);
    let a_v = (-sa, ca);
    let b_u = (cb, sb);
    let b_v = (-sb, cb);

    for &(ax, az) in &axes {
        let dist = (dx * ax + dz * az).abs();
        let proj_a =
            a.hx * (a_u.0 * ax + a_u.1 * az).abs() + a.hz * (a_v.0 * ax + a_v.1 * az).abs();
        let proj_b =
            b.hx * (b_u.0 * ax + b_u.1 * az).abs() + b.hz * (b_v.0 * ax + b_v.1 * az).abs();
        if dist >= proj_a + proj_b {
            return false;
        }
    }
    true
}

/// Exact oriented-rectangle vs circle overlap test in XZ.
#[inline]
pub fn obb_circle_overlap(obb: &Obb2D, cx: f32, cz: f32, radius: f32) -> bool {
    let dx = cx - obb.cx;
    let dz = cz - obb.cz;
    let max_r = obb.bounding_radius() + radius;
    if dx * dx + dz * dz > max_r * max_r {
        return false;
    }
    let (s, c) = obb.rot_y.sin_cos();
    // Transform into OBB local frame (inverse of x' = x*c + z*s, z' = -x*s + z*c).
    let lx = dx * c - dz * s;
    let lz = dx * s + dz * c;
    let qx = lx.abs() - obb.hx;
    let qz = lz.abs() - obb.hz;
    let ox = qx.max(0.0);
    let oz = qz.max(0.0);
    ox * ox + oz * oz < radius * radius
}

/// Spatial hash acceleration structure for fast SAT oriented-rectangle queries.
#[derive(Debug, Clone)]
pub struct RectIndex {
    cell_size: f32,
    inv_cell: f32,
    rects: Vec<Obb2D>,
    cells: HashMap<u64, Vec<usize>>,
}

impl RectIndex {
    pub fn new(cell_size: f32) -> Self {
        let cs = cell_size.max(4.0);
        Self {
            cell_size: cs,
            inv_cell: 1.0 / cs,
            rects: Vec::with_capacity(1200),
            cells: HashMap::with_capacity(4096),
        }
    }

    pub fn insert(&mut self, obb: Obb2D) {
        let idx = self.rects.len();
        self.rects.push(obb);
        let (min_x, max_x, min_z, max_z) = obb.aabb(0.0);
        let ix0 = (min_x * self.inv_cell).floor() as i32;
        let ix1 = (max_x * self.inv_cell).floor() as i32;
        let iz0 = (min_z * self.inv_cell).floor() as i32;
        let iz1 = (max_z * self.inv_cell).floor() as i32;

        for ix in ix0..=ix1 {
            for iz in iz0..=iz1 {
                self.cells.entry(pack_cell(ix, iz)).or_default().push(idx);
            }
        }
    }

    /// Returns `true` if `candidate` (expanded by `padding`) overlaps any stored OBB.
    pub fn overlaps_any(&self, candidate: &Obb2D, padding: f32) -> bool {
        let inflated = Obb2D::new(
            candidate.cx,
            candidate.cz,
            candidate.hx + padding,
            candidate.hz + padding,
            candidate.rot_y,
        );
        let (min_x, max_x, min_z, max_z) = inflated.aabb(0.0);
        let ix0 = (min_x * self.inv_cell).floor() as i32;
        let ix1 = (max_x * self.inv_cell).floor() as i32;
        let iz0 = (min_z * self.inv_cell).floor() as i32;
        let iz1 = (max_z * self.inv_cell).floor() as i32;

        for ix in ix0..=ix1 {
            for iz in iz0..=iz1 {
                if let Some(bucket) = self.cells.get(&pack_cell(ix, iz)) {
                    for &idx in bucket {
                        if obb_overlap(&inflated, &self.rects[idx]) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Fast O(1) collision query against all indexed building OBBs for an actor circle.
    pub fn overlaps_circle(&self, cx: f32, cz: f32, radius: f32) -> bool {
        let r = radius.max(0.0);
        let ix0 = ((cx - r) * self.inv_cell).floor() as i32;
        let ix1 = ((cx + r) * self.inv_cell).floor() as i32;
        let iz0 = ((cz - r) * self.inv_cell).floor() as i32;
        let iz1 = ((cz + r) * self.inv_cell).floor() as i32;

        for ix in ix0..=ix1 {
            for iz in iz0..=iz1 {
                if let Some(bucket) = self.cells.get(&pack_cell(ix, iz)) {
                    for &idx in bucket {
                        if obb_circle_overlap(&self.rects[idx], cx, cz, r) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rects.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rects.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Tensor-Field + Jobard–Lefer Streamline Integrator
// ---------------------------------------------------------------------------

/// Evaluates the 2D city tensor field at `(x, z)` returning `(major_dir, minor_dir)`.
/// Major follows terrain contours, Acropolis encirclement, and harbor promenade;
/// minor follows orthogonal downhill stepped-alley directions.
fn eval_tensor_field(terrain: &AegeanTerrain, x: f32, z: f32, seed: u32) -> ([f32; 2], [f32; 2]) {
    let mut t00 = 0.0_f32;
    let mut t01 = 0.0_f32;

    let mut add_dir = |dx: f32, dz: f32, weight: f32| {
        let len = (dx * dx + dz * dz).sqrt();
        if len > 1e-5 && weight > 0.0 {
            let ux = dx / len;
            let uz = dz / len;
            // Traceless symmetric 2x2 tensor for orientation θ: [cos(2θ), sin(2θ)].
            let c2 = ux * ux - uz * uz;
            let s2 = 2.0 * ux * uz;
            t00 += c2 * weight;
            t01 += s2 * weight;
        }
    };

    // 1. Terrain contour tangent (-nz, nx) weighted by local slope.
    let n = terrain.normal_at(x, z);
    let slope_mag = (n[0] * n[0] + n[2] * n[2]).sqrt();
    if slope_mag > 0.015 {
        add_dir(-n[2], n[0], 1.45 * (slope_mag * 5.0).min(1.5));
    }

    // 2. Radial-tangential sweep around the Acropolis massif (330, -140).
    let adx = x - AegeanTerrain::ACROPOLIS_CENTER[0];
    let adz = z - AegeanTerrain::ACROPOLIS_CENTER[2];
    let ar = (adx * adx + adz * adz).sqrt().max(1.0);
    let ac_weight = (260.0 / (ar + 90.0)).powi(2) * 1.8;
    add_dir(-adz, adx, ac_weight);

    // 3. Harbor-parallel alignment near southern Old Town waterfront (z ≈ 220..340).
    let harbor_w = ((z - 120.0) / 210.0).clamp(0.0, 1.0).powi(2) * 1.9;
    add_dir(1.0, 0.0, harbor_w);

    // 4. Organic Mediterranean Plaka warp (prevents rigid Manhattan grids).
    let warp_angle = fbm2(x * 0.0022, z * 0.0022, 2, seed ^ 0x55AA) * 0.95;
    add_dir(warp_angle.cos(), warp_angle.sin(), 0.55);

    let theta = 0.5 * t01.atan2(t00);
    let major = [theta.cos(), theta.sin()];
    let minor = [-theta.sin(), theta.cos()];
    (major, minor)
}

/// Spatial grid for Jobard–Lefer streamline proximity queries.
struct StreamlineGrid {
    inv_cell: f32,
    cells: HashMap<u64, Vec<[f32; 2]>>,
}

impl StreamlineGrid {
    fn new(cell_size: f32) -> Self {
        Self {
            inv_cell: 1.0 / cell_size.max(2.0),
            cells: HashMap::with_capacity(2048),
        }
    }

    fn insert(&mut self, p: [f32; 2]) {
        let ix = (p[0] * self.inv_cell).floor() as i32;
        let iz = (p[1] * self.inv_cell).floor() as i32;
        self.cells.entry(pack_cell(ix, iz)).or_default().push(p);
    }

    fn is_far_enough(&self, p: [f32; 2], min_dist: f32) -> bool {
        let ix = (p[0] * self.inv_cell).floor() as i32;
        let iz = (p[1] * self.inv_cell).floor() as i32;
        let md2 = min_dist * min_dist;
        for dx in -1..=1 {
            for dz in -1..=1 {
                if let Some(pts) = self.cells.get(&pack_cell(ix + dx, iz + dz)) {
                    for &q in pts {
                        let rx = p[0] - q[0];
                        let rz = p[1] - q[1];
                        if rx * rx + rz * rz < md2 {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

fn in_old_town_street_zone(terrain: &AegeanTerrain, x: f32, z: f32) -> bool {
    if !(-710.0..=185.0).contains(&x) || !(-440.0..=305.0).contains(&z) {
        return false;
    }
    let h = terrain.height_at(x, z);
    if !(3.2..=45.0).contains(&h) {
        return false;
    }
    if terrain.slope_at(x, z) > 0.52 {
        return false;
    }
    if terrain.road_sdf(x, z) < 5.5 {
        return false;
    }
    true
}

/// Traces one Jobard–Lefer streamline in both forward and backward directions using RK2.
fn trace_streamline(
    terrain: &AegeanTerrain,
    grid: &StreamlineGrid,
    seed_pt: [f32; 2],
    use_major: bool,
    step_ds: f32,
    d_test: f32,
    max_steps_each_way: usize,
    seed: u32,
) -> Vec<[f32; 3]> {
    if !in_old_town_street_zone(terrain, seed_pt[0], seed_pt[1])
        || !grid.is_far_enough(seed_pt, d_test)
    {
        return Vec::new();
    }

    let sample_dir = |x: f32, z: f32| -> [f32; 2] {
        let (maj, min) = eval_tensor_field(terrain, x, z, seed);
        if use_major { maj } else { min }
    };

    let trace_one_way = |sign: f32| -> Vec<[f32; 2]> {
        let mut pts: Vec<[f32; 2]> = Vec::with_capacity(max_steps_each_way);
        let mut cur = seed_pt;
        let init_d = sample_dir(cur[0], cur[1]);
        let mut prev_dir = [init_d[0] * sign, init_d[1] * sign];

        for step_i in 0..max_steps_each_way {
            // RK2 midpoint integration with consistent hemisphere alignment.
            let mut d1 = sample_dir(cur[0], cur[1]);
            if d1[0] * prev_dir[0] + d1[1] * prev_dir[1] < 0.0 {
                d1 = [-d1[0], -d1[1]];
            }
            let mid = [
                cur[0] + d1[0] * (step_ds * 0.5),
                cur[1] + d1[1] * (step_ds * 0.5),
            ];
            let mut d2 = sample_dir(mid[0], mid[1]);
            if d2[0] * d1[0] + d2[1] * d1[1] < 0.0 {
                d2 = [-d2[0], -d2[1]];
            }
            let next = [cur[0] + d2[0] * step_ds, cur[1] + d2[1] * step_ds];

            if !in_old_town_street_zone(terrain, next[0], next[1]) {
                break;
            }
            if step_i > 1 && !grid.is_far_enough(next, d_test) {
                break;
            }
            // Prevent tight self-intersection loops.
            let mut self_hit = false;
            if pts.len() > 4 {
                for &old in &pts[..pts.len() - 3] {
                    let dx = next[0] - old[0];
                    let dz = next[1] - old[1];
                    if dx * dx + dz * dz < (d_test * 0.7) * (d_test * 0.7) {
                        self_hit = true;
                        break;
                    }
                }
            }
            if self_hit {
                break;
            }

            pts.push(next);
            cur = next;
            prev_dir = d2;
        }
        pts
    };

    let mut back = trace_one_way(-1.0);
    let fwd = trace_one_way(1.0);
    back.reverse();

    let mut combined = Vec::with_capacity(back.len() + 1 + fwd.len());
    for p in back {
        combined.push([p[0], terrain.height_at(p[0], p[1]), p[1]]);
    }
    combined.push([
        seed_pt[0],
        terrain.height_at(seed_pt[0], seed_pt[1]),
        seed_pt[1],
    ]);
    for p in fwd {
        combined.push([p[0], terrain.height_at(p[0], p[1]), p[1]]);
    }
    combined
}

// ---------------------------------------------------------------------------
// CityLayout
// ---------------------------------------------------------------------------

/// Complete generated city, road network, plazas, flora, boats, vehicles, and
/// compact `.fpck-v2` deterministic world seed for the 6 km × 6 km Aegean world.
#[derive(Debug, Clone)]
pub struct CityLayout {
    pub footprints: Footprints,
    pub streets: Vec<StreetPolyline>,
    pub lots: Vec<BuildingLot>,
    pub fountains: Vec<FountainPlaza>,
    pub trees: Vec<TreeInstance>,
    pub boats: Vec<BoatPlacement>,
    pub vehicle_spawns: Vec<VehicleSpawn>,
    pub fpck_v2_seed_bytes: Vec<u8>,
    building_index: RectIndex,
}

impl CityLayout {
    /// Generates the complete Athenaion Aegean Open World layout deterministically.
    pub fn generate(terrain: &AegeanTerrain, seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0xA74E_A100);
        let seed_u32 = (seed as u32) ^ ((seed >> 32) as u32);

        let mut footprints = Footprints::new(2.5);
        let mut building_index = RectIndex::new(24.0);

        // -------------------------------------------------------------------
        // 1. Register Coastal Ring Highway & Countryside Spur Roads FIRST!
        //    (Before placing ANY FountainPlaza, BuildingLot, TreeInstance, or prop.)
        // -------------------------------------------------------------------
        let mut streets = Vec::with_capacity(128);

        // 1a. Grand Coastal Ring Highway (~5.5 km closed loop):
        //     7.5 m half-width + 3.5 m curb/sidewalk = 11.0 m clearance in Footprints.
        let mut hw_pts = terrain.highway_polyline();
        if let Some(&first) = hw_pts.first() {
            hw_pts.push(first); // close loop visually for polyline consumers
        }
        footprints.add_path(&hw_pts, 11.0);
        streets.push(StreetPolyline {
            points: hw_pts,
            half_width: 7.0,
            kind: StreetKind::CoastalHighway,
        });

        // 1b. Countryside Spur Roads:
        //     5.0 m half-width + 2.5 m shoulder = 7.5 m clearance in Footprints.
        for spur in terrain.country_road_polylines() {
            footprints.add_path(&spur, 7.5);
            streets.push(StreetPolyline {
                points: spur,
                half_width: 4.5,
                kind: StreetKind::CountryRoad,
            });
        }

        // -------------------------------------------------------------------
        // 2. Named Marble Fountain Plazas (verified clear of all roads)
        // -------------------------------------------------------------------
        let fountain_specs: &[(&'static str, f32, f32, f32, u8)] = &[
            ("Agora of Athenaion", -180.0, 20.0, 22.0, 3),
            ("Harbor Promenade Fountain", 0.0, 275.0, 19.0, 3),
            ("Plaka Cypress Square", -420.0, 80.0, 16.0, 2),
            ("Propylaea Terrace Fountain", 112.0, -140.0, 15.0, 2),
            ("Acropolis Sacred Basin", 286.0, -140.0, 14.0, 2),
            ("Kerameikos Artisans Plaza", -360.0, -220.0, 16.0, 2),
            ("Zeus Olympios Court", 65.0, 135.0, 17.0, 3),
            ("West Quay Mariners Square", -255.0, 305.0, 15.0, 2),
            ("East Quay Sailors Square", 240.0, 305.0, 15.0, 2),
            ("Lycabettus Overlook Fountain", -125.0, -305.0, 15.0, 2),
        ];

        let mut fountains = Vec::with_capacity(fountain_specs.len());
        for (idx, &(name, x, z, radius, tiers)) in fountain_specs.iter().enumerate() {
            if terrain.road_sdf(x, z) < 12.0 || !footprints.is_free(x, z, radius + 3.0) {
                continue;
            }
            let y = terrain.height_at(x, z);
            fountains.push(FountainPlaza {
                x,
                y,
                z,
                radius,
                tiers,
                seed: seed_u32.wrapping_add((idx as u32 + 1).wrapping_mul(0x1f35_79bd)),
                name,
            });
            // Reserve plaza + generous civic breathing ring before streets/lots.
            footprints.add_circle(x, z, radius + 3.0);
        }

        // -------------------------------------------------------------------
        // 2c. Old Town Contour Streets (major eigenvector streamlines).
        // -------------------------------------------------------------------
        let mut contour_grid = StreamlineGrid::new(21.0);
        let mut contour_seeds: Vec<[f32; 2]> = Vec::new();
        // Seed around Old Town fountain plazas first so streets radiate naturally.
        for f in &fountains {
            if (-700.0..=180.0).contains(&f.x) && (-430.0..=290.0).contains(&f.z) {
                for k in 0..4 {
                    let ang = (k as f32) * std::f32::consts::FRAC_PI_2 + 0.35;
                    contour_seeds.push([
                        f.x + ang.cos() * (f.radius + 6.0),
                        f.z + ang.sin() * (f.radius + 6.0),
                    ]);
                }
            }
        }
        // Grid of candidate seeds across Old Town.
        let mut sx = -680.0_f32;
        while sx <= 165.0 {
            let mut sz = -415.0_f32;
            while sz <= 280.0 {
                let jx = (hash2(sx as i32, sz as i32, seed_u32 ^ 0x101) - 0.5) * 16.0;
                let jz = (hash2(sx as i32, sz as i32, seed_u32 ^ 0x202) - 0.5) * 16.0;
                contour_seeds.push([sx + jx, sz + jz]);
                sz += 30.0;
            }
            sx += 34.0;
        }

        for spt in contour_seeds {
            let line = trace_streamline(terrain, &contour_grid, spt, true, 6.0, 16.0, 48, seed_u32);
            if line.len() >= 6 {
                for p in &line {
                    contour_grid.insert([p[0], p[2]]);
                }
                let hw = rng.range_f32(1.55, 2.25);
                footprints.add_path(&line, hw + 0.55);
                streets.push(StreetPolyline {
                    points: line,
                    half_width: hw,
                    kind: StreetKind::ContourStreet,
                });
            }
        }

        // 2d. Old Town Downhill Stepped Alleys (minor eigenvector streamlines).
        let mut alley_grid = StreamlineGrid::new(24.0);
        let mut alley_seeds: Vec<[f32; 2]> = Vec::new();
        let mut ax = -670.0_f32;
        while ax <= 155.0 {
            let mut az = -400.0_f32;
            while az <= 270.0 {
                let jx = (hash2(ax as i32, az as i32, seed_u32 ^ 0x303) - 0.5) * 18.0;
                let jz = (hash2(ax as i32, az as i32, seed_u32 ^ 0x404) - 0.5) * 18.0;
                alley_seeds.push([ax + jx, az + jz]);
                az += 32.0;
            }
            ax += 36.0;
        }

        for apt in alley_seeds {
            let line = trace_streamline(terrain, &alley_grid, apt, false, 6.0, 18.0, 36, seed_u32);
            if line.len() >= 5 {
                for p in &line {
                    alley_grid.insert([p[0], p[2]]);
                }
                let hw = rng.range_f32(1.25, 1.85);
                footprints.add_path(&line, hw + 0.45);
                streets.push(StreetPolyline {
                    points: line,
                    half_width: hw,
                    kind: StreetKind::SteppedAlley,
                });
            }
        }

        // -------------------------------------------------------------------
        // 3. Building Lots (600–1200+ strictly non-overlapping OBB lots)
        // -------------------------------------------------------------------
        let mut lots = Vec::with_capacity(1200);

        let try_place_lot = |lots: &mut Vec<BuildingLot>,
                             footprints: &mut Footprints,
                             building_index: &mut RectIndex,
                             lot: BuildingLot,
                             max_slope: f32,
                             min_road_clearance: f32,
                             side_padding: f32|
         -> bool {
            if lot.y_base < 2.8 {
                return false;
            }
            if terrain.slope_at(lot.x, lot.z) > max_slope {
                return false;
            }
            let half_w = lot.width * 0.5;
            let half_d = lot.depth * 0.5;
            let half_diag = (half_w * half_w + half_d * half_d).sqrt();
            if terrain.road_sdf(lot.x, lot.z) < (half_diag + min_road_clearance).max(4.5) {
                return false;
            }
            // Respect fountain plazas & streets via Footprints.
            if !footprints.is_rect_free(lot.x, lot.z, half_w, half_d, lot.rot_y) {
                return false;
            }
            // Strict SAT non-overlap against every existing building.
            let obb = Obb2D::new(lot.x, lot.z, half_w, half_d, lot.rot_y);
            if building_index.overlaps_any(&obb, side_padding) {
                return false;
            }
            // Verify corners are above water and not on a cliff drop-off.
            let (s, c) = lot.rot_y.sin_cos();
            let c1 = terrain.height_at(lot.x + c * half_w, lot.z + s * half_w);
            let c2 = terrain.height_at(lot.x - c * half_w, lot.z - s * half_w);
            if c1 < 2.2 || c2 < 2.2 || (c1 - c2).abs() > 6.5 {
                return false;
            }

            building_index.insert(obb);
            footprints.add_rect(lot.x, lot.z, half_w, half_d, lot.rot_y);
            lots.push(lot);
            true
        };

        // 3a. District 0: Dense Old Town row houses & palazzos packed wall-to-wall along winding alleys.
        let max_old_town_lots = 1350usize;
        let row_prob = 0.78_f32;
        for street in &streets {
            if !matches!(
                street.kind,
                StreetKind::ContourStreet | StreetKind::SteppedAlley
            ) {
                continue;
            }
            if lots.len() >= max_old_town_lots {
                break;
            }

            let pts = &street.points;
            for seg_i in 0..pts.len().saturating_sub(1) {
                if lots.len() >= max_old_town_lots {
                    break;
                }
                let a = pts[seg_i];
                let b = pts[seg_i + 1];
                let dx = b[0] - a[0];
                let dz = b[2] - a[2];
                let seg_len = (dx * dx + dz * dz).sqrt();
                if seg_len < 1.0 {
                    continue;
                }
                let tx = dx / seg_len;
                let tz = dz / seg_len;
                let nx = -tz;
                let nz = tx;
                let mx = 0.5 * (a[0] + b[0]);
                let mz = 0.5 * (a[2] + b[2]);

                for side in [-1.0_f32, 1.0_f32] {
                    if lots.len() >= max_old_town_lots {
                        break;
                    }
                    if !rng.chance(row_prob) {
                        continue;
                    }
                    let is_palazzo = rng.chance(0.24);
                    let width = if is_palazzo {
                        rng.range_f32(16.5, 22.0)
                    } else {
                        rng.range_f32(13.0, 18.0)
                    };
                    let depth = if is_palazzo {
                        rng.range_f32(13.0, 17.0)
                    } else {
                        rng.range_f32(11.0, 14.5)
                    };
                    let setback = street.half_width + depth * 0.5 + rng.range_f32(0.45, 1.05);
                    let lx = mx + nx * side * setback;
                    let lz = mz + nz * side * setback;

                    if !(-745.0..=210.0).contains(&lx) || !(-475.0..=305.0).contains(&lz) {
                        continue;
                    }

                    let floors: u8 = if is_palazzo {
                        if rng.chance(0.50) { 5 } else { 4 }
                    } else if rng.chance(0.55) {
                        4
                    } else {
                        3
                    };
                    let height = (floors as f32 * rng.range_f32(3.8, 4.2)
                        + rng.range_f32(1.0, 1.8))
                    .clamp(12.5, 22.0);
                    // Face the street cleanly.
                    let face_x = -nx * side;
                    let face_z = -nz * side;
                    let rot_y = face_x.atan2(face_z);
                    let y_base = terrain.height_at(lx, lz);

                    let lot = BuildingLot {
                        x: lx,
                        z: lz,
                        y_base,
                        width,
                        depth,
                        height,
                        rot_y,
                        floors,
                        style_seed: rng.next_u32(),
                        is_palazzo,
                        has_courtyard: is_palazzo && rng.chance(0.65) || rng.chance(0.22),
                        district: 0,
                    };
                    try_place_lot(
                        &mut lots,
                        &mut footprints,
                        &mut building_index,
                        lot,
                        0.48,
                        0.8,
                        0.16,
                    );
                }
            }
        }

        // 3b. District 0/1 infill: courtyard & plaza-ring buildings facing all 10 fountain plazas.
        for f in &fountains {
            let ring_n = 16usize;
            for k in 0..ring_n {
                if lots.len() >= max_old_town_lots {
                    break;
                }
                let ang =
                    (k as f32 / ring_n as f32) * std::f32::consts::TAU + rng.range_f32(-0.06, 0.06);
                let width = rng.range_f32(13.0, 19.0);
                let depth = rng.range_f32(11.0, 15.0);
                let r = f.radius + depth * 0.5 + rng.range_f32(3.0, 4.8);
                let lx = f.x + ang.cos() * r;
                let lz = f.z + ang.sin() * r;
                let rot_y = (-ang.cos()).atan2(-ang.sin());
                let is_palazzo = rng.chance(0.45);
                let floors = if is_palazzo { 4 } else { 3 };
                let district = if lz > 290.0 { 1 } else { 0 };
                let lot = BuildingLot {
                    x: lx,
                    z: lz,
                    y_base: terrain.height_at(lx, lz),
                    width,
                    depth,
                    height: (floors as f32 * 4.0 + 1.2).clamp(12.5, 19.0),
                    rot_y,
                    floors,
                    style_seed: rng.next_u32(),
                    is_palazzo,
                    has_courtyard: is_palazzo && rng.chance(0.55) || rng.chance(0.32),
                    district,
                };
                try_place_lot(
                    &mut lots,
                    &mut footprints,
                    &mut building_index,
                    lot,
                    0.46,
                    1.0,
                    0.22,
                );
            }
        }

        // 3c. District 1: Harbor Quay tavernas, warehouses & waterfront palazzos.
        let mut hx = -365.0_f32;
        while hx <= 365.0 {
            for &hz in &[316.0_f32, 292.0_f32] {
                let lx = hx + rng.range_f32(-2.0, 2.0);
                let lz = hz + rng.range_f32(-2.0, 2.0);
                let is_palazzo = rng.chance(0.32);
                let width = rng.range_f32(16.0, 26.0);
                let depth = rng.range_f32(12.0, 18.0);
                let floors = if is_palazzo || rng.chance(0.45) { 4 } else { 3 };
                let lot = BuildingLot {
                    x: lx,
                    z: lz,
                    y_base: terrain.height_at(lx, lz),
                    width,
                    depth,
                    height: (floors as f32 * rng.range_f32(4.0, 4.45) + rng.range_f32(1.0, 1.5))
                        .clamp(13.0, 19.0),
                    rot_y: rng.range_f32(-0.08, 0.08), // facing south toward Aegean harbor
                    floors,
                    style_seed: rng.next_u32(),
                    is_palazzo,
                    has_courtyard: rng.chance(0.25),
                    district: 1,
                };
                try_place_lot(
                    &mut lots,
                    &mut footprints,
                    &mut building_index,
                    lot,
                    0.35,
                    4.5,
                    0.75,
                );
            }
            hx += rng.range_f32(22.0, 30.0);
        }

        // 3d. District 2: Hillside Mediterranean Villas around Old Town & coastal overlooks.
        let mut villa_placed = 0usize;
        for _ in 0..900 {
            if villa_placed >= 130 {
                break;
            }
            let ang = rng.range_f32(0.0, std::f32::consts::TAU);
            let rad = rng.range_f32(520.0, 1120.0);
            let lx = ang.cos() * rad;
            let lz = ang.sin() * rad - 180.0;
            if lz > 380.0 || lz < -1180.0 {
                continue;
            }
            // Skip Acropolis summit itself.
            if (175.0..=485.0).contains(&lx) && (-325.0..=45.0).contains(&lz) {
                continue;
            }
            let h = terrain.height_at(lx, lz);
            if !(8.0..=105.0).contains(&h) {
                continue;
            }
            let width = rng.range_f32(12.0, 18.0);
            let depth = rng.range_f32(10.0, 15.0);
            let floors = if rng.chance(0.55) { 2 } else { 3 };
            let n = terrain.normal_at(lx, lz);
            // Orient villa facing downhill / toward sea view.
            let rot_y = n[0].atan2(n[2]);
            let lot = BuildingLot {
                x: lx,
                z: lz,
                y_base: h,
                width,
                depth,
                height: (floors as f32 * rng.range_f32(3.9, 4.25) + rng.range_f32(0.8, 1.3))
                    .clamp(9.0, 13.5),
                rot_y,
                floors,
                style_seed: rng.next_u32(),
                is_palazzo: rng.chance(0.28),
                has_courtyard: rng.chance(0.55),
                district: 2,
            };
            if try_place_lot(
                &mut lots,
                &mut footprints,
                &mut building_index,
                lot,
                0.38,
                4.0,
                0.75,
            ) {
                villa_placed += 1;
            }
        }

        // 3e. District 3: Attica Olive Countryside Farmhouses & Stone Cottages.
        let mut farm_placed = 0usize;
        for _ in 0..1400 {
            if farm_placed >= 150 {
                break;
            }
            let lx = rng.range_f32(-2450.0, 2450.0);
            let lz = rng.range_f32(-1260.0, 260.0);
            // Outside Old Town core.
            if (-800.0..=520.0).contains(&lx) && (-520.0..=360.0).contains(&lz) {
                continue;
            }
            let h = terrain.height_at(lx, lz);
            if !(10.0..=125.0).contains(&h) {
                continue;
            }
            let width = rng.range_f32(8.0, 13.0);
            let depth = rng.range_f32(6.5, 10.0);
            let floors = if rng.chance(0.75) { 1 } else { 2 };
            let lot = BuildingLot {
                x: lx,
                z: lz,
                y_base: h,
                width,
                depth,
                height: floors as f32 * 3.3 + 1.2,
                rot_y: rng.range_f32(0.0, std::f32::consts::TAU),
                floors,
                style_seed: rng.next_u32(),
                is_palazzo: false,
                has_courtyard: rng.chance(0.45),
                district: 3,
            };
            if try_place_lot(
                &mut lots,
                &mut footprints,
                &mut building_index,
                lot,
                0.34,
                5.5,
                0.75,
            ) {
                farm_placed += 1;
            }
        }

        // -------------------------------------------------------------------
        // 4. Flora: 8,000–12,000 Cypress, Olive, and Pine Trees
        // -------------------------------------------------------------------
        let mut trees = Vec::with_capacity(10_200);

        let try_push_tree = |trees: &mut Vec<TreeInstance>,
                             footprints: &Footprints,
                             building_index: &RectIndex,
                             x: f32,
                             z: f32,
                             kind: TreeKind,
                             scale: f32,
                             rot_y: f32,
                             t_seed: f32,
                             max_slope: f32|
         -> bool {
            let y = terrain.height_at(x, z);
            if !(2.4..=225.0).contains(&y) {
                return false;
            }
            if terrain.slope_at(x, z) > max_slope {
                return false;
            }
            if terrain.road_sdf(x, z) < 4.5 {
                return false;
            }
            if !footprints.is_free(x, z, 2.0) {
                return false;
            }
            if building_index.overlaps_circle(x, z, 2.6) {
                return false;
            }
            trees.push(TreeInstance {
                x,
                y,
                z,
                scale,
                rot_y,
                kind,
                seed: t_seed,
            });
            true
        };

        // 4a. Old Town courtyards & plaza edges (~620 trees).
        let mut ot_trees = 0usize;
        for _ in 0..5500 {
            if ot_trees >= 620 {
                break;
            }
            let x = rng.range_f32(-750.0, 220.0);
            let z = rng.range_f32(-480.0, 340.0);
            let kind = if rng.chance(0.62) {
                TreeKind::Cypress
            } else {
                TreeKind::Olive
            };
            let scale = rng.range_f32(0.78, 1.32);
            let rot_y = rng.range_f32(0.0, std::f32::consts::TAU);
            let t_seed = rng.next_f32();
            if try_push_tree(
                &mut trees,
                &footprints,
                &building_index,
                x,
                z,
                kind,
                scale,
                rot_y,
                t_seed,
                0.58,
            ) {
                ot_trees += 1;
            }
        }

        // 4b. Acropolis rocky slopes (~520 trees, keeping top plateau open for temples).
        let mut ac_trees = 0usize;
        for _ in 0..3200 {
            if ac_trees >= 520 {
                break;
            }
            let ang = rng.range_f32(0.0, std::f32::consts::TAU);
            let rad = rng.range_f32(95.0, 210.0);
            let x = AegeanTerrain::ACROPOLIS_CENTER[0] + ang.cos() * rad;
            let z = AegeanTerrain::ACROPOLIS_CENTER[2] + ang.sin() * (rad * 1.12);
            let y = terrain.height_at(x, z);
            if y > 71.0 || y < 14.0 {
                continue;
            }
            let kind = if rng.chance(0.55) {
                TreeKind::Cypress
            } else {
                TreeKind::Pine
            };
            let scale = rng.range_f32(0.72, 1.28);
            let rot_y = rng.range_f32(0.0, std::f32::consts::TAU);
            let t_seed = rng.next_f32();
            if try_push_tree(
                &mut trees,
                &footprints,
                &building_index,
                x,
                z,
                kind,
                scale,
                rot_y,
                t_seed,
                0.88,
            ) {
                ac_trees += 1;
            }
        }

        // 4c. Tholos Island (~45 wind-sculpted cypress & olive trees).
        let mut isl_trees = 0usize;
        for _ in 0..400 {
            if isl_trees >= 45 {
                break;
            }
            let ang = rng.range_f32(0.0, std::f32::consts::TAU);
            let rad = rng.range_f32(14.0, 96.0);
            let x = AegeanTerrain::THOLOS_ISLAND_CENTER[0] + ang.cos() * rad;
            let z = AegeanTerrain::THOLOS_ISLAND_CENTER[1] + ang.sin() * rad;
            let kind = if rng.chance(0.5) {
                TreeKind::Cypress
            } else {
                TreeKind::Olive
            };
            let scale = rng.range_f32(0.7, 1.15);
            let rot_y = rng.range_f32(0.0, std::f32::consts::TAU);
            let t_seed = rng.next_f32();
            if try_push_tree(
                &mut trees,
                &footprints,
                &building_index,
                x,
                z,
                kind,
                scale,
                rot_y,
                t_seed,
                0.65,
            ) {
                isl_trees += 1;
            }
        }

        // 4d. Vast Greek Olive Countryside & Mount Parnassus Foothills (~8,800 trees).
        let target_total_trees = 9_950usize;
        for _ in 0..36_000 {
            if trees.len() >= target_total_trees {
                break;
            }
            let x = rng.range_f32(-WORLD_HALF_M + 120.0, WORLD_HALF_M - 120.0);
            let z = rng.range_f32(-2250.0, 520.0);
            // Cluster groves naturally using low-frequency FBM density mask.
            let grove = fbm2(x * 0.0016, z * 0.0016, 2, seed_u32 ^ 0x7171);
            if grove < -0.28 && rng.chance(0.75) {
                continue;
            }

            let y = terrain.height_at(x, z);
            if !(3.0..=222.0).contains(&y) {
                continue;
            }

            let kind = if y > 105.0 || z < -1220.0 {
                if rng.chance(0.78) {
                    TreeKind::Pine
                } else {
                    TreeKind::Cypress
                }
            } else if grove > 0.12 {
                if rng.chance(0.76) {
                    TreeKind::Olive
                } else {
                    TreeKind::Cypress
                }
            } else if rng.chance(0.42) {
                TreeKind::Cypress
            } else if rng.chance(0.65) {
                TreeKind::Olive
            } else {
                TreeKind::Pine
            };

            let scale = match kind {
                TreeKind::Cypress => rng.range_f32(0.85, 1.55),
                TreeKind::Olive => rng.range_f32(0.80, 1.35),
                TreeKind::Pine => rng.range_f32(0.90, 1.65),
            };
            let rot_y = rng.range_f32(0.0, std::f32::consts::TAU);
            let t_seed = rng.next_f32();
            try_push_tree(
                &mut trees,
                &footprints,
                &building_index,
                x,
                z,
                kind,
                scale,
                rot_y,
                t_seed,
                0.68,
            );
        }

        // -------------------------------------------------------------------
        // 5. Harbor & Lagoon Boats (25–40 docked & sailing vessels)
        // -------------------------------------------------------------------
        let mut boats = Vec::with_capacity(36);

        // 5a. 16 docked fishing boats & yachts along the Harbor Basin quay.
        for i in 0..16 {
            let t = i as f32 / 15.0;
            let bx = -335.0 + t * 670.0 + rng.range_f32(-8.0, 8.0);
            let bz = rng.range_f32(396.0, 428.0);
            if terrain.height_at(bx, bz) < -1.2 {
                boats.push(BoatPlacement {
                    x: bx,
                    z: bz,
                    rot_y: rng.range_f32(-0.22, 0.22), // moored perpendicular to quay
                    scale: rng.range_f32(0.85, 1.35),
                    seed: rng.next_f32(),
                });
            }
        }

        // 5b. 18 sailing vessels across the Turquoise Lagoon, outer bay & Tholos Island.
        let mut sailing_added = 0usize;
        for _ in 0..160 {
            if sailing_added >= 18 {
                break;
            }
            let bx = rng.range_f32(-720.0, 680.0);
            let bz = rng.range_f32(475.0, 1180.0);
            if terrain.height_at(bx, bz) > -2.2 {
                continue;
            }
            let too_close = boats.iter().any(|b| {
                let dx = b.x - bx;
                let dz = b.z - bz;
                dx * dx + dz * dz < 32.0 * 32.0
            });
            if too_close {
                continue;
            }
            boats.push(BoatPlacement {
                x: bx,
                z: bz,
                rot_y: rng.range_f32(0.0, std::f32::consts::TAU),
                scale: rng.range_f32(0.95, 1.55),
                seed: rng.next_f32(),
            });
            sailing_added += 1;
        }

        // -------------------------------------------------------------------
        // 6. Vehicle Spawns: 5 Parked Player Cars + 20 AI Traffic Cars
        // -------------------------------------------------------------------
        let palette: &[[f32; 3]] = &[
            [0.14, 0.42, 0.78], // Aegean Cobalt
            [0.86, 0.84, 0.78], // Cycladic Cream
            [0.76, 0.24, 0.18], // Terracotta Rosso
            [0.82, 0.68, 0.34], // Champagne Gold
            [0.24, 0.44, 0.28], // Attica Olive
            [0.18, 0.20, 0.24], // Obsidian Slate
            [0.88, 0.89, 0.91], // Marble White
            [0.16, 0.56, 0.58], // Lagoon Teal
        ];

        let mut vehicle_spawns = Vec::with_capacity(25);

        // 6a. 5 parked player-accessible vehicles:
        //     vehicle_spawns[0] spawns directly on the Coastal Highway at phase = 0.02.
        let parked_specs: &[(f32, f32, VehicleKind, usize)] = &[
            // Player starting car directly on the Coastal Ring Highway
            (0.020, 0.0, VehicleKind::Coupe, 0),
            // East Quay / Coastal Overlook pullout
            (0.145, 5.2, VehicleKind::ClassicCar, 1),
            // North-East Olive Foothills pullout
            (0.420, 5.2, VehicleKind::Sedan, 2),
            // West Old Town Edge pullout (near Plaka / Kerameikos)
            (0.740, 5.2, VehicleKind::Coupe, 3),
            // South-West Harbor / Lagoon Overlook pullout
            (0.940, 5.2, VehicleKind::Sedan, 4),
        ];

        for &(phase, lateral_offset, kind, color_idx) in parked_specs {
            let (base_pos, yaw) = terrain.coastal_highway_point(phase);
            // Right-hand shoulder perpendicular to heading (sin(yaw), cos(yaw)).
            let rx = yaw.cos();
            let rz = -yaw.sin();
            let px = base_pos[0] + rx * lateral_offset;
            let pz = base_pos[2] + rz * lateral_offset;
            let py = terrain.height_at(px, pz);
            vehicle_spawns.push(VehicleSpawn {
                pos: [px, py, pz],
                yaw,
                kind,
                color: palette[color_idx % palette.len()],
                is_traffic: false,
                route_phase: phase,
            });
        }

        // 6b. 20 AI ambient traffic cars cruising the ~5.5 km coastal ring highway.
        let traffic_count = 20usize;
        for i in 0..traffic_count {
            let phase = (i as f32 + 0.35) / traffic_count as f32;
            let (base_pos, yaw) = terrain.coastal_highway_point(phase);
            let rx = yaw.cos();
            let rz = -yaw.sin();
            let lane_offset = 2.75_f32;
            let px = base_pos[0] + rx * lane_offset;
            let pz = base_pos[2] + rz * lane_offset;
            let py = terrain.height_at(px, pz);
            let kind = match i % 3 {
                0 => VehicleKind::Sedan,
                1 => VehicleKind::Coupe,
                _ => VehicleKind::ClassicCar,
            };
            vehicle_spawns.push(VehicleSpawn {
                pos: [px, py, pz],
                yaw,
                kind,
                color: palette[(i + 2) % palette.len()],
                is_traffic: true,
                route_phase: phase,
            });
        }

        // -------------------------------------------------------------------
        // 7. Compact `.fpck-v2` Deterministic World Seed + District Table
        // -------------------------------------------------------------------
        let fpck_v2_seed_bytes = encode_fpck_v2_seed(
            seed,
            terrain,
            &lots,
            &streets,
            &fountains,
            &trees,
            &boats,
            &vehicle_spawns,
        );

        Self {
            footprints,
            streets,
            lots,
            fountains,
            trees,
            boats,
            vehicle_spawns,
            fpck_v2_seed_bytes,
            building_index,
        }
    }

    /// Fast O(1) spatial collision query against building footprints, ignoring streets and plazas.
    #[inline]
    pub fn is_blocked_for_actor(&self, x: f32, z: f32, radius: f32) -> bool {
        self.building_index.overlaps_circle(x, z, radius)
    }

    /// Returns biome label helper for a fountain or district inspection.
    #[inline]
    pub fn biome_at(terrain: &AegeanTerrain, x: f32, z: f32) -> Biome {
        terrain.biome_at(x, z)
    }
}

// ---------------------------------------------------------------------------
// Compact `.fpck-v2` Binary World Seed Encoder (< 65,536 bytes, ~2.2 KiB)
// ---------------------------------------------------------------------------

fn encode_fpck_v2_seed(
    seed: u64,
    terrain: &AegeanTerrain,
    lots: &[BuildingLot],
    streets: &[StreetPolyline],
    fountains: &[FountainPlaza],
    trees: &[TreeInstance],
    boats: &[BoatPlacement],
    vehicles: &[VehicleSpawn],
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(2560);

    // Header (48 bytes)
    buf.extend_from_slice(b"FPCK2\0\0\0");
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&seed.to_le_bytes());
    buf.extend_from_slice(&WORLD_SIZE_M.to_le_bytes());
    buf.extend_from_slice(&(lots.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(streets.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(fountains.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(trees.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(boats.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(vehicles.len() as u32).to_le_bytes());

    // District summary table (4 districts × 28 bytes = 112 bytes)
    buf.push(4u8);
    for d in 0u8..4u8 {
        let mut count = 0u32;
        let mut sum_x = 0.0_f64;
        let mut sum_z = 0.0_f64;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut sum_floors = 0u32;
        for lot in lots {
            if lot.district == d {
                count += 1;
                sum_x += lot.x as f64;
                sum_z += lot.z as f64;
                min_y = min_y.min(lot.y_base);
                max_y = max_y.max(lot.y_base);
                sum_floors += lot.floors as u32;
            }
        }
        let (cx, cz, avg_f) = if count > 0 {
            (
                (sum_x / count as f64) as f32,
                (sum_z / count as f64) as f32,
                sum_floors as f32 / count as f32,
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        if !min_y.is_finite() {
            min_y = 0.0;
            max_y = 0.0;
        }
        buf.push(d);
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&cx.to_le_bytes());
        buf.extend_from_slice(&cz.to_le_bytes());
        buf.extend_from_slice(&min_y.to_le_bytes());
        buf.extend_from_slice(&max_y.to_le_bytes());
        buf.extend_from_slice(&avg_f.to_le_bytes());
    }

    // Fountain plaza table
    buf.extend_from_slice(&(fountains.len() as u16).to_le_bytes());
    for f in fountains {
        buf.extend_from_slice(&f.x.to_le_bytes());
        buf.extend_from_slice(&f.y.to_le_bytes());
        buf.extend_from_slice(&f.z.to_le_bytes());
        buf.extend_from_slice(&f.radius.to_le_bytes());
        buf.push(f.tiers);
        buf.extend_from_slice(&f.seed.to_le_bytes());
        let name_bytes = f.name.as_bytes();
        let nlen = name_bytes.len().min(63);
        buf.push(nlen as u8);
        buf.extend_from_slice(&name_bytes[..nlen]);
    }

    // 32 sampled coastal highway checkpoints (384 bytes)
    let hw_samples: u16 = 32;
    buf.extend_from_slice(&hw_samples.to_le_bytes());
    for i in 0..hw_samples {
        let t = i as f32 / hw_samples as f32;
        let (p, _) = terrain.coastal_highway_point(t);
        buf.extend_from_slice(&p[0].to_le_bytes());
        buf.extend_from_slice(&p[1].to_le_bytes());
        buf.extend_from_slice(&p[2].to_le_bytes());
    }

    // 24 × 24 chunk density table (576 × 2 bytes = 1,152 bytes)
    const GRID: usize = 24;
    let mut cell_density = [0u16; GRID * GRID];
    let to_cell = |v: f32| -> usize {
        (((v + WORLD_HALF_M) / WORLD_SIZE_M) * GRID as f32)
            .floor()
            .clamp(0.0, (GRID - 1) as f32) as usize
    };
    for lot in lots {
        let idx = to_cell(lot.z) * GRID + to_cell(lot.x);
        cell_density[idx] = cell_density[idx].saturating_add(4);
    }
    for tree in trees {
        let idx = to_cell(tree.z) * GRID + to_cell(tree.x);
        cell_density[idx] = cell_density[idx].saturating_add(1);
    }
    for &d in &cell_density {
        buf.extend_from_slice(&d.to_le_bytes());
    }

    // Trailing FNV-1a 64-bit integrity checksum
    let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &buf {
        fnv ^= b as u64;
        fnv = fnv.wrapping_mul(0x0100_0000_01b3);
    }
    buf.extend_from_slice(&fnv.to_le_bytes());

    debug_assert!(buf.len() < 65_536);
    buf
}
