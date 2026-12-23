// SPDX-License-Identifier: MPL-2.0
//! Deterministic 6 km × 6 km Aegean terrain, noise primitives, coastline/lagoon SDF,
//! Acropolis massif, Mount Parnassus range, and graded ~5.5 km coastal ring highway.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use crate::types::{Biome, WORLD_HALF_M, WORLD_SIZE_M};

// ---------------------------------------------------------------------------
// Deterministic Pure-Std Noise Primitives
// ---------------------------------------------------------------------------

#[inline]
fn mix_u32(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^= v >> 16;
    v
}

/// Deterministic 2D integer hash returning a uniform float in `[0.0, 1.0)`.
#[inline]
pub fn hash2(ix: i32, iz: i32, seed: u32) -> f32 {
    let h = (ix as u32)
        .wrapping_mul(0x9e37_79b1)
        .wrapping_add((iz as u32).wrapping_mul(0x85eb_ca77))
        .wrapping_add(seed.wrapping_mul(0xc2b2_ae3d));
    let m = mix_u32(h);
    (m & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
}

/// Deterministic 3D integer hash returning a uniform float in `[0.0, 1.0)`.
#[inline]
pub fn hash3(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    let h = (ix as u32)
        .wrapping_mul(0x9e37_79b1)
        .wrapping_add((iy as u32).wrapping_mul(0x85eb_ca77))
        .wrapping_add((iz as u32).wrapping_mul(0xc2b2_ae3d))
        .wrapping_add(seed.wrapping_mul(0x27d4_eb2f));
    let m = mix_u32(h);
    (m & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn quintic(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth quintic-interpolated 2D value noise in `[-1.0, 1.0]`.
#[inline]
pub fn noise2(x: f32, z: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f32;
    let fz = z - iz as f32;

    let ux = quintic(fx);
    let uz = quintic(fz);

    let a = hash2(ix, iz, seed);
    let b = hash2(ix + 1, iz, seed);
    let c = hash2(ix, iz + 1, seed);
    let d = hash2(ix + 1, iz + 1, seed);

    let ab = lerp(a, b, ux);
    let cd = lerp(c, d, ux);
    lerp(ab, cd, uz) * 2.0 - 1.0
}

/// Smooth quintic-interpolated 3D value noise in `[-1.0, 1.0]`.
#[inline]
pub fn noise3(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let iz = z.floor() as i32;
    let ux = quintic(x - ix as f32);
    let uy = quintic(y - iy as f32);
    let uz = quintic(z - iz as f32);

    let c000 = hash3(ix, iy, iz, seed);
    let c100 = hash3(ix + 1, iy, iz, seed);
    let c010 = hash3(ix, iy + 1, iz, seed);
    let c110 = hash3(ix + 1, iy + 1, iz, seed);
    let c001 = hash3(ix, iy, iz + 1, seed);
    let c101 = hash3(ix + 1, iy, iz + 1, seed);
    let c011 = hash3(ix, iy + 1, iz + 1, seed);
    let c111 = hash3(ix + 1, iy + 1, iz + 1, seed);

    let x00 = lerp(c000, c100, ux);
    let x10 = lerp(c010, c110, ux);
    let x01 = lerp(c001, c101, ux);
    let x11 = lerp(c011, c111, ux);

    let y0 = lerp(x00, x10, uy);
    let y1 = lerp(x01, x11, uy);
    lerp(y0, y1, uz) * 2.0 - 1.0
}

/// Domain-rotated 2D fractal Brownian motion in `[-1.0, 1.0]`.
pub fn fbm2(x: f32, z: f32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut norm = 0.0_f32;
    let mut px = x;
    let mut pz = z;

    for i in 0..octaves.max(1) {
        sum += amp * noise2(px, pz, seed.wrapping_add(i.wrapping_mul(1013)));
        norm += amp;
        // 37-degree rotation + lacunarity 2.03 breaks axis alignment.
        let nx = (0.7986355 * px - 0.6018150 * pz) * 2.03;
        let nz = (0.6018150 * px + 0.7986355 * pz) * 2.03;
        px = nx;
        pz = nz;
        amp *= 0.5;
    }

    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Ridged multifractal 2D noise in `[0.0, 1.0]` for mountain ridges and limestone crags.
pub fn ridged2(x: f32, z: f32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut weight = 1.0_f32;
    let mut norm = 0.0_f32;
    let mut px = x;
    let mut pz = z;

    for i in 0..octaves.max(1) {
        let n = 1.0 - noise2(px, pz, seed.wrapping_add(i.wrapping_mul(1619))).abs();
        let signal = n * n * weight;
        weight = (signal * 1.8).clamp(0.15, 1.0);
        sum += signal * amp;
        norm += amp;

        let nx = (0.8 * px - 0.6 * pz) * 2.07;
        let nz = (0.6 * px + 0.8 * pz) * 2.07;
        px = nx;
        pz = nz;
        amp *= 0.5;
    }

    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// Road Polyline Acceleration Structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct HighwaySample {
    x: f32,
    y: f32,
    z: f32,
    tx: f32,
    tz: f32,
    s: f32, // cumulative arc length from sample 0
}

#[derive(Debug, Clone, Copy)]
struct SegmentBlock {
    start_idx: usize,
    end_idx: usize,
    min_x: f32,
    max_x: f32,
    min_z: f32,
    max_z: f32,
}

#[derive(Debug, Clone)]
struct RoadCurve {
    points: Vec<[f32; 3]>,
    half_width: f32,
    grade_outer: f32,
    closed: bool,
    blocks: Vec<SegmentBlock>,
    min_x: f32,
    max_x: f32,
    min_z: f32,
    max_z: f32,
}

impl RoadCurve {
    fn from_points(points: Vec<[f32; 3]>, half_width: f32, grade_outer: f32, closed: bool) -> Self {
        let seg_count = if closed {
            points.len()
        } else {
            points.len().saturating_sub(1)
        };
        let block_size = 12usize;
        let mut blocks = Vec::new();
        let mut g_min_x = f32::INFINITY;
        let mut g_max_x = f32::NEG_INFINITY;
        let mut g_min_z = f32::INFINITY;
        let mut g_max_z = f32::NEG_INFINITY;

        let mut start = 0;
        while start < seg_count {
            let end = (start + block_size).min(seg_count);
            let mut b_min_x = f32::INFINITY;
            let mut b_max_x = f32::NEG_INFINITY;
            let mut b_min_z = f32::INFINITY;
            let mut b_max_z = f32::NEG_INFINITY;

            for i in start..end {
                let a = points[i];
                let b = points[(i + 1) % points.len()];
                b_min_x = b_min_x.min(a[0]).min(b[0]);
                b_max_x = b_max_x.max(a[0]).max(b[0]);
                b_min_z = b_min_z.min(a[2]).min(b[2]);
                b_max_z = b_max_z.max(a[2]).max(b[2]);
            }

            g_min_x = g_min_x.min(b_min_x);
            g_max_x = g_max_x.max(b_max_x);
            g_min_z = g_min_z.min(b_min_z);
            g_max_z = g_max_z.max(b_max_z);

            blocks.push(SegmentBlock {
                start_idx: start,
                end_idx: end,
                min_x: b_min_x,
                max_x: b_max_x,
                min_z: b_min_z,
                max_z: b_max_z,
            });
            start = end;
        }

        Self {
            points,
            half_width,
            grade_outer,
            closed,
            blocks,
            min_x: g_min_x,
            max_x: g_max_x,
            min_z: g_min_z,
            max_z: g_max_z,
        }
    }

    /// Returns `(closest_dist, interpolated_y)` if within `max_search_dist`, else `None`.
    #[inline]
    fn nearest_within(&self, x: f32, z: f32, max_search_dist: f32) -> Option<(f32, f32)> {
        if x < self.min_x - max_search_dist
            || x > self.max_x + max_search_dist
            || z < self.min_z - max_search_dist
            || z > self.max_z + max_search_dist
        {
            return None;
        }

        let mut best_d2 = max_search_dist * max_search_dist;
        let mut best_y = 0.0_f32;
        let mut found = false;
        let n = self.points.len();

        for blk in &self.blocks {
            if x < blk.min_x - max_search_dist
                || x > blk.max_x + max_search_dist
                || z < blk.min_z - max_search_dist
                || z > blk.max_z + max_search_dist
            {
                continue;
            }
            for i in blk.start_idx..blk.end_idx {
                let a = self.points[i];
                let b = self.points[(i + 1) % n];
                let abx = b[0] - a[0];
                let abz = b[2] - a[2];
                let len2 = abx * abx + abz * abz;
                let t = if len2 > 1e-6 {
                    (((x - a[0]) * abx + (z - a[2]) * abz) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let px = a[0] + abx * t;
                let pz = a[2] + abz * t;
                let dx = x - px;
                let dz = z - pz;
                let d2 = dx * dx + dz * dz;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_y = a[1] + (b[1] - a[1]) * t;
                    found = true;
                }
            }
        }

        if found {
            Some((best_d2.sqrt(), best_y))
        } else {
            None
        }
    }

    /// Exact unsigned distance to the curve centerline (fast AABB-pruned search).
    fn centerline_dist(&self, x: f32, z: f32) -> f32 {
        let mut best_d2 = f32::INFINITY;
        let n = self.points.len();

        for blk in &self.blocks {
            let bx = x.clamp(blk.min_x, blk.max_x) - x;
            let bz = z.clamp(blk.min_z, blk.max_z) - z;
            if bx * bx + bz * bz >= best_d2 {
                continue;
            }
            for i in blk.start_idx..blk.end_idx {
                let a = self.points[i];
                let b = self.points[(i + 1) % n];
                let abx = b[0] - a[0];
                let abz = b[2] - a[2];
                let len2 = abx * abx + abz * abz;
                let t = if len2 > 1e-6 {
                    (((x - a[0]) * abx + (z - a[2]) * abz) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let dx = x - (a[0] + abx * t);
                let dz = z - (a[2] + abz * t);
                let d2 = dx * dx + dz * dz;
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
        }

        best_d2.sqrt()
    }
}

fn eval_catmull_rom_closed(ctrl: &[[f32; 2]], samples_per_span: usize) -> Vec<[f32; 2]> {
    let n = ctrl.len();
    let mut out = Vec::with_capacity(n * samples_per_span);
    for i in 0..n {
        let p0 = ctrl[(i + n - 1) % n];
        let p1 = ctrl[i];
        let p2 = ctrl[(i + 1) % n];
        let p3 = ctrl[(i + 2) % n];

        for s in 0..samples_per_span {
            let t = s as f32 / samples_per_span as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let x = 0.5
                * ((2.0 * p1[0])
                    + (-p0[0] + p2[0]) * t
                    + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                    + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3);
            let z = 0.5
                * ((2.0 * p1[1])
                    + (-p0[1] + p2[1]) * t
                    + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                    + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3);
            out.push([x, z]);
        }
    }
    out
}

fn eval_catmull_rom_open(ctrl: &[[f32; 2]], samples_per_span: usize) -> Vec<[f32; 2]> {
    let n = ctrl.len();
    if n < 2 {
        return ctrl.to_vec();
    }
    let mut out = Vec::with_capacity((n - 1) * samples_per_span + 1);
    for i in 0..(n - 1) {
        let p0 = ctrl[i.saturating_sub(1)];
        let p1 = ctrl[i];
        let p2 = ctrl[i + 1];
        let p3 = ctrl[(i + 2).min(n - 1)];

        for s in 0..samples_per_span {
            let t = s as f32 / samples_per_span as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let x = 0.5
                * ((2.0 * p1[0])
                    + (-p0[0] + p2[0]) * t
                    + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                    + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3);
            let z = 0.5
                * ((2.0 * p1[1])
                    + (-p0[1] + p2[1]) * t
                    + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                    + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3);
            out.push([x, z]);
        }
    }
    out.push(ctrl[n - 1]);
    out
}

// ---------------------------------------------------------------------------
// AegeanTerrain
// ---------------------------------------------------------------------------

/// 6 km × 6 km Athenaion Aegean terrain model with graded coastal ring highway,
/// countryside spur roads, Acropolis limestone plateau, harbor, lagoon, Tholos
/// Island, and Mount Parnassus snowy mountain range.
#[derive(Debug, Clone)]
pub struct AegeanTerrain {
    seed_u64: u64,
    seed: u32,
    highway_samples: Vec<HighwaySample>,
    highway_total_len: f32,
    highway_curve: RoadCurve,
    country_roads: Vec<RoadCurve>,
}

impl Default for AegeanTerrain {
    fn default() -> Self {
        Self::new(0xA74E_A100_2026)
    }
}

impl AegeanTerrain {
    /// Center of the Acropolis plateau (`y = 78.0 m`).
    pub const ACROPOLIS_CENTER: [f32; 3] = [330.0, 78.0, -140.0];
    /// Center of Tholos Island (`y_peak = 14.0 m`).
    pub const THOLOS_ISLAND_CENTER: [f32; 2] = [-320.0, 920.0];
    /// Nominal harbor promenade elevation.
    pub const HARBOR_PROMENADE_Y: f32 = 3.5;

    pub fn new(seed: u64) -> Self {
        let seed_u32 = (seed as u32) ^ ((seed >> 32) as u32).wrapping_mul(0x9e37_79b9);

        // 1. Build closed ~5.5 km coastal + inland ring highway control polygon.
        // Passes Harbor Promenade (south), East Coastal Overlook & bridge, north around
        // Acropolis massif, Olive Hills northern arc, West Old Town edge, SW cliff overlook.
        let hw_ctrl: &[[f32; 2]] = &[
            [-320.0, 355.0],  // West Harbor Promenade
            [0.0, 352.0],     // Central Harbor Promenade
            [330.0, 358.0],   // East Harbor Quay
            [620.0, 340.0],   // East Coastal Bridge & Headland
            [860.0, 140.0],   // East Aegean Overlook
            [920.0, -160.0],  // East of Acropolis Valley
            [780.0, -490.0],  // NE Olive Foothills
            [490.0, -760.0],  // North-East Sanctuary Curve
            [110.0, -860.0],  // Northern Olive Ridge
            [-300.0, -830.0], // North-West Olive Valley
            [-680.0, -680.0], // NW Old Town Edge
            [-910.0, -370.0], // West Countryside Terrace
            [-950.0, -10.0],  // West Hills Overlook
            [-850.0, 290.0],  // SW Coastal Cliff Overlook
            [-600.0, 378.0],  // SW Cove Causeway / Bridge
        ];

        let raw_hw = eval_catmull_rom_closed(hw_ctrl, 16); // 240 segments (~23 m each)
        let n_hw = raw_hw.len();

        // Sample base ungraded height along highway and apply cyclic smoothing so
        // vehicles drive smoothly with gentle grades and bridge clearance over water.
        let mut hw_y: Vec<f32> = raw_hw
            .iter()
            .map(|p| {
                let base_h = Self::base_height_raw(p[0], p[1], seed_u32);
                // Keep coastal bridge/promenade comfortably above sea level.
                base_h.max(4.2)
            })
            .collect();

        // 14 passes of cyclic Gaussian-like smoothing eliminate any sharp grade breaks.
        let mut scratch = vec![0.0_f32; n_hw];
        for _ in 0..14 {
            for i in 0..n_hw {
                let prev = hw_y[(i + n_hw - 1) % n_hw];
                let curr = hw_y[i];
                let next = hw_y[(i + 1) % n_hw];
                scratch[i] = (0.25 * prev + 0.5 * curr + 0.25 * next).max(3.8);
            }
            hw_y.copy_from_slice(&scratch);
        }

        // Compute arc length and unit tangents.
        let mut highway_samples = Vec::with_capacity(n_hw);
        let mut hw_pts_3d = Vec::with_capacity(n_hw);
        let mut cum_s = 0.0_f32;
        for i in 0..n_hw {
            let p = raw_hw[i];
            let prev = raw_hw[(i + n_hw - 1) % n_hw];
            let next = raw_hw[(i + 1) % n_hw];
            let dx = next[0] - prev[0];
            let dz = next[1] - prev[1];
            let len = (dx * dx + dz * dz).sqrt().max(1e-5);
            let tx = dx / len;
            let tz = dz / len;
            highway_samples.push(HighwaySample {
                x: p[0],
                y: hw_y[i],
                z: p[1],
                tx,
                tz,
                s: cum_s,
            });
            hw_pts_3d.push([p[0], hw_y[i], p[1]]);
            let seg_next = raw_hw[(i + 1) % n_hw];
            let sdx = seg_next[0] - p[0];
            let sdz = seg_next[1] - p[1];
            cum_s += (sdx * sdx + sdz * sdz).sqrt();
        }

        let highway_curve = RoadCurve::from_points(hw_pts_3d, 6.5, 24.0, true);

        // 2. Build 2 scenic countryside spur roads branching from the ring highway
        // into the Attica Olive Countryside & Parnassus foothills.
        let spur_specs: &[&[[f32; 2]]] = &[
            // North-West Parnassus Pass Road
            &[
                [-300.0, -830.0],
                [-460.0, -1040.0],
                [-720.0, -1240.0],
                [-1080.0, -1380.0],
                [-1480.0, -1420.0],
                [-1880.0, -1280.0],
            ],
            // North-East Olive Valley Road
            &[
                [780.0, -490.0],
                [1080.0, -640.0],
                [1420.0, -780.0],
                [1780.0, -640.0],
                [2060.0, -340.0],
                [2180.0, 40.0],
            ],
            // West Coastal Vineyard Road
            &[
                [-950.0, -10.0],
                [-1280.0, -40.0],
                [-1640.0, 60.0],
                [-1980.0, 180.0],
                [-2260.0, 260.0],
            ],
        ];

        let mut country_roads = Vec::with_capacity(spur_specs.len());
        for ctrl in spur_specs {
            let raw = eval_catmull_rom_open(ctrl, 12);
            let mut ys: Vec<f32> = raw
                .iter()
                .map(|p| Self::base_height_raw(p[0], p[1], seed_u32).max(4.5))
                .collect();
            let m = ys.len();
            let mut tmp = vec![0.0_f32; m];
            for _ in 0..8 {
                tmp[0] = ys[0];
                tmp[m - 1] = ys[m - 1];
                for i in 1..(m - 1) {
                    tmp[i] = (0.25 * ys[i - 1] + 0.5 * ys[i] + 0.25 * ys[i + 1]).max(4.5);
                }
                ys.copy_from_slice(&tmp);
            }
            let pts3: Vec<[f32; 3]> = raw
                .iter()
                .zip(ys.iter())
                .map(|(p, &y)| [p[0], y, p[1]])
                .collect();
            country_roads.push(RoadCurve::from_points(pts3, 4.0, 14.0, false));
        }

        Self {
            seed_u64: seed,
            seed: seed_u32,
            highway_samples,
            highway_total_len: cum_s,
            highway_curve,
            country_roads,
        }
    }

    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed_u64
    }

    /// Total arc length of the closed coastal + inland ring highway in meters (~5.5 km).
    #[inline]
    pub fn highway_length_m(&self) -> f32 {
        self.highway_total_len
    }

    /// Returns the closed coastal ring highway polyline points `[x, y, z]`.
    pub fn highway_polyline(&self) -> Vec<[f32; 3]> {
        self.highway_curve.points.clone()
    }

    /// Returns the countryside spur road polylines.
    pub fn country_road_polylines(&self) -> Vec<Vec<[f32; 3]>> {
        self.country_roads
            .iter()
            .map(|r| r.points.clone())
            .collect()
    }

    /// Coastline Z coordinate as a function of X. South of this (`z > z_coast`) is the Aegean Sea.
    #[inline]
    fn coastline_z(x: f32, seed: u32) -> f32 {
        // Gentle meandering shoreline near z ≈ 420, bending inland at the harbor (-400..400)
        // and jutting out slightly on east/west Mediterranean headlands.
        let macro_wave = fbm2(x * 0.00075, 1.37, 3, seed ^ 0x1122) * 95.0;
        let harbor_indent = -52.0 * (-((x / 360.0).powi(2))).exp();
        let lagoon_cove = -28.0 * (-((x / 120.0).powi(2))).exp();
        let east_headland = 85.0 * (-(((x - 860.0) / 380.0).powi(2))).exp();
        let west_headland = 70.0 * (-(((x + 880.0) / 420.0).powi(2))).exp();
        420.0 + macro_wave + harbor_indent + lagoon_cove + east_headland + west_headland
    }

    /// Ungraded base terrain elevation before highway/road smoothing.
    fn base_height_raw(x: f32, z: f32, seed: u32) -> f32 {
        // Clamp softly near 6 km world bounds so distant edges stay well-behaved.
        let wx = x.clamp(-WORLD_HALF_M, WORLD_HALF_M);
        let wz = z.clamp(-WORLD_HALF_M, WORLD_HALF_M);

        let coast_z = Self::coastline_z(wx, seed);
        // Positive inland, negative offshore.
        let inland_dist = coast_z - wz;

        // 1. Base continental shelf & Aegean seabed.
        let seabed_noise = fbm2(wx * 0.0018, wz * 0.0018, 3, seed ^ 0x4401) * 4.5;
        let mut h = if inland_dist < 0.0 {
            // Smooth slope down to deep Aegean water (-32 m offshore).
            let off = -inland_dist;
            let depth =
                -34.0 * (1.0 - (-off / 380.0).exp()) + seabed_noise * smoothstep(20.0, 200.0, off);
            depth
        } else {
            // Land rises smoothly from coastline.
            let rise = smoothstep(0.0, 260.0, inland_dist);
            let rolling = fbm2(wx * 0.0009, wz * 0.0009, 4, seed ^ 0x2201);
            let detail = fbm2(wx * 0.0032, wz * 0.0032, 3, seed ^ 0x3307) * 5.5;
            let base_land = 4.0 + rise * (34.0 + rolling * 26.0) + detail * rise;
            // Subtle Mediterranean hillside terracing in the olive countryside.
            let dist_origin = (wx * wx + wz * wz).sqrt();
            let terrace_mask =
                smoothstep(760.0, 1050.0, dist_origin) * smoothstep(-1400.0, -900.0, wz);
            let terraced = base_land + (base_land * 0.45).sin() * 1.15 * terrace_mask;
            terraced
        };

        // 2. Turquoise Lagoon Cove around (0, 520): shallow sandy turquoise shoals.
        {
            let lx = (wx - 0.0) / 170.0;
            let lz = (wz - 520.0) / 145.0;
            let lr2 = lx * lx + lz * lz;
            if lr2 < 2.25 {
                let w = smoothstep(1.5, 0.0, lr2.sqrt());
                let lagoon_bed = -1.6 + fbm2(wx * 0.012, wz * 0.012, 2, seed ^ 0x5112) * 0.7;
                // Only lift seabed in water; don't sink dry land inland.
                if h < 0.5 {
                    h = lerp(h, lagoon_bed, w * 0.88);
                }
            }
        }

        // 3. Harbor Basin (-400..400, 360..620): navigable -6.5 m basin + level quay apron.
        {
            let hx = smoothstep(460.0, 340.0, wx.abs());
            if hx > 0.0 {
                // Harbor promenade flat shelf (y = 3.5 m) around z = 315..365.
                let prom_z = smoothstep(265.0, 325.0, wz) * smoothstep(392.0, 362.0, wz);
                let prom_w = hx * prom_z;
                if prom_w > 0.0 {
                    h = lerp(h, Self::HARBOR_PROMENADE_Y, prom_w * 0.92);
                }
                // Dredged harbor water basin (z = 385..610).
                let basin_z = smoothstep(368.0, 395.0, wz) * smoothstep(660.0, 570.0, wz);
                let basin_w = hx * basin_z;
                if basin_w > 0.0 && h < 1.0 {
                    // Keep lagoon cove shallow near (0, 520), dredge rest of harbor to -6.5 m.
                    let lagoon_protect =
                        (-((wx / 135.0).powi(2) + ((wz - 520.0) / 115.0).powi(2))).exp();
                    let target_basin = lerp(-6.8, -1.6, lagoon_protect);
                    h = lerp(h, target_basin, basin_w * 0.82);
                }
            }
        }

        // 4. Tholos Island at (-320, 920) rising to y = 14.0 m.
        {
            let dx = wx - Self::THOLOS_ISLAND_CENTER[0];
            let dz = wz - Self::THOLOS_ISLAND_CENTER[1];
            let r = (dx * dx + dz * dz).sqrt();
            if r < 175.0 {
                let angle_var = noise2(dx * 0.02, dz * 0.02, seed ^ 0x7711) * 18.0;
                let eff_r = (r + angle_var).max(0.0);
                let profile = smoothstep(132.0, 26.0, eff_r);
                let island_h = -6.0 + profile * 20.0; // peaks cleanly at ~14.0 m
                if island_h > h {
                    h = lerp(h, island_h, smoothstep(155.0, 95.0, r));
                }
            }
        }

        // 5. Athenaion Old Town gentle rolling hills (x: -750..220, z: -480..340, y = 6..42 m).
        {
            let ox = smoothstep(-850.0, -700.0, wx) * smoothstep(270.0, 170.0, wx);
            let oz = smoothstep(-560.0, -430.0, wz) * smoothstep(375.0, 290.0, wz);
            let ow = ox * oz;
            if ow > 0.0 {
                // Gently rises from harbor (z=330, y≈6 m) toward northern Old Town hills (z=-420, y≈38 m).
                let north_grad = smoothstep(340.0, -450.0, wz);
                let hill_wave = fbm2(wx * 0.0024, wz * 0.0024, 3, seed ^ 0x6213);
                let old_town_h = 6.5 + north_grad * 27.0 + hill_wave * 8.5;
                h = lerp(h, old_town_h.clamp(4.5, 42.0), ow * 0.88);
            }
        }

        // 6. Acropolis Limestone Massif (x: 180..480, z: -320..40) -> flat plateau at y = 78.0 m
        //    plus ceremonial western ramp approach from x = 85..220, z ≈ -140.
        {
            let acx = Self::ACROPOLIS_CENTER[0];
            let acz = Self::ACROPOLIS_CENTER[2];
            let dx = (wx - acx) / 145.0;
            let dz = (wz - acz) / 172.0;
            let crag = noise2(wx * 0.014, wz * 0.014, seed ^ 0x8921) * 0.11;
            let ellip_r = (dx * dx + dz * dz).sqrt() + crag;

            if ellip_r < 1.38 {
                // Steep limestone cliff from r = 1.15 to r = 0.72, flat plateau inside r <= 0.72.
                let cliff = smoothstep(1.16, 0.72, ellip_r);
                // Add subtle craggy limestone rock ribs only on the steep flanks, never on top plateau.
                let flank_mask = cliff * (1.0 - cliff) * 4.0;
                let rock_rib =
                    (ridged2(wx * 0.025, wz * 0.025, 2, seed ^ 0x9931) - 0.5) * 7.5 * flank_mask;
                let target_h = Self::ACROPOLIS_CENTER[1] + rock_rib;
                h = lerp(h, target_h, cliff);
            }

            // Grand ceremonial approach ramp from the west (x: 88..235, z: -140 ± 26).
            if wx >= 75.0 && wx <= 245.0 && (wz - acz).abs() < 42.0 {
                let z_band = smoothstep(38.0, 14.0, (wz - acz).abs());
                let x_t = smoothstep(88.0, 226.0, wx);
                let x_mask = smoothstep(75.0, 102.0, wx) * smoothstep(245.0, 212.0, wx);
                let ramp_w = z_band * x_mask;
                if ramp_w > 0.0 {
                    // Smooth ceremonial climb from ~28 m in Old Town up to 78.0 m plateau.
                    let ramp_h = lerp(28.0, Self::ACROPOLIS_CENTER[1], x_t);
                    h = lerp(h, ramp_h, ramp_w * 0.92);
                }
            }
        }

        // 7. Greek Olive Countryside rolling hills (r > 850 inland, z < 350, y = 18..95 m).
        {
            let r_inland = (wx * wx + wz * wz).sqrt();
            let country_w = smoothstep(780.0, 1180.0, r_inland)
                * smoothstep(420.0, 120.0, wz)
                * smoothstep(-1650.0, -1100.0, wz);
            if country_w > 0.0 {
                let macro_hills = fbm2(wx * 0.00075, wz * 0.00075, 4, seed ^ 0xA104);
                let valley_ridge = ridged2(wx * 0.0012, wz * 0.0012, 3, seed ^ 0xB208);
                let target = 44.0 + macro_hills * 34.0 + (valley_ridge - 0.35) * 26.0;
                h = lerp(h, target.clamp(18.0, 95.0), country_w * 0.78);
            }
        }

        // 8. Far North Snowy Mountain Range (Mount Parnassus style, z < -1350, y = 340..520 m).
        {
            let mtn_ramp = smoothstep(-1120.0, -1520.0, wz);
            if mtn_ramp > 0.0 {
                let deep_north = smoothstep(-1350.0, -2450.0, wz);
                let ridge_main = ridged2(wx * 0.00072, wz * 0.00072, 5, seed ^ 0xC441);
                let ridge_sub = ridged2(wx * 0.0018, wz * 0.0018, 4, seed ^ 0xD552);
                let erosion = fbm2(wx * 0.0035, wz * 0.0035, 3, seed ^ 0xE663) * 18.0;
                // Sculpt dramatic high peaks (340..520 m) across the northern horizon.
                let peak_envelope = 0.78 + 0.22 * (wx * 0.0016 + 0.4).cos();
                let mtn_h = 85.0
                    + mtn_ramp * (215.0 * ridge_main + 75.0 * ridge_sub)
                    + deep_north * (155.0 * peak_envelope + 95.0 * ridge_main)
                    + erosion * mtn_ramp;
                h = lerp(h, mtn_h.clamp(80.0, 520.0), mtn_ramp);
            }
        }

        h
    }

    /// World-space terrain elevation in meters at `(x, z)`.
    /// Smoothly grades terrain beneath the coastal ring highway and countryside spur roads.
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        let mut h = Self::base_height_raw(x, z, self.seed);

        // Grade coastal ring highway (half_width = 6.5 m, shoulder = 24.0 m).
        if let Some((dist, road_y)) =
            self.highway_curve
                .nearest_within(x, z, self.highway_curve.grade_outer)
        {
            let flat_inner = self.highway_curve.half_width + 2.0;
            let w = smoothstep(self.highway_curve.grade_outer, flat_inner, dist);
            h = lerp(h, road_y, w);
        }

        // Grade countryside spur roads (half_width = 4.0 m, shoulder = 14.0 m).
        for spur in &self.country_roads {
            if let Some((dist, road_y)) = spur.nearest_within(x, z, spur.grade_outer) {
                let flat_inner = spur.half_width + 1.5;
                let w = smoothstep(spur.grade_outer, flat_inner, dist);
                h = lerp(h, road_y, w * 0.92);
            }
        }

        h
    }

    /// Unit surface normal `[nx, ny, nz]` at `(x, z)` via central finite differences.
    pub fn normal_at(&self, x: f32, z: f32) -> [f32; 3] {
        let eps = 1.0_f32;
        let hl = self.height_at(x - eps, z);
        let hr = self.height_at(x + eps, z);
        let hd = self.height_at(x, z - eps);
        let hu = self.height_at(x, z + eps);

        let nx = hl - hr;
        let ny = 2.0 * eps;
        let nz = hd - hu;
        let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
        [nx / len, ny / len, nz / len]
    }

    /// Terrain slope magnitude `|∇h| = tan(slope_angle)` at `(x, z)` (`0.0` flat, `1.0` = 45°).
    pub fn slope_at(&self, x: f32, z: f32) -> f32 {
        let n = self.normal_at(x, z);
        let horiz = (n[0] * n[0] + n[2] * n[2]).sqrt();
        horiz / n[1].max(1e-4)
    }

    /// Approximate signed distance to water in meters:
    /// negative in the Aegean Sea / turquoise lagoon, positive on dry land.
    pub fn water_sdf(&self, x: f32, z: f32) -> f32 {
        let h = self.height_at(x, z);
        let coast_sdf = Self::coastline_z(x, self.seed) - z;
        let dx = x - Self::THOLOS_ISLAND_CENTER[0];
        let dz = z - Self::THOLOS_ISLAND_CENTER[1];
        let island_sdf = 104.0 - (dx * dx + dz * dz).sqrt();
        let approx_sdf = coast_sdf.max(island_sdf);

        // Guarantee sign matches actual water surface `y = 0.0` cleanly.
        if h < 0.0 {
            if approx_sdf < 0.0 {
                approx_sdf
            } else {
                h * 4.0
            }
        } else if approx_sdf > 0.0 {
            approx_sdf
        } else {
            h * 4.0
        }
    }

    /// Signed distance in meters to the paved edge of the grand coastal ring highway
    /// and countryside roads (negative on asphalt, `0.0` at curb, positive off-road).
    pub fn road_sdf(&self, x: f32, z: f32) -> f32 {
        let mut best = self.highway_curve.centerline_dist(x, z) - self.highway_curve.half_width;
        for spur in &self.country_roads {
            let d = spur.centerline_dist(x, z) - spur.half_width;
            if d < best {
                best = d;
            }
        }
        best
    }

    /// Unsigned Euclidean distance in meters to the nearest highway or country road centerline.
    pub fn road_centerline_dist(&self, x: f32, z: f32) -> f32 {
        let mut best = self.highway_curve.centerline_dist(x, z);
        for spur in &self.country_roads {
            let d = spur.centerline_dist(x, z);
            if d < best {
                best = d;
            }
        }
        best
    }

    /// Biome classification at `(x, z)` across the 6 km × 6 km Aegean world.
    pub fn biome_at(&self, x: f32, z: f32) -> Biome {
        let h = self.height_at(x, z);

        if h < 0.0 {
            let in_lagoon = ((x / 175.0).powi(2) + ((z - 520.0) / 145.0).powi(2)) < 1.0;
            if h >= -2.2 || in_lagoon {
                return Biome::LagoonAndBeach;
            }
            return Biome::AegeanSea;
        }

        // Paved coastal ring highway & countryside roads take precedence on land.
        if self.road_sdf(x, z) <= 1.5 {
            return Biome::CoastalHighway;
        }

        // Acropolis limestone massif & ceremonial plateau.
        if (155.0..=505.0).contains(&x) && (-345.0..=65.0).contains(&z) && h > 44.0 {
            return Biome::AcropolisMassif;
        }

        // Harbor promenade & waterfront quays.
        if (-420.0..=420.0).contains(&x) && (295.0..=410.0).contains(&z) && h < 10.5 {
            return Biome::HarborPromenade;
        }

        // Sandy beaches & turquoise lagoon shoreline.
        if h < 2.6 {
            return Biome::LagoonAndBeach;
        }

        // Mount Parnassus snowy alpine ridge.
        if (z < -1260.0 && h > 165.0) || h > 225.0 {
            return Biome::SnowyMountains;
        }

        // Athenaion Old Town district.
        if (-760.0..=230.0).contains(&x) && (-490.0..=345.0).contains(&z) {
            return Biome::OldTownAlleys;
        }

        Biome::OliveCountryside
    }

    /// Evaluates `(position, yaw_rad)` at normalized loop phase `t ∈ [0, 1)` along the
    /// closed ~5.5 km coastal + inland ring highway.
    /// `yaw` uses Y-up right-handed convention: `forward = (sin(yaw), 0, cos(yaw))`.
    pub fn coastal_highway_point(&self, t: f32) -> ([f32; 3], f32) {
        let phase = t.rem_euclid(1.0);
        let target_s = phase * self.highway_total_len;
        let n = self.highway_samples.len();

        // Binary search cumulative arc length `s`.
        let idx = match self
            .highway_samples
            .binary_search_by(|samp| samp.s.total_cmp(&target_s))
        {
            Ok(i) => i,
            Err(ins) => ins.saturating_sub(1),
        };

        let a = self.highway_samples[idx];
        let next_idx = (idx + 1) % n;
        let b = self.highway_samples[next_idx];
        let seg_len = if next_idx == 0 {
            (self.highway_total_len - a.s).max(1e-5)
        } else {
            (b.s - a.s).max(1e-5)
        };
        let u = ((target_s - a.s) / seg_len).clamp(0.0, 1.0);

        let x = lerp(a.x, b.x, u);
        let z = lerp(a.z, b.z, u);
        let y = self.height_at(x, z);
        let tx = lerp(a.tx, b.tx, u);
        let tz = lerp(a.tz, b.tz, u);
        let yaw = tx.atan2(tz);

        ([x, y, z], yaw)
    }

    /// World size helper for consumers.
    #[inline]
    pub fn world_size_m(&self) -> f32 {
        WORLD_SIZE_M
    }

    /// Convenience alias for [`Self::height_at`].
    #[inline]
    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.height_at(x, z)
    }

    /// Convenience alias for [`Self::normal_at`].
    #[inline]
    pub fn normal(&self, x: f32, z: f32) -> [f32; 3] {
        self.normal_at(x, z)
    }

    /// Convenience alias for [`Self::biome_at`].
    #[inline]
    pub fn biome(&self, x: f32, z: f32) -> Biome {
        self.biome_at(x, z)
    }
}
